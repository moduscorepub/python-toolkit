"""Unlabeled batch trade-to-chat matching CLI & PostgreSQL 17 Class A staging exporter.

Supports a two-step offline or API-integrated workflow using Python 3 stdlib only:
  1. `plan`: load unlabeled trades + reference/GLEIF/alias CSVs and emit <=24h coalesced
     read-only AQL query bundles (`aql_plan.json`) plus initial unmapped entity CSV.
  2. `match`: hydrate fetched chat messages (deduplicated across overlapping windows),
     run `match_trades_batch` with ambiguity-gated deterministic or HTTP reader workers,
     and export idempotent PostgreSQL 17 Class A staging files (`trade_chat_link.jsonl`,
     `execution_event.jsonl`, `match_outcomes.jsonl`, `unmapped_firm_queue.csv`, and
     `batch_summary.json`) conforming to `schema_pg17.sql`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from aql_queries import (
    ArangoSchemaConfig,
    ParticipantWindowRequest,
    build_coalesced_window_queries,
)
from entity_resolver import CounterpartyResolver
from http_reader import HttpEvidenceReader, HttpReaderConfig
from participant_matcher import (
    ChatMessage,
    EvidenceChoice,
    MatchOutcome,
    MessageCorpusIndex,
    TradeRecord,
    deterministic_evidence_reader,
    hydrate_chat_message,
    match_trades_batch,
    to_utc,
)


@dataclass(frozen=True, slots=True)
class BatchTradeItem:
    """TradeRecord paired with sidecar staging metadata for PostgreSQL 17 export."""

    trade: TradeRecord
    trade_source: str = "OMS_EXPORT"
    desk_id: Optional[str] = None
    inquiry_id: Optional[str] = None
    correlation_id: Optional[str] = None


def _clean_opt_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def load_resolver_from_files(
    *,
    entities_csv: Optional[Path] = None,
    gleif_csv: Optional[Path] = None,
    aliases_csv: Optional[Path] = None,
) -> CounterpartyResolver:
    resolver = CounterpartyResolver()
    if entities_csv is not None:
        resolver.load_entities_csv(entities_csv)
    if gleif_csv is not None:
        resolver.load_gleif_l2_csv(gleif_csv)
    if aliases_csv is not None:
        resolver.load_bbg_aliases_csv(aliases_csv)
    return resolver


def _parse_trade_mapping(row: Mapping[str, Any]) -> BatchTradeItem:
    inner = row.get("trade") if isinstance(row.get("trade"), Mapping) else row
    assert isinstance(inner, Mapping)
    tz_name = _clean_opt_str(inner.get("original_tz")) or "UTC"
    raw_exec = inner.get("reported_exec_utc") or inner.get("reported_exec_time")
    if raw_exec is None or str(raw_exec).strip() == "":
        raise ValueError(f"Trade {inner.get('trade_id')!r} is missing reported_exec_time/reported_exec_utc.")
    raw_book = inner.get("booking_utc") or inner.get("booking_time")
    raw_rate = inner.get("rate")
    rate_val = (
        float(raw_rate)
        if raw_rate is not None and str(raw_rate).strip() != ""
        else None
    )
    trade = TradeRecord(
        trade_id=str(inner["trade_id"]).strip(),
        counterparty_name=str(inner.get("counterparty_name") or "").strip(),
        counterparty_lei=_clean_opt_str(inner.get("counterparty_lei")),
        counterparty_client_ref_id=_clean_opt_str(
            inner.get("counterparty_client_ref_id") or inner.get("client_ref_id")
        ),
        salesperson_id=str(inner["salesperson_id"]).strip(),
        instrument=str(inner["instrument"]).strip(),
        side=(str(inner.get("side") or "BUY").strip().upper()),
        notional=float(inner["notional"]),
        rate=rate_val,
        reported_exec_utc=to_utc(str(raw_exec) if not isinstance(raw_exec, datetime) else raw_exec, default_tz=tz_name),
        booking_utc=(
            to_utc(str(raw_book) if not isinstance(raw_book, datetime) else raw_book, default_tz=tz_name)
            if raw_book is not None and str(raw_book).strip() != ""
            else None
        ),
        original_tz=tz_name,
        derivation_method=(_clean_opt_str(inner.get("derivation_method")) or "CAPTURED").upper(),
        carry_link_id=_clean_opt_str(inner.get("carry_link_id")),
    )
    if not trade.trade_id:
        raise ValueError("trade_id cannot be empty.")
    return BatchTradeItem(
        trade=trade,
        trade_source=_clean_opt_str(inner.get("trade_source") or row.get("trade_source")) or "OMS_EXPORT",
        desk_id=_clean_opt_str(inner.get("desk_id") or row.get("desk_id")),
        inquiry_id=_clean_opt_str(inner.get("inquiry_id") or row.get("inquiry_id")),
        correlation_id=_clean_opt_str(inner.get("correlation_id") or row.get("correlation_id")),
    )


def load_unlabeled_trades(path: Path) -> List[BatchTradeItem]:
    """Load unlabeled trade rows from .csv, .json, or .jsonl/.ndjson."""
    suffix = path.suffix.lower()
    raw_rows: List[Mapping[str, Any]] = []
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as fh:
            raw_rows.extend(csv.DictReader(fh))
    elif suffix in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    raw_rows.append(json.loads(s))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raw_rows.extend(payload)
        elif isinstance(payload, dict):
            if "trades" in payload and isinstance(payload["trades"], list):
                raw_rows.extend(payload["trades"])
            elif "cases" in payload and isinstance(payload["cases"], list):
                raw_rows.extend(payload["cases"])
            else:
                raise ValueError("JSON trade file must be a list or contain 'trades'/'cases'.")
        else:
            raise ValueError("Unsupported JSON structure for trades.")

    items: List[BatchTradeItem] = []
    seen_ids: set[str] = set()
    for row in raw_rows:
        item = _parse_trade_mapping(row)
        if item.trade.trade_id in seen_ids:
            raise ValueError(f"Duplicate trade_id in batch input: {item.trade.trade_id!r}")
        seen_ids.add(item.trade.trade_id)
        items.append(item)
    return items


def load_messages_file(path: Path, *, default_tz: str = "UTC") -> List[ChatMessage]:
    """Load and deduplicate ChatMessage rows from .json or .jsonl/.ndjson."""
    suffix = path.suffix.lower()
    raw_rows: List[Mapping[str, Any]] = []
    if suffix in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    raw_rows.append(json.loads(s))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raw_rows.extend(payload)
        elif isinstance(payload, dict) and isinstance(payload.get("messages"), list):
            raw_rows.extend(payload["messages"])
        else:
            raise ValueError("JSON message file must be a list or contain 'messages'.")

    deduped: List[ChatMessage] = []
    seen_msg_ids: set[str] = set()
    for r in raw_rows:
        mid = str(r.get("message_id") if r.get("message_id") is not None else r.get("_key", "")).strip()
        if not mid or mid in seen_msg_ids:
            continue
        seen_msg_ids.add(mid)
        deduped.append(
            hydrate_chat_message({**r, "message_id": mid}, default_tz=default_tz)
        )
    return deduped


def collect_firm_tokens_by_group(resolver: CounterpartyResolver) -> Dict[str, Tuple[str, ...]]:
    """Invert registered chat firm aliases and group names into lowercase AQL lookup tokens."""
    by_gid: Dict[str, set[str]] = {}
    for gid, grp in resolver.groups.items():
        if grp.canonical_name and grp.canonical_name.strip():
            by_gid.setdefault(gid, set()).add(grp.canonical_name.strip().lower())
    for alias_map in (
        resolver.bbg_firm_id_to_group,
        resolver.bbg_sender_to_group,
        resolver.manual_alias_to_group,
    ):
        for norm_tok, (gid, _conf) in alias_map.items():
            if norm_tok:
                by_gid.setdefault(gid, set()).add(norm_tok.lower())
    return {gid: tuple(sorted(toks)) for gid, toks in by_gid.items() if toks}


def plan_coalesced_aql_bundle(
    items: Sequence[BatchTradeItem],
    resolver: CounterpartyResolver,
    *,
    lookback_minutes: int = 90,
    derived_update_lookback_minutes: int = 240,
    lookahead_minutes: int = 5,
    max_rooms_per_query: int = 50,
    max_messages_per_room: int = 40,
    max_messages_total: int = 1000,
    max_bucket_hours: float = 12.0,
    schema: ArangoSchemaConfig = ArangoSchemaConfig(),
) -> Dict[str, Any]:
    """Build <=24h coalesced read-only AQL query payloads for a batch of unlabeled trades."""
    tokens_by_group = collect_firm_tokens_by_group(resolver)
    requests: List[ParticipantWindowRequest] = []
    mapped_count = 0
    unmapped_count = 0
    tier1_carried_count = 0

    max_24h_lookback = max(1, 24 * 60 - max(0, lookahead_minutes))
    for item in items:
        tr = item.trade
        if tr.carry_link_id:
            tier1_carried_count += 1
        cpty_res = resolver.resolve_trade_counterparty(
            lei=tr.counterparty_lei,
            client_ref_id=tr.counterparty_client_ref_id,
            legal_name=tr.counterparty_name,
            context=f"trade:{tr.trade_id}",
        )
        if not cpty_res.matched or not cpty_res.firm_group_id:
            unmapped_count += 1
            continue
        firm_tokens = tokens_by_group.get(cpty_res.firm_group_id, ())
        if not firm_tokens:
            unmapped_count += 1
            continue
        mapped_count += 1
        eff_lookback = (
            min(max(lookback_minutes, derived_update_lookback_minutes), max_24h_lookback)
            if tr.derivation_method == "DERIVED_FROM_UPDATE"
            else min(lookback_minutes, max_24h_lookback)
        )
        ws = tr.reported_exec_utc - timedelta(minutes=eff_lookback)
        we = tr.reported_exec_utc + timedelta(minutes=lookahead_minutes)
        requests.append(
            ParticipantWindowRequest(
                salesperson_id=tr.salesperson_id,
                external_firm_tokens=firm_tokens[:32],
                window_start=ws,
                window_end=we,
            )
        )

    coalesced = build_coalesced_window_queries(
        requests,
        max_rooms_per_query=max_rooms_per_query,
        max_messages_per_room=max_messages_per_room,
        max_messages_total=max_messages_total,
        max_bucket_hours=max_bucket_hours,
        schema=schema,
    )
    return {
        "trade_count": len(items),
        "mapped_trade_count": mapped_count,
        "unmapped_trade_count": unmapped_count,
        "tier1_carried_id_count": tier1_carried_count,
        "query_count": len(coalesced),
        "queries": [
            {"query_index": idx, "query": q, "bindVars": binds}
            for idx, (q, binds) in enumerate(coalesced)
        ],
    }


def _sha256_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:40]


def _pg_link_evidence_label(outcome: MatchOutcome) -> str:
    if outcome.tier == "TIER_1_ID" and outcome.evidence_label == "LINKED":
        return "LINKED"
    if outcome.evidence_label == "MATCHED":
        return "MATCHED"
    if outcome.evidence_label == "AMBIGUOUS":
        return "AMBIGUOUS"
    if outcome.evidence_label == "DECLINED_CONTROL":
        return "REJECTED"
    return "UNKNOWN"


def build_pg17_staging_rows(
    items: Sequence[BatchTradeItem],
    outcomes: Sequence[MatchOutcome],
    *,
    method_name: str = "participant_score_v2",
    rule_pack_version: str = "v2.0",
    recorded_at_utc: Optional[datetime] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Transform batch MatchOutcomes into schema_pg17.sql Class A staging rows."""
    if len(items) != len(outcomes):
        raise ValueError("items and outcomes must have identical length.")

    rec_ts = (recorded_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    link_rows: List[Dict[str, Any]] = []
    exec_rows: List[Dict[str, Any]] = []

    for item, out in zip(items, outcomes):
        tr = item.trade
        if tr.trade_id != out.trade_id:
            raise ValueError(f"Mismatched trade_id order: {tr.trade_id!r} vs {out.trade_id!r}")

        # 1. Always stage OMS TRADE_EXECUTION timestamp event
        exec_rows.append(
            {
                "trade_id": tr.trade_id,
                "inquiry_id": item.inquiry_id,
                "correlation_id": item.correlation_id,
                "desk_id": item.desk_id,
                "source_system": item.trade_source,
                "time_kind": "TRADE_EXECUTION",
                "derivation_method": tr.derivation_method,
                "event_time": tr.reported_exec_utc.isoformat(),
                "original_tz": tr.original_tz,
                "source_clock": "OMS_CLOCK",
                "source_precision": "SECOND",
                "confidence": None,
                "evidence_msg_id": None,
                "evidence_quote": None,
                "supersedes_id": None,
                "source_payload_ref": None,
                "recorded_at": rec_ts,
                "idempotency_key": f"exec:{_sha256_key(tr.trade_id, item.trade_source, 'TRADE_EXECUTION', tr.reported_exec_utc.isoformat())}",
            }
        )

        # 2. Stage BOOKING_ENTRY timestamp event when present
        if tr.booking_utc is not None:
            exec_rows.append(
                {
                    "trade_id": tr.trade_id,
                    "inquiry_id": item.inquiry_id,
                    "correlation_id": item.correlation_id,
                    "desk_id": item.desk_id,
                    "source_system": item.trade_source,
                    "time_kind": "BOOKING_ENTRY",
                    "derivation_method": "CAPTURED",
                    "event_time": tr.booking_utc.isoformat(),
                    "original_tz": tr.original_tz,
                    "source_clock": "OMS_BOOKING_CLOCK",
                    "source_precision": "SECOND",
                    "confidence": None,
                    "evidence_msg_id": None,
                    "evidence_quote": None,
                    "supersedes_id": None,
                    "source_payload_ref": None,
                    "recorded_at": rec_ts,
                    "idempotency_key": f"exec:{_sha256_key(tr.trade_id, item.trade_source, 'BOOKING_ENTRY', tr.booking_utc.isoformat())}",
                }
            )

        # 3. Stage CHAT_MESSAGE_TS event when a chat execution timestamp was verified
        if (
            out.evidence_label in ("LINKED", "MATCHED")
            and out.chat_exec_utc is not None
            and out.message_id is not None
        ):
            exec_rows.append(
                {
                    "trade_id": tr.trade_id,
                    "inquiry_id": item.inquiry_id,
                    "correlation_id": item.correlation_id,
                    "desk_id": item.desk_id,
                    "source_system": "CHAT_MATCHER",
                    "time_kind": "CHAT_MESSAGE_TS",
                    "derivation_method": "CAPTURED",
                    "event_time": out.chat_exec_utc.isoformat(),
                    "original_tz": "UTC",
                    "source_clock": "CHAT_SERVER_CLOCK",
                    "source_precision": "MILLISECOND",
                    "confidence": min(1.0, max(0.0, round(out.confidence, 3))),
                    "evidence_msg_id": out.message_id,
                    "evidence_quote": out.verbatim_quote,
                    "supersedes_id": None,
                    "source_payload_ref": None,
                    "recorded_at": rec_ts,
                    "idempotency_key": f"exec:{_sha256_key(tr.trade_id, 'CHAT_MESSAGE_TS', out.message_id, out.chat_exec_utc.isoformat())}",
                }
            )

        # 4. Stage trade_chat_link row whenever a candidate room was evaluated (TIER_1_ID or TIER_2_SCORED)
        if out.tier in ("TIER_1_ID", "TIER_2_SCORED") and out.room_id is not None:
            pg_label = _pg_link_evidence_label(out)
            rel_score = (
                round(out.top_candidates[0].score, 4)
                if out.top_candidates
                else round(out.confidence, 4)
            )
            spans: List[Dict[str, Any]] = []
            if out.message_id is not None:
                matched_fields = (
                    list(out.top_candidates[0].matched_fields)
                    if out.top_candidates and out.top_candidates[0].message.message_id == out.message_id
                    else []
                )
                spans.append(
                    {
                        "message_id": out.message_id,
                        "quote": out.verbatim_quote,
                        "matched_fields": matched_fields,
                        "failure_bucket": out.failure_bucket,
                    }
                )
            eff_method = "exact_carried_link_id" if out.tier == "TIER_1_ID" else method_name
            link_rows.append(
                {
                    "trade_id": tr.trade_id,
                    "trade_source": item.trade_source,
                    "inquiry_id": item.inquiry_id,
                    "room_id": out.room_id,
                    "tier": out.tier,
                    "evidence_label": pg_label,
                    "method": eff_method,
                    "rule_pack_version": rule_pack_version,
                    "candidate_set_id": f"cset:{_sha256_key(tr.trade_id, out.room_id, rule_pack_version)[:24]}",
                    "candidate_rank": 1,
                    "collision_count": out.collision_count,
                    "relative_score": rel_score,
                    "evidence_spans": spans,
                    "assumptions": list(out.notes),
                    "constants_ref": rule_pack_version,
                    "verification_stage": "OBSERVED",
                    "reviewer_id": None,
                    "decided_at": None,
                    "supersedes_link_id": None,
                    "recorded_at": rec_ts,
                    "idempotency_key": f"link:{_sha256_key(tr.trade_id, out.room_id, out.tier, pg_label, out.message_id or '', rule_pack_version)}",
                }
            )

    return link_rows, exec_rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def run_batch_match_and_stage(
    items: Sequence[BatchTradeItem],
    messages: Sequence[ChatMessage],
    resolver: CounterpartyResolver,
    out_dir: Path,
    *,
    reader: Optional[Callable[[TradeRecord, Sequence[ChatMessage]], EvidenceChoice]] = deterministic_evidence_reader,
    gate_reader_on_ambiguity: bool = True,
    max_reader_workers: int = 8,
    rule_pack_version: str = "v2.0",
    recorded_at_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Execute batch trade matching and write PostgreSQL 17 staging artifacts to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = MessageCorpusIndex(messages)
    r_stats: Dict[str, int] = {"tier2_evaluated": 0, "reader_invoked": 0}
    trades = [it.trade for it in items]

    outcomes = match_trades_batch(
        trades,
        corpus,
        resolver,
        reader=reader,
        gate_reader_on_ambiguity=gate_reader_on_ambiguity,
        max_reader_workers=max_reader_workers,
        reader_stats=r_stats,
    )

    link_rows, exec_rows = build_pg17_staging_rows(
        items,
        outcomes,
        rule_pack_version=rule_pack_version,
        recorded_at_utc=recorded_at_utc,
    )

    outcome_rows = [
        {
            "trade_id": o.trade_id,
            "tier": o.tier,
            "evidence_label": o.evidence_label,
            "failure_bucket": o.failure_bucket,
            "room_id": o.room_id,
            "message_id": o.message_id,
            "chat_exec_utc": o.chat_exec_utc.isoformat() if o.chat_exec_utc else None,
            "verbatim_quote": o.verbatim_quote,
            "confidence": o.confidence,
            "collision_count": o.collision_count,
            "chat_to_book_seconds": o.chat_to_book_seconds,
            "late_flag": o.late_flag,
            "notes": list(o.notes),
        }
        for o in outcomes
    ]

    _write_jsonl(out_dir / "trade_chat_link.jsonl", link_rows)
    _write_jsonl(out_dir / "execution_event.jsonl", exec_rows)
    _write_jsonl(out_dir / "match_outcomes.jsonl", outcome_rows)
    unmapped_count = resolver.export_unmapped_csv(out_dir / "unmapped_firm_queue.csv")

    label_counts: Dict[str, int] = {}
    for o in outcomes:
        label_counts[o.evidence_label] = label_counts.get(o.evidence_label, 0) + 1

    summary = {
        "trade_count": len(items),
        "deduped_message_count": len(corpus),
        "outcome_labels": label_counts,
        "staged_trade_chat_link_rows": len(link_rows),
        "staged_execution_event_rows": len(exec_rows),
        "unmapped_queue_rows": unmapped_count,
        "tier2_evaluated": r_stats["tier2_evaluated"],
        "reader_invoked": r_stats["reader_invoked"],
        "late_bookings_flagged": sum(1 for o in outcomes if o.late_flag is True),
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch trade-to-chat matching & PostgreSQL 17 Class A staging CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common_ref_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--trades", type=Path, required=True, help="Path to unlabeled trades (.csv, .json, or .jsonl).")
        p.add_argument("--entities-csv", type=Path, help="Path to two-tier legal entities CSV.")
        p.add_argument("--gleif-csv", type=Path, help="Path to GLEIF L2 child->parent LEI CSV.")
        p.add_argument("--aliases-csv", type=Path, help="Path to 6-kind chat firm aliases CSV.")

    p_plan = sub.add_parser("plan", help="Emit <=24h coalesced read-only AQL query plan JSON.")
    _add_common_ref_args(p_plan)
    p_plan.add_argument("--out-plan", type=Path, required=True, help="Output JSON path for coalesced AQL plan.")
    p_plan.add_argument("--unmapped-out", type=Path, help="Optional CSV path for unmapped trade counterparties.")
    p_plan.add_argument("--max-bucket-hours", type=float, default=12.0, help="Max coalesced window hours (<=24).")
    p_plan.add_argument("--norm-firm-id-field", type=str, default=None, help="Optional indexed lowercase firm_id field.")
    p_plan.add_argument("--norm-sender-firm-field", type=str, default=None, help="Optional indexed lowercase sender_firm field.")

    p_match = sub.add_parser("match", help="Match trades against fetched messages and write PG17 staging files.")
    _add_common_ref_args(p_match)
    p_match.add_argument("--messages", type=Path, required=True, help="Path to fetched chat messages (.json or .jsonl).")
    p_match.add_argument("--out-dir", type=Path, required=True, help="Directory for PG17 staging JSONL and summary files.")
    p_match.add_argument("--workers", type=int, default=8, help="Max concurrent reader threads (default: 8).")
    p_match.add_argument("--no-reader", action="store_true", help="Disable Stage-2 evidence reader (code scoring only).")
    p_match.add_argument("--no-reader-gate", action="store_true", help="Invoke reader on all Tier-2 candidates instead of gating on ambiguity.")
    p_match.add_argument("--llm-endpoint", type=str, default=None, help="Optional OpenAI-compatible HTTPS endpoint URL for HttpEvidenceReader.")
    p_match.add_argument("--llm-model", type=str, default="gpt-4o-mini", help="Model identifier for HttpEvidenceReader.")
    p_match.add_argument("--llm-api-key-env", type=str, default="TOOLKIT_LLM_API_KEY", help="Environment variable holding Bearer API key.")
    p_match.add_argument("--llm-timeout", type=float, default=10.0, help="HTTP reader timeout in seconds.")

    args = parser.parse_args(argv)
    resolver = load_resolver_from_files(
        entities_csv=args.entities_csv,
        gleif_csv=args.gleif_csv,
        aliases_csv=args.aliases_csv,
    )
    items = load_unlabeled_trades(args.trades)

    if args.command == "plan":
        schema = ArangoSchemaConfig(
            msg_firm_id_norm_field=args.norm_firm_id_field,
            msg_sender_firm_norm_field=args.norm_sender_firm_field,
        )
        bundle = plan_coalesced_aql_bundle(
            items,
            resolver,
            max_bucket_hours=args.max_bucket_hours,
            schema=schema,
        )
        args.out_plan.parent.mkdir(parents=True, exist_ok=True)
        args.out_plan.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        if args.unmapped_out is not None:
            resolver.export_unmapped_csv(args.unmapped_out)
        print(
            json.dumps(
                {
                    "trade_count": bundle["trade_count"],
                    "mapped_trade_count": bundle["mapped_trade_count"],
                    "query_count": bundle["query_count"],
                    "out_plan": str(args.out_plan),
                }
            )
        )
        return 0

    messages = load_messages_file(args.messages)
    reader_fn: Optional[Callable[[TradeRecord, Sequence[ChatMessage]], EvidenceChoice]]
    if args.no_reader:
        reader_fn = None
    elif args.llm_endpoint:
        reader_fn = HttpEvidenceReader(
            HttpReaderConfig(
                endpoint_url=args.llm_endpoint,
                model=args.llm_model,
                api_key_env=args.llm_api_key_env,
                timeout_seconds=args.llm_timeout,
            )
        )
    else:
        reader_fn = deterministic_evidence_reader

    summary = run_batch_match_and_stage(
        items,
        messages,
        resolver,
        args.out_dir,
        reader=reader_fn,
        gate_reader_on_ambiguity=not args.no_reader_gate,
        max_reader_workers=args.workers,
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
