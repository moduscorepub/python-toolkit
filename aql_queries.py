"""Guardrailed, read-only ArangoDB AQL query builders for chat message stores.

Every query emitted by this module:
  1. Uses parameterized bind variables only (no string interpolation of values).
  2. Rejects any write/mutation keyword.
  3. Enforces strict bounds on time window, candidate room count, and row count.

Adjust collection/field names inside ArangoSchemaConfig after inspecting collection
attribute headers (Phase 0 check). No network calls are made by this module.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, fields as dataclass_fields
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_FORBIDDEN_AQL_RE = re.compile(
    r"\b(INSERT|UPDATE|REPLACE|REMOVE|UPSERT|DROP|TRUNCATE|CREATE)\b",
    re.IGNORECASE,
)
_SAFE_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")

MAX_WINDOW_HOURS = 24
MAX_ROOMS = 50
MAX_MESSAGES = 1000


@dataclass(frozen=True, slots=True)
class ArangoSchemaConfig:
    """Confirm collection and attribute names against ArangoDB headers before running."""

    messages_collection: str = "messages"
    rooms_collection: str = "rooms"
    firms_collection: str = "firms"
    msg_room_field: str = "room_id"
    msg_room_name_field: str = "room_name"
    msg_room_type_field: str = "room_type"
    msg_time_field: str = "event_time_utc"
    msg_sender_field: str = "sender_id"
    msg_sender_internal_field: str = "sender_is_internal"
    msg_sender_firm_field: str = "sender_firm"
    msg_firm_id_field: str = "bbg_firm_id"
    msg_text_field: str = "body_text"
    msg_id_field: str = "_key"
    # Opt-in pre-normalized lowercase index fields (enable after Phase 0 header check confirms index):
    msg_firm_id_norm_field: Optional[str] = None
    msg_sender_firm_norm_field: Optional[str] = None

    def validate(self) -> None:
        optional_fields = {"msg_firm_id_norm_field", "msg_sender_firm_norm_field"}
        for f in dataclass_fields(self):
            val = getattr(self, f.name)
            if val is None and f.name in optional_fields:
                continue
            if not isinstance(val, str) or not _SAFE_IDENT_RE.match(val):
                raise ValueError(f"Unsafe AQL identifier in {f.name}: {val!r}")


def assert_read_only_aql(query: str) -> None:
    if _FORBIDDEN_AQL_RE.search(query):
        raise ValueError("AQL query rejected: contains a mutation keyword.")


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("Naive datetime rejected: attach an explicit timezone (UTC recommended).")
    return dt.astimezone(timezone.utc)


def build_participant_window_query(
    *,
    salesperson_ids: Sequence[str],
    external_firm_tokens: Sequence[str],
    window_start: datetime,
    window_end: datetime,
    max_rooms: int = 25,
    max_messages: int = 400,
    schema: ArangoSchemaConfig = ArangoSchemaConfig(),
) -> Tuple[str, Dict[str, Any]]:
    """Build a bounded, read-only AQL query covering both persistent and transient rooms.

    Step 1 finds rooms active inside [window_start, window_end] where at least one
    message comes from the internal salesperson AND at least one message comes from
    an external participant belonging to the target parent firm group.
    Step 2 fetches messages inside those candidate rooms within the bounded window.
    """
    schema.validate()
    start_utc = _ensure_utc(window_start)
    end_utc = _ensure_utc(window_end)
    if end_utc <= start_utc:
        raise ValueError("window_end must be strictly after window_start.")
    if end_utc - start_utc > timedelta(hours=MAX_WINDOW_HOURS):
        raise ValueError(
            f"Time window exceeds hard guardrail of {MAX_WINDOW_HOURS} hours."
        )
    clean_sp_ids = [s.strip() for s in salesperson_ids if isinstance(s, str) and s.strip()]
    clean_firm_tokens = [
        t.strip().lower() for t in external_firm_tokens if isinstance(t, str) and t.strip()
    ]
    if not clean_sp_ids:
        raise ValueError("At least one non-empty salesperson_id is required to keep query selective.")
    if not clean_firm_tokens:
        raise ValueError("At least one non-empty external_firm_token is required.")
    if not (1 <= max_rooms <= MAX_ROOMS):
        raise ValueError(f"max_rooms must be between 1 and {MAX_ROOMS}.")
    if not (1 <= max_messages <= MAX_MESSAGES):
        raise ValueError(f"max_messages must be between 1 and {MAX_MESSAGES}.")

    firm_id_pred = (
        f"m.{schema.msg_firm_id_norm_field} IN @firm_tokens"
        if schema.msg_firm_id_norm_field
        else f"LOWER(TO_STRING(m.{schema.msg_firm_id_field})) IN @firm_tokens"
    )
    sender_firm_pred = (
        f"m.{schema.msg_sender_firm_norm_field} IN @firm_tokens"
        if schema.msg_sender_firm_norm_field
        else f"LOWER(TO_STRING(m.{schema.msg_sender_firm_field})) IN @firm_tokens"
    )

    # Combine RocksDB ISO prefix range bounds (covering 'Z', 'z', '.123Z', and '+00:00')
    # with DATE_TIMESTAMP millisecond bounds so neither index selectivity nor sub-second accuracy is lost.
    time_pred = (
        f"m.{schema.msg_time_field} >= @start_iso "
        f"AND m.{schema.msg_time_field} <= @end_iso_hi "
        f"AND DATE_TIMESTAMP(m.{schema.msg_time_field}) >= @start_epoch_ms "
        f"AND DATE_TIMESTAMP(m.{schema.msg_time_field}) <= @end_epoch_ms"
    )

    aql = f"""
    LET sp_rooms = (
      FOR m IN {schema.messages_collection}
        FILTER {time_pred}
           AND m.{schema.msg_sender_field} IN @salesperson_ids
        COLLECT rid = m.{schema.msg_room_field}
        LIMIT @max_rooms_scan
        RETURN rid
    )
    LET matched_rooms = (
      FOR m IN {schema.messages_collection}
        FILTER m.{schema.msg_room_field} IN sp_rooms
           AND {time_pred}
           AND (
             {firm_id_pred}
             OR {sender_firm_pred}
           )
        COLLECT rid = m.{schema.msg_room_field}
        LIMIT @max_rooms
        RETURN rid
    )
    FOR m IN {schema.messages_collection}
      FILTER m.{schema.msg_room_field} IN matched_rooms
         AND {time_pred}
      SORT m.{schema.msg_room_field} ASC, m.{schema.msg_time_field} ASC
      LIMIT @max_messages
      RETURN {{
        message_id: m.{schema.msg_id_field},
        room_id: m.{schema.msg_room_field},
        room_name: m.{schema.msg_room_name_field},
        room_type: m.{schema.msg_room_type_field},
        event_time_utc: m.{schema.msg_time_field},
        sender_id: m.{schema.msg_sender_field},
        sender_is_internal: m.{schema.msg_sender_internal_field},
        sender_firm: m.{schema.msg_sender_firm_field},
        bbg_firm_id: m.{schema.msg_firm_id_field},
        body_text: m.{schema.msg_text_field}
      }}
    """.strip()

    assert_read_only_aql(aql)
    bind_vars: Dict[str, Any] = {
        "start_iso": start_utc.strftime("%Y-%m-%dT%H:%M:%S"),
        "end_iso_hi": end_utc.strftime("%Y-%m-%dT%H:%M:%S") + "z",
        "start_epoch_ms": round(start_utc.timestamp() * 1000),
        "end_epoch_ms": round(end_utc.timestamp() * 1000),
        "salesperson_ids": clean_sp_ids,
        "firm_tokens": clean_firm_tokens,
        "max_rooms_scan": min(max_rooms * 4, 200),
        "max_rooms": max_rooms,
        "max_messages": max_messages,
    }
    return aql, bind_vars


@dataclass(frozen=True, slots=True)
class ParticipantWindowRequest:
    """Single trade's participant-window lookup specification for batch AQL coalescing."""

    salesperson_id: str
    external_firm_tokens: Tuple[str, ...]
    window_start: datetime
    window_end: datetime


def build_coalesced_window_queries(
    requests: Sequence[
        Union[ParticipantWindowRequest, Tuple[str, Sequence[str], datetime, datetime]]
    ],
    *,
    max_rooms_per_query: int = 50,
    max_messages_per_room: int = 40,
    max_messages_total: int = 1000,
    max_bucket_hours: float = 12.0,
    max_firm_tokens_per_query: int = 32,
    schema: ArangoSchemaConfig = ArangoSchemaConfig(),
) -> List[Tuple[str, Dict[str, Any]]]:
    """Coalesce per-trade participant window lookups into <=24h single-pass fused AQL queries.

    Eliminates:
      1. Redundant N-trade round-trips across overlapping intraday windows.
      2. Premature unsorted `@max_rooms_scan` truncation before firm verification (sorts
         `sp_rooms` by `MAX(event_time_utc) DESC` instead).
      3. Alphabetical `RM_AAA_*` busy-room starvation of `RM_ZZZ_*` transient chats via
         a balanced per-room cap (`@max_messages_per_room`).
    """
    schema.validate()
    if not (0 < max_bucket_hours <= MAX_WINDOW_HOURS):
        raise ValueError(
            f"max_bucket_hours must be > 0 and <= {MAX_WINDOW_HOURS}."
        )
    if not (1 <= max_rooms_per_query <= MAX_ROOMS):
        raise ValueError(f"max_rooms_per_query must be between 1 and {MAX_ROOMS}.")
    if not (1 <= max_messages_total <= MAX_MESSAGES):
        raise ValueError(f"max_messages_total must be between 1 and {MAX_MESSAGES}.")
    if not (1 <= max_messages_per_room <= max_messages_total):
        raise ValueError("max_messages_per_room must be between 1 and max_messages_total.")
    if not (1 <= max_firm_tokens_per_query <= 64):
        raise ValueError("max_firm_tokens_per_query must be between 1 and 64.")
    if not requests:
        return []

    norm_reqs: List[Tuple[str, List[str], datetime, datetime]] = []
    for req in requests:
        if isinstance(req, ParticipantWindowRequest):
            raw_sp = req.salesperson_id
            raw_tokens: Sequence[str] = req.external_firm_tokens
            ws_raw = req.window_start
            we_raw = req.window_end
        else:
            raw_sp, raw_tokens, ws_raw, we_raw = req
        sp = raw_sp.strip() if isinstance(raw_sp, str) else ""
        if not sp:
            raise ValueError("Each coalesced request requires a non-empty salesperson_id.")
        toks = sorted(
            {t.strip().lower() for t in raw_tokens if isinstance(t, str) and t.strip()}
        )
        if not toks:
            raise ValueError("Each coalesced request requires at least one external_firm_token.")
        if len(toks) > max_firm_tokens_per_query:
            raise ValueError("Single request exceeds max_firm_tokens_per_query.")
        ws_u = _ensure_utc(ws_raw)
        we_u = _ensure_utc(we_raw)
        if we_u <= ws_u:
            raise ValueError("window_end must be strictly after window_start.")
        if (we_u - ws_u) > timedelta(hours=MAX_WINDOW_HOURS):
            raise ValueError(
                f"Individual request exceeds hard guardrail of {MAX_WINDOW_HOURS} hours."
            )
        norm_reqs.append((sp, toks, ws_u, we_u))

    norm_reqs.sort(key=lambda r: (r[0], r[2], r[3]))

    cap_delta = timedelta(hours=min(float(MAX_WINDOW_HOURS), float(max_bucket_hours)))
    buckets: List[Tuple[List[str], set[str], datetime, datetime]] = []
    for sp, toks, ws_u, we_u in norm_reqs:
        if buckets:
            b_sps, b_toks, b_start, b_end = buckets[-1]
            cand_start = min(b_start, ws_u)
            cand_end = max(b_end, we_u)
            if (
                len(b_sps) == 1
                and b_sps[0] == sp
                and (cand_end - cand_start) <= cap_delta
                and (cand_end - cand_start) <= timedelta(hours=MAX_WINDOW_HOURS)
                and len(b_toks | set(toks)) <= max_firm_tokens_per_query
            ):
                b_toks.update(toks)
                buckets[-1] = (b_sps, b_toks, cand_start, cand_end)
                continue
        buckets.append(([sp], set(toks), ws_u, we_u))

    firm_id_pred = (
        f"m.{schema.msg_firm_id_norm_field} IN @firm_tokens"
        if schema.msg_firm_id_norm_field
        else f"LOWER(TO_STRING(m.{schema.msg_firm_id_field})) IN @firm_tokens"
    )
    sender_firm_pred = (
        f"m.{schema.msg_sender_firm_norm_field} IN @firm_tokens"
        if schema.msg_sender_firm_norm_field
        else f"LOWER(TO_STRING(m.{schema.msg_sender_firm_field})) IN @firm_tokens"
    )
    time_pred = (
        f"m.{schema.msg_time_field} >= @start_iso "
        f"AND m.{schema.msg_time_field} <= @end_iso_hi "
        f"AND DATE_TIMESTAMP(m.{schema.msg_time_field}) >= @start_epoch_ms "
        f"AND DATE_TIMESTAMP(m.{schema.msg_time_field}) <= @end_epoch_ms"
    )

    emitted: List[Tuple[str, Dict[str, Any]]] = []
    for b_sps, b_toks, b_start, b_end in buckets:
        if (b_end - b_start) > timedelta(hours=MAX_WINDOW_HOURS):
            raise ValueError(
                f"Coalesced bucket exceeds hard guardrail of {MAX_WINDOW_HOURS} hours."
            )
        aql = f"""
    LET sp_rooms = (
      FOR m IN {schema.messages_collection}
        FILTER {time_pred}
           AND m.{schema.msg_sender_field} IN @salesperson_ids
        COLLECT rid = m.{schema.msg_room_field}
        AGGREGATE latest_sp_ts = MAX(m.{schema.msg_time_field})
        SORT latest_sp_ts DESC
        RETURN rid
    )
    LET room_slices = (
      FOR rid IN sp_rooms
        LET ext_hit = FIRST(
          FOR m IN {schema.messages_collection}
            FILTER m.{schema.msg_room_field} == rid
               AND {time_pred}
               AND (
                 {firm_id_pred}
                 OR {sender_firm_pred}
               )
            LIMIT 1
            RETURN 1
        )
        FILTER ext_hit == 1
        LIMIT @max_rooms
        RETURN (
          FOR m IN {schema.messages_collection}
            FILTER m.{schema.msg_room_field} == rid
               AND {time_pred}
            SORT m.{schema.msg_time_field} ASC
            LIMIT @max_messages_per_room
            RETURN {{
              message_id: m.{schema.msg_id_field},
              room_id: m.{schema.msg_room_field},
              room_name: m.{schema.msg_room_name_field},
              room_type: m.{schema.msg_room_type_field},
              event_time_utc: m.{schema.msg_time_field},
              sender_id: m.{schema.msg_sender_field},
              sender_is_internal: m.{schema.msg_sender_internal_field},
              sender_firm: m.{schema.msg_sender_firm_field},
              bbg_firm_id: m.{schema.msg_firm_id_field},
              body_text: m.{schema.msg_text_field}
            }}
        )
    )
    FOR m_out IN FLATTEN(room_slices)
      LIMIT @max_messages
      RETURN m_out
    """.strip()
        assert_read_only_aql(aql)
        bind_vars: Dict[str, Any] = {
            "start_iso": b_start.strftime("%Y-%m-%dT%H:%M:%S"),
            "end_iso_hi": b_end.strftime("%Y-%m-%dT%H:%M:%S") + "z",
            "start_epoch_ms": round(b_start.timestamp() * 1000),
            "end_epoch_ms": round(b_end.timestamp() * 1000),
            "salesperson_ids": sorted(b_sps),
            "firm_tokens": sorted(b_toks),
            "max_rooms": max_rooms_per_query,
            "max_messages_per_room": max_messages_per_room,
            "max_messages": max_messages_total,
        }
        emitted.append((aql, bind_vars))
    return emitted


def build_header_inspection_query(
    collection_name: str,
) -> Tuple[str, Dict[str, Any]]:
    """Return ONLY top-level key names (never message text or client data)."""
    if not _SAFE_IDENT_RE.match(collection_name):
        raise ValueError(f"Unsafe collection name: {collection_name!r}")
    aql = f"""
    FOR doc IN {collection_name}
      LIMIT 1
      RETURN ATTRIBUTES(doc, true)
    """.strip()
    assert_read_only_aql(aql)
    return aql, {}


def build_phase0_diagnostic_bundle(
    schema: ArangoSchemaConfig = ArangoSchemaConfig(),
) -> Dict[str, Any]:
    """Emit read-only Phase 0 header & EXPLAIN payloads for ArangoDB storage inspection."""
    schema.validate()
    t0 = datetime(2026, 12, 7, 13, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=95)
    fallback_q, fallback_binds = build_participant_window_query(
        salesperson_ids=["__SAMPLE_SP_ID__"],
        external_firm_tokens=["__sample_bbg_firm__"],
        window_start=t0,
        window_end=t1,
        schema=schema,
    )
    optin_schema = ArangoSchemaConfig(
        messages_collection=schema.messages_collection,
        rooms_collection=schema.rooms_collection,
        firms_collection=schema.firms_collection,
        msg_room_field=schema.msg_room_field,
        msg_room_name_field=schema.msg_room_name_field,
        msg_room_type_field=schema.msg_room_type_field,
        msg_time_field=schema.msg_time_field,
        msg_sender_field=schema.msg_sender_field,
        msg_sender_internal_field=schema.msg_sender_internal_field,
        msg_sender_firm_field=schema.msg_sender_firm_field,
        msg_firm_id_field=schema.msg_firm_id_field,
        msg_text_field=schema.msg_text_field,
        msg_id_field=schema.msg_id_field,
        msg_firm_id_norm_field="bbg_firm_id_norm",
        msg_sender_firm_norm_field="sender_firm_norm",
    )
    indexed_q, indexed_binds = build_participant_window_query(
        salesperson_ids=["__SAMPLE_SP_ID__"],
        external_firm_tokens=["__sample_bbg_firm__"],
        window_start=t0,
        window_end=t1,
        schema=optin_schema,
    )
    coalesced_q, coalesced_binds = build_coalesced_window_queries(
        [("__SAMPLE_SP_ID__", ["__sample_bbg_firm__"], t0, t1)],
        schema=optin_schema,
    )[0]
    headers = {}
    for col in (schema.messages_collection, schema.rooms_collection, schema.firms_collection):
        hq, hbinds = build_header_inspection_query(col)
        headers[col] = {"query": hq, "bindVars": hbinds}

    return {
        "header_inspections": headers,
        "explain_fallback_cast_plan": {
            "endpoint": "/_api/explain",
            "payload": {"query": fallback_q, "bindVars": fallback_binds},
        },
        "explain_optin_indexed_norm_plan": {
            "endpoint": "/_api/explain",
            "payload": {"query": indexed_q, "bindVars": indexed_binds},
        },
        "explain_coalesced_fused_plan": {
            "endpoint": "/_api/explain",
            "payload": {"query": coalesced_q, "bindVars": coalesced_binds},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read-only ArangoDB AQL query & EXPLAIN diagnostic builder.")
    parser.add_argument(
        "--print-diagnostics",
        action="store_true",
        help="Print JSON bundle of read-only header checks and /_api/explain payloads.",
    )
    cli_args = parser.parse_args()
    if cli_args.print_diagnostics:
        print(json.dumps(build_phase0_diagnostic_bundle(), indent=2))
    else:
        parser.print_help()
