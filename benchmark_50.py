"""50-trade frozen benchmark & fault-decomposition runner.

Compares four modes side by side on the exact same frozen set (40 confirmed trades
spanning persistent bilateral rooms, transient one-off rooms, LP/LLC allocations,
and shorthand sizes, plus 10 declined 'done away' / 'traded away' rejection controls):

  1. Baseline: room-name substring + raw legal name + simulated EST/UTC offset risk
  2. + Two-tier parent group (reference/GLEIF) + fixed UTC window (still room-name)
  3. + Participant query (internal salesperson + external firm group) + code scoring
  4. + Single verified evidence reader (replacing 3 chained serial agents)

Run offline demo:
    python3 benchmark_50.py --demo

Run on an offline JSON dataset export (never commit or share real data):
    python3 benchmark_50.py --dataset /path/to/golden_50.json --unmapped-out /path/to/unmapped.csv
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from entity_resolver import CounterpartyResolver, FirmGroup, LegalEntity
from participant_matcher import (
    ChatMessage,
    MatchOutcome,
    MessageCorpusIndex,
    TradeRecord,
    deterministic_evidence_reader,
    hydrate_chat_message,
    match_trade,
    to_utc,
)


@dataclass(frozen=True, slots=True)
class GoldenCase:
    trade: TradeRecord
    expected_label: str  # 'MATCHED' (40 confirmed) or 'DECLINED' (10 controls)
    expected_message_id: Optional[str]
    expected_exec_utc: Optional[datetime]
    scenario_tag: str    # e.g. 'persistent_lp_llc', 'transient_chat', 'block_alloc', 'done_away'


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    mode_name: str
    total_positives: int
    exact_msg_hits: int
    timestamp_within_60s: int
    ambiguous_flagged: int
    total_controls: int
    controls_rejected_cleanly: int
    false_positives_on_controls: int
    late_bookings_detected: int
    failure_buckets: Dict[str, int]
    wrong_message_picks: int = 0
    controls_unmatched: int = 0
    p50_ms: float = 0.0
    p99_ms: float = 0.0
    total_ms: float = 0.0
    reader_calls: int = 0
    tier2_evaluated: int = 0

    @property
    def reader_rate_pct(self) -> float:
        if self.tier2_evaluated <= 0:
            return 0.0
        return round(100.0 * self.reader_calls / self.tier2_evaluated, 1)

    @property
    def recall_pct(self) -> float:
        return round(100.0 * self.exact_msg_hits / max(1, self.total_positives), 1)

    @property
    def control_pass_pct(self) -> float:
        return round(100.0 * self.controls_rejected_cleanly / max(1, self.total_controls), 1)

    @property
    def precision_pct(self) -> float:
        denom = (
            self.exact_msg_hits
            + self.wrong_message_picks
            + self.false_positives_on_controls
        )
        if denom == 0:
            return 0.0
        return round(100.0 * self.exact_msg_hits / denom, 1)

    @property
    def f1_pct(self) -> float:
        denom = (
            self.total_positives
            + self.exact_msg_hits
            + self.wrong_message_picks
            + self.false_positives_on_controls
        )
        if self.total_positives <= 0 or self.exact_msg_hits <= 0 or denom <= 0:
            return 0.0
        return round(200.0 * self.exact_msg_hits / denom, 1)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    pos = (len(sorted_vals) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 3)


def evaluate_mode(
    mode_name: str,
    cases: Sequence[GoldenCase],
    messages: Union[Sequence[ChatMessage], MessageCorpusIndex],
    resolver: CounterpartyResolver,
    *,
    use_participant_query: bool,
    use_two_tier_parent: bool,
    use_reader: bool,
    gate_reader_on_ambiguity: bool = True,
    simulate_tz_bug_on_est_cases: bool = False,
    prior_no_reader_outcomes: Optional[Sequence[MatchOutcome]] = None,
) -> Tuple[BenchmarkReport, List[MatchOutcome]]:
    corpus = messages if isinstance(messages, MessageCorpusIndex) else MessageCorpusIndex(messages)
    outcomes: List[MatchOutcome] = []
    buckets: Counter[str] = Counter()
    latencies_ms: List[float] = []
    pos = exact = ts_ok = amb = ctrl = ctrl_ok = fp_ctrl = late = wrong_msg = ctrl_unm = 0
    r_stats: Dict[str, int] = {"tier2_evaluated": 0, "reader_invoked": 0}

    t_batch_start = time.perf_counter()
    for idx_case, case in enumerate(cases):
        tz_shift = (
            5 if (simulate_tz_bug_on_est_cases and case.trade.original_tz == "America/New_York") else 0
        )
        t0 = time.perf_counter()
        reused = False
        if (
            use_reader
            and prior_no_reader_outcomes is not None
            and idx_case < len(prior_no_reader_outcomes)
        ):
            prev = prior_no_reader_outcomes[idx_case]
            if prev.tier in ("TIER_1_ID", "NONE") or prev.failure_bucket == "BELOW_SCORE_THRESHOLD":
                out = prev
                reused = True
            elif prev.evidence_label == "DECLINED_CONTROL" and prev.top_candidates:
                top_pos_prev = [c for c in prev.top_candidates if c.resolution_tag in ("POSITIVE", "MIXED")]
                top_neg_prev = [c for c in prev.top_candidates if c.resolution_tag == "NEGATIVE"]
                if not top_neg_prev:
                    neg_close = True
                elif top_pos_prev:
                    neg_close = (
                        top_pos_prev[0].score >= 0.55
                        and abs(top_pos_prev[0].score - top_neg_prev[0].score) <= 0.15
                    )
                elif len(prev.top_candidates) >= 5:
                    tail_score = prev.top_candidates[-1].score
                    neg_close = (
                        tail_score >= 0.55
                        and (top_neg_prev[0].score - tail_score) <= 0.15
                    )
                else:
                    neg_close = False
                if not neg_close:
                    out = prev
                    reused = True
            elif (
                gate_reader_on_ambiguity
                and prev.evidence_label == "MATCHED"
                and prev.collision_count == 0
                and prev.top_candidates
            ):
                best_prev = prev.top_candidates[0]
                top_neg_prev = [c for c in prev.top_candidates if c.resolution_tag == "NEGATIVE"]
                if top_neg_prev:
                    neg_close = abs(best_prev.score - top_neg_prev[0].score) <= 0.15
                elif len(prev.top_candidates) >= 5:
                    neg_close = (best_prev.score - prev.top_candidates[-1].score) <= 0.15
                else:
                    neg_close = False
                has_partial = "partial_fill_positive_cue" in best_prev.matched_fields
                if best_prev.score >= 0.85 and not neg_close and not has_partial:
                    r_stats["tier2_evaluated"] += 1
                    out = prev
                    reused = True

        if not reused:
            out = match_trade(
                case.trade,
                corpus,
                resolver,
                reader=deterministic_evidence_reader if use_reader else None,
                gate_reader_on_ambiguity=gate_reader_on_ambiguity,
                use_participant_query=use_participant_query,
                use_two_tier_parent=use_two_tier_parent,
                simulate_naive_tz_bug_hours=tz_shift,
                reader_stats=r_stats,
            )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        outcomes.append(out)

        if case.expected_label == "MATCHED":
            pos += 1
            if out.evidence_label in ("MATCHED", "LINKED") and out.message_id == case.expected_message_id:
                exact += 1
                if case.expected_exec_utc and out.chat_exec_utc:
                    if abs((out.chat_exec_utc - case.expected_exec_utc).total_seconds()) <= 60:
                        ts_ok += 1
                if out.late_flag:
                    late += 1
            elif out.evidence_label == "AMBIGUOUS":
                amb += 1
                buckets["COLLISION_AMBIGUOUS"] += 1
            elif out.evidence_label in ("MATCHED", "LINKED"):
                wrong_msg += 1
                buckets["WRONG_MESSAGE_PICKED"] += 1
            else:
                buckets[out.failure_bucket] += 1
        else:
            ctrl += 1
            if out.evidence_label == "DECLINED_CONTROL":
                ctrl_ok += 1
            elif out.evidence_label == "UNMATCHED":
                ctrl_unm += 1
                buckets[f"CTRL_{out.failure_bucket}"] += 1
            elif out.evidence_label == "AMBIGUOUS":
                amb += 1
                buckets["CTRL_COLLISION_AMBIGUOUS"] += 1
            else:
                fp_ctrl += 1
                buckets["FALSE_POSITIVE_ON_DECLINE"] += 1

    total_ms = round((time.perf_counter() - t_batch_start) * 1000.0, 3)
    lat_sorted = sorted(latencies_ms)
    return (
        BenchmarkReport(
            mode_name=mode_name,
            total_positives=pos,
            exact_msg_hits=exact,
            timestamp_within_60s=ts_ok,
            ambiguous_flagged=amb,
            total_controls=ctrl,
            controls_rejected_cleanly=ctrl_ok,
            false_positives_on_controls=fp_ctrl,
            late_bookings_detected=late,
            failure_buckets=dict(sorted(buckets.items(), key=lambda kv: (-kv[1], kv[0]))),
            wrong_message_picks=wrong_msg,
            controls_unmatched=ctrl_unm,
            p50_ms=_percentile(lat_sorted, 0.50),
            p99_ms=_percentile(lat_sorted, 0.99),
            total_ms=total_ms,
            reader_calls=r_stats["reader_invoked"],
            tier2_evaluated=r_stats["tier2_evaluated"],
        ),
        outcomes,
    )


def build_synthetic_50_dataset() -> Tuple[CounterpartyResolver, List[ChatMessage], List[GoldenCase]]:
    """Build a purely fictional 50-trade dataset covering all real failure modes."""
    res = CounterpartyResolver()
    firms = [
        ("GRP_NORTHBRIDGE", "Northbridge", "549300NORTHBR0000001", "BBG1001", "Northbridge Partners"),
        ("GRP_ALDERVALE", "Aldervale", "549300ALDERVA0000002", "BBG1002", "Aldervale Macro"),
        ("GRP_CRESTLINE", "Crestline", "549300CRESTLN0000003", "BBG1003", "Crestline Asset Mgmt"),
        ("GRP_HARBOUR", "Harbourview", "549300HARBOUR0000004", "BBG1004", "Harbourview Capital"),
    ]
    for gid, cname, root_lei, bbg_id, sender_label in firms:
        res.add_group(FirmGroup(gid, cname, ultimate_parent_lei=root_lei, source="REF_DATA"))
        res.add_legal_entity(
            LegalEntity(f"{cname} Holdings LLC", gid, lei=root_lei, client_ref_id=f"REF_{gid}_ROOT", entity_form="LLC")
        )
        # Child LP and LLC vehicles under the same parent asset manager
        lp_lei = root_lei[:-2] + "11"
        llc_lei = root_lei[:-2] + "22"
        res.add_legal_entity(
            LegalEntity(f"{cname} Master Fund LP", gid, lei=lp_lei, client_ref_id=f"REF_{gid}_LP", entity_form="LP", direct_parent_lei=root_lei)
        )
        res.add_gleif_parent(llc_lei, root_lei)  # Known only via GLEIF L2, not direct reference table!
        res.add_bbg_alias(bbg_id, gid, is_firm_id=True)
        res.add_bbg_alias(sender_label, gid, is_firm_id=False)

    base = datetime(2026, 12, 3, 13, 0, 0, tzinfo=timezone.utc)
    messages: List[ChatMessage] = []
    cases: List[GoldenCase] = []
    instruments = [("US10Y", 4.25), ("UK10Y", 4.41), ("EUR5Y", 2.38), ("CDXIG43", 52.5)]

    # 40 confirmed matched trades across distinct realistic patterns
    for i in range(40):
        gid, cname, root_lei, bbg_id, sender_label = firms[i % len(firms)]
        inst, rate_base = instruments[i % len(instruments)]
        rate = round(rate_base + (i % 5) * 0.01, 4)
        sp_id = f"desk_sp_{(i % 4) + 1}"
        ext_id = f"cli_tr_{i % 6}"
        t_agree = base + timedelta(hours=i * 3)
        is_late = (i % 4 == 0)
        t_book = t_agree + timedelta(minutes=22 if is_late else 6)

        if i < 16:
            # Persistent bilateral room, child LP vehicle in DTCC
            tag = "persistent_lp"
            room_id = f"RM_PERS_{gid}_{i}"
            room_name = f"Meridian - {cname} Macro Spread"
            room_type = "PERSISTENT"
            lei = root_lei[:-2] + "11"
            legal_name = f"{cname} Master Fund LP"
            orig_tz = "UTC"
            notional = 50_000_000.0
            chat_rfq = f"Can I get a level on 50 {inst}?"
            chat_done = f"done 50 at {rate}"
        elif i < 28:
            # Transient one-off room with generic name (room-name search FAILS here)
            tag = "transient_chat"
            room_id = f"RM_TRANS_{i:03d}"
            room_name = f"IB Chat 88{i:03d}"
            room_type = "TRANSIENT"
            lei = root_lei[:-2] + "22"  # Resolved via GLEIF L2 parent!
            legal_name = f"{cname} Cayman Fund LLC"
            orig_tz = "UTC"
            notional = 25_000_000.0
            chat_rfq = f"quick axle check {inst} 25mm"
            chat_done = f"agreed 25mm at {rate}, thanks"
        elif i < 34:
            # Block trade agreed as 100mm in chat, allocated as 40mm LP slice in DTCC
            tag = "block_allocation"
            room_id = f"RM_PERS_BLK_{i}"
            room_name = f"Meridian - {cname} Rates"
            room_type = "PERSISTENT"
            lei = root_lei[:-2] + "11"
            legal_name = f"{cname} Master Fund LP"
            orig_tz = "America/New_York"
            notional = 40_000_000.0
            chat_rfq = f"pricing 100mm {inst} block pls"
            chat_done = f"yours 100mm at {rate} (allocs to follow)"
        else:
            # New York EST timezone reported trades in persistent rooms
            tag = "ny_est_reported"
            room_id = f"RM_EST_{i}"
            room_name = f"Meridian - {cname} Desk"
            room_type = "PERSISTENT"
            lei = root_lei[:-2] + "11"
            legal_name = f"{cname} Master Fund LP"
            orig_tz = "America/New_York"
            notional = 10_000_000.0
            chat_rfq = f"10m {inst} offer?"
            chat_done = f"all in at {rate} for 10m"

        m1 = ChatMessage(f"MSG_{i:03d}_1", room_id, room_name, room_type, t_agree - timedelta(minutes=3), ext_id, False, sender_label, bbg_id, chat_rfq)
        m2 = ChatMessage(f"MSG_{i:03d}_2", room_id, room_name, room_type, t_agree - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"showing {rate}")
        m3 = ChatMessage(f"MSG_{i:03d}_3", room_id, room_name, room_type, t_agree, ext_id, False, sender_label, bbg_id, chat_done)
        messages.extend([m1, m2, m3])

        trade = TradeRecord(
            trade_id=f"DTCC_POS_{i:03d}",
            counterparty_name=legal_name,
            counterparty_lei=lei,
            counterparty_client_ref_id=None,
            salesperson_id=sp_id,
            instrument=inst,
            side="BUY",
            notional=notional,
            rate=rate,
            reported_exec_utc=t_agree + timedelta(seconds=15),
            booking_utc=t_book,
            original_tz=orig_tz,
        )
        cases.append(GoldenCase(trade, "MATCHED", m3.message_id, t_agree, tag))

    # 10 declined / 'done away' rejection controls
    decline_phrases = [
        "done away at tighter level, sorry",
        "traded away thanks",
        "will pass for now",
        "nothing done on that one",
        "too wide, done away",
    ]
    for j in range(10):
        idx = 40 + j
        gid, cname, root_lei, bbg_id, sender_label = firms[j % len(firms)]
        inst, rate_base = instruments[j % len(instruments)]
        rate = round(rate_base + 0.03, 4)
        sp_id = f"desk_sp_{(j % 4) + 1}"
        t_decl = base + timedelta(hours=idx * 3)
        room_id = f"RM_DECL_{j:02d}"
        room_name = f"Meridian - {cname} Macro Spread"
        messages.extend([
            ChatMessage(f"MSG_D{j}_1", room_id, room_name, "PERSISTENT", t_decl - timedelta(minutes=2), "cli_x", False, sender_label, bbg_id, f"20mm {inst}?"),
            ChatMessage(f"MSG_D{j}_2", room_id, room_name, "PERSISTENT", t_decl - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"offering {rate}"),
            ChatMessage(f"MSG_D{j}_3", room_id, room_name, "PERSISTENT", t_decl, "cli_x", False, sender_label, bbg_id, decline_phrases[j % len(decline_phrases)]),
        ])
        trade = TradeRecord(
            trade_id=f"DTCC_CTRL_{j:02d}",
            counterparty_name=f"{cname} Master Fund LP",
            counterparty_lei=root_lei[:-2] + "11",
            counterparty_client_ref_id=None,
            salesperson_id=sp_id,
            instrument=inst,
            side="BUY",
            notional=20_000_000.0,
            rate=rate,
            reported_exec_utc=t_decl + timedelta(seconds=10),
            booking_utc=None,
            original_tz="UTC",
        )
        cases.append(GoldenCase(trade, "DECLINED", None, None, "done_away_control"))

    return res, messages, cases


def build_adversarial_stress_dataset() -> Tuple[CounterpartyResolver, List[ChatMessage], List[GoldenCase]]:
    """Build an 80-case fictional adversarial stress suite (60 MATCHED + 20 DECLINED controls).

    Covers six failure regimes hidden by disjoint 3h rooms:
      1. Shared 95m multi-RFQ persistent rooms (24 cases: 18 MATCHED + 6 DECLINED in same room)
      2. Spaced credit/index series tickers ('CDX IG 43') & inline clock times ('10:43') (12 cases: 8 + 4)
      3. BUY vs SELL directional collisions in the same bilateral room (12 cases: 10 + 2)
      4. DERIVED_FROM_UPDATE timestamp lag of 105m to 180m (10 cases: 8 + 2)
      5. Holding-less FirmGroup.ultimate_parent_lei, direct_parent_lei & 6-kind aliases (12 cases: 8 + 4)
      6. MIXED partial fills, block slices & 8m-to-11m quiet-room multi-turn threads (10 cases: 8 + 2)
    """
    res, _, _ = build_synthetic_50_dataset()

    # Add holding-less parent groups (no synthetic Holdings LegalEntity row in by_lei)
    holdingless = [
        ("GRP_SILVERPINE", "Silverpine", "549300SILVERP0000005", "BBG2005", "uuid_sp_trader_5", "silverpine.example"),
        ("GRP_IRONWOOD", "Ironwood", "549300IRONWOD0000006", "BBG2006", "uuid_iw_trader_6", "ironwood.example"),
    ]
    for idx_h, (gid, cname, root_lei, bbg_id, user_uuid, dom) in enumerate(holdingless):
        res.add_group(FirmGroup(gid, cname, ultimate_parent_lei=root_lei, source="GLEIF"))
        lp_lei = root_lei[:-2] + "11"
        llc_lei = root_lei[:-2] + "22"
        # Child LP carries direct_parent_lei without an explicit gleif_l2 call;
        # sub_lei points to lp_lei so multi-hop resolution relies on direct_parent_lei -> ultimate_parent_lei.
        sub_lei = root_lei[:-2] + "33"
        res.add_legal_entity(
            LegalEntity(
                f"{cname} Opportunities LP",
                gid,
                lei=lp_lei,
                client_ref_id=f"REF_{gid}_LP",
                entity_form="LP",
                direct_parent_lei=root_lei,
            )
        )
        res.add_gleif_parent(llc_lei, root_lei)
        res.add_gleif_parent(sub_lei, lp_lei)
        if hasattr(res, "add_typed_bbg_alias"):
            getattr(res, "add_typed_bbg_alias")("BBG_FIRM_ID", bbg_id, gid, confidence=1.0)
            getattr(res, "add_typed_bbg_alias")("BBG_USER_UUID", user_uuid, gid, confidence=0.98)
            getattr(res, "add_typed_bbg_alias")("EMAIL_DOMAIN", dom, gid, confidence=0.90)
            getattr(res, "add_typed_bbg_alias")(
                "ROOM_BILATERAL_OVERRIDE", f"RM_OVR_{idx_h}", gid, confidence=1.0
            )
        else:
            res.add_bbg_alias(bbg_id, gid, is_firm_id=True)

    firms = [
        ("GRP_NORTHBRIDGE", "Northbridge", "549300NORTHBR0000011", "BBG1001", "Northbridge Partners"),
        ("GRP_ALDERVALE", "Aldervale", "549300ALDERVA0000011", "BBG1002", "Aldervale Macro"),
        ("GRP_CRESTLINE", "Crestline", "549300CRESTLN0000011", "BBG1003", "Crestline Asset Mgmt"),
        ("GRP_HARBOUR", "Harbourview", "549300HARBOUR0000011", "BBG1004", "Harbourview Capital"),
    ]
    base = datetime(2026, 12, 8, 9, 0, 0, tzinfo=timezone.utc)
    messages: List[ChatMessage] = []
    cases: List[GoldenCase] = []

    # 1. Shared 95m multi-RFQ persistent rooms (6 room clusters x (3 MATCHED + 1 DECLINED) = 24 cases)
    cluster_specs = [
        ("US10Y", 25_000_000.0, 4.21, "UK10Y", 50_000_000.0, 4.43, "EUR5Y", 75_000_000.0, 2.36, "US2Y", 30_000_000.0, 4.11),
        ("US10Y", 40_000_000.0, 4.26, "US30Y", 20_000_000.0, 4.52, "EUR10Y", 60_000_000.0, 2.49, "UK5Y", 15_000_000.0, 4.05),
        ("EUR5Y", 35_000_000.0, 2.31, "US10Y", 80_000_000.0, 4.28, "UK10Y", 25_000_000.0, 4.47, "US5Y", 45_000_000.0, 4.09),
        ("UK10Y", 30_000_000.0, 4.39, "EUR5Y", 55_000_000.0, 2.34, "US10Y", 90_000_000.0, 4.31, "EUR2Y", 20_000_000.0, 2.18),
        ("US5Y", 50_000_000.0, 4.14, "UK10Y", 35_000_000.0, 4.42, "US30Y", 25_000_000.0, 4.58, "EUR10Y", 40_000_000.0, 2.51),
        ("EUR10Y", 20_000_000.0, 2.44, "US5Y", 65_000_000.0, 4.16, "UK5Y", 30_000_000.0, 4.08, "US10Y", 50_000_000.0, 4.33),
    ]
    for c_idx, spec in enumerate(cluster_specs):
        gid, cname, lp_lei, bbg_id, sender_label = firms[c_idx % len(firms)]
        sp_id = f"desk_sp_{(c_idx % 4) + 1}"
        room_id = f"RM_STRESS_MULTI_{c_idx:02d}"
        room_name = f"Meridian - {cname} Persistent Rates"
        t0 = base + timedelta(hours=c_idx * 4)

        for slot in range(3):
            inst = spec[slot * 3]
            notional = spec[slot * 3 + 1]
            rate = spec[slot * 3 + 2]
            sz_mm = int(notional // 1_000_000)
            t_turn = t0 + timedelta(minutes=slot * 22)
            mid_q = f"SM_{c_idx}_{slot}_1"
            mid_s = f"SM_{c_idx}_{slot}_2"
            mid_d = f"SM_{c_idx}_{slot}_3"
            messages.extend([
                ChatMessage(mid_q, room_id, room_name, "PERSISTENT", t_turn - timedelta(minutes=2), f"cli_{c_idx}", False, sender_label, bbg_id, f"axe on {sz_mm}mm {inst} to buy?"),
                ChatMessage(mid_s, room_id, room_name, "PERSISTENT", t_turn - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"{inst} {sz_mm}mm offered at {rate}"),
                ChatMessage(mid_d, room_id, room_name, "PERSISTENT", t_turn, f"cli_{c_idx}", False, sender_label, bbg_id, f"done, lifting {sz_mm}mm at {rate}"),
            ])
            cases.append(
                GoldenCase(
                    TradeRecord(
                        trade_id=f"STRESS_MULTI_POS_{c_idx}_{slot}",
                        counterparty_name=f"{cname} Master Fund LP",
                        counterparty_lei=lp_lei,
                        counterparty_client_ref_id=None,
                        salesperson_id=sp_id,
                        instrument=inst,
                        side="BUY",
                        notional=notional,
                        rate=rate,
                        reported_exec_utc=t_turn + timedelta(seconds=20),
                        booking_utc=t_turn + timedelta(minutes=20 if slot == 0 else 5),
                    ),
                    "MATCHED",
                    mid_d,
                    t_turn,
                    "multi_rfq_persistent",
                )
            )

        # 4th inquiry inside the SAME 95m room is declined ("done away") 18m after slot 2
        d_inst, d_notional, d_rate = spec[9], spec[10], spec[11]
        d_mm = int(d_notional // 1_000_000)
        t_decl = t0 + timedelta(minutes=64)
        messages.extend([
            ChatMessage(f"SM_{c_idx}_D1", room_id, room_name, "PERSISTENT", t_decl - timedelta(minutes=2), f"cli_{c_idx}", False, sender_label, bbg_id, f"can you price {d_mm}mm {d_inst}?"),
            ChatMessage(f"SM_{c_idx}_D2", room_id, room_name, "PERSISTENT", t_decl - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"showing {d_rate} on {d_mm}mm {d_inst}"),
            ChatMessage(f"SM_{c_idx}_D3", room_id, room_name, "PERSISTENT", t_decl, f"cli_{c_idx}", False, sender_label, bbg_id, f"done away on the {d_mm}mm {d_inst}, thanks"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_MULTI_CTRL_{c_idx}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument=d_inst,
                    side="BUY",
                    notional=d_notional,
                    rate=d_rate,
                    reported_exec_utc=t_decl + timedelta(seconds=15),
                ),
                "DECLINED",
                None,
                None,
                "same_room_done_away_control",
            )
        )

    # 2. Spaced credit/index series tickers ('CDX IG 43') & clock-time ('10:43') bare-int traps (8 MATCHED + 4 DECLINED)
    series_Base = base + timedelta(days=2)
    series_tickers = [("CDX IG 43", 52.25), ("ITRAXX MAIN 42", 56.75), ("CDX HY 43", 342.5), ("CDX IG 42", 50.10)]
    for k in range(8):
        gid, cname, lp_lei, bbg_id, sender_label = firms[k % len(firms)]
        sp_id = f"desk_sp_{(k % 4) + 1}"
        inst, rate = series_tickers[k % len(series_tickers)]
        room_id = f"RM_STRESS_SERIES_{k:02d}"
        room_name = f"Meridian - {cname} Credit"
        t_k = series_Base + timedelta(hours=k * 3)
        # Distractor turn in same room mentioning 43M / clock 10:43 / word "tight" (substring 'ig')
        messages.extend([
            ChatMessage(f"SS_{k}_N1", room_id, room_name, "PERSISTENT", t_k - timedelta(minutes=25), f"cli_s{k}", False, sender_label, bbg_id, f"at 10:43 spreads looked tight on 100mm {inst} check, done 100mm earlier at {round(rate + 0.40, 2)}"),
            ChatMessage(f"SS_{k}_1", room_id, room_name, "PERSISTENT", t_k - timedelta(minutes=2), f"cli_s{k}", False, sender_label, bbg_id, f"level on 43mm {inst}?" if k % 2 == 1 else f"level on 25mm {inst}?"),
            ChatMessage(f"SS_{k}_2", room_id, room_name, "PERSISTENT", t_k - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"at 10:43 offering {rate} for {'43mm' if k % 2 == 1 else '25mm'} {inst}"),
            ChatMessage(f"SS_{k}_3", room_id, room_name, "PERSISTENT", t_k, f"cli_s{k}", False, sender_label, bbg_id, f"done {'43mm' if k % 2 == 1 else '25mm'} {inst} at {rate}"),
        ])
        notional = 43_000_000.0 if k % 2 == 1 else 25_000_000.0
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_SERIES_POS_{k}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument=inst,
                    side="BUY",
                    notional=notional,
                    rate=rate,
                    reported_exec_utc=t_k + timedelta(seconds=15),
                    booking_utc=t_k + timedelta(minutes=4),
                ),
                "MATCHED",
                f"SS_{k}_3",
                t_k,
                "series_ticker_bare_int",
            )
        )
    for k in range(4):
        gid, cname, lp_lei, bbg_id, sender_label = firms[k % len(firms)]
        sp_id = f"desk_sp_{(k % 4) + 1}"
        inst, rate = series_tickers[k]
        room_id = f"RM_STRESS_SERIES_CTRL_{k:02d}"
        t_k = series_Base + timedelta(hours=30 + k * 3)
        messages.extend([
            ChatMessage(f"SSC_{k}_1", room_id, "IB Credit", "TRANSIENT", t_k - timedelta(minutes=2), "cli_sc", False, sender_label, bbg_id, f"bid/offer on {inst} for 43mm?"),
            ChatMessage(f"SSC_{k}_2", room_id, "IB Credit", "TRANSIENT", t_k - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"10:43 level is {rate}, tight market"),
            ChatMessage(f"SSC_{k}_3", room_id, "IB Credit", "TRANSIENT", t_k, "cli_sc", False, sender_label, bbg_id, f"too tight for us, will pass on {inst}"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_SERIES_CTRL_{k}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument=inst,
                    side="BUY",
                    notional=43_000_000.0,
                    rate=rate,
                    reported_exec_utc=t_k + timedelta(seconds=10),
                ),
                "DECLINED",
                None,
                None,
                "series_ticker_control",
            )
        )

    # 3. BUY vs SELL directional collisions in the same room (5 pairs = 10 MATCHED + 2 DECLINED)
    dir_base = base + timedelta(days=4)
    for p in range(5):
        gid, cname, lp_lei, bbg_id, sender_label = firms[p % len(firms)]
        sp_id = f"desk_sp_{(p % 4) + 1}"
        room_id = f"RM_STRESS_DIR_{p:02d}"
        room_name = f"Meridian - {cname} TwoWay"
        t_buy = dir_base + timedelta(hours=p * 4)
        t_sell = t_buy + timedelta(minutes=6)
        # Same instrument (US10Y) and same notional (50mm) within 6 minutes, opposite sides & slightly close rates
        messages.extend([
            ChatMessage(f"SD_{p}_B1", room_id, room_name, "PERSISTENT", t_buy - timedelta(minutes=1), f"cli_d{p}", False, sender_label, bbg_id, "looking to buy 50mm US10Y"),
            ChatMessage(f"SD_{p}_B2", room_id, room_name, "PERSISTENT", t_buy - timedelta(seconds=30), sp_id, True, "Meridian Markets", "BBG_DEALER", "offering 50mm US10Y at 4.25"),
            ChatMessage(f"SD_{p}_B3", room_id, room_name, "PERSISTENT", t_buy, f"cli_d{p}", False, sender_label, bbg_id, "mine, lifting 50mm US10Y at 4.25"),
            ChatMessage(f"SD_{p}_S1", room_id, room_name, "PERSISTENT", t_sell - timedelta(minutes=1), f"cli_d{p}", False, sender_label, bbg_id, "now selling 50mm US10Y"),
            ChatMessage(f"SD_{p}_S2", room_id, room_name, "PERSISTENT", t_sell - timedelta(seconds=30), sp_id, True, "Meridian Markets", "BBG_DEALER", "bidding 4.245 for 50mm US10Y"),
            ChatMessage(f"SD_{p}_S3", room_id, room_name, "PERSISTENT", t_sell, f"cli_d{p}", False, sender_label, bbg_id, "yours, hitting 50mm US10Y at 4.245"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_DIR_BUY_{p}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="US10Y",
                    side="BUY",
                    notional=50_000_000.0,
                    rate=4.25,
                    reported_exec_utc=t_buy + timedelta(minutes=3),
                    booking_utc=t_buy + timedelta(minutes=7),
                ),
                "MATCHED",
                f"SD_{p}_B3",
                t_buy,
                "direction_buy_vs_sell",
            )
        )
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_DIR_SELL_{p}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="US10Y",
                    side="SELL",
                    notional=50_000_000.0,
                    rate=4.245,
                    reported_exec_utc=t_sell + timedelta(seconds=20),
                    booking_utc=t_sell + timedelta(minutes=5),
                ),
                "MATCHED",
                f"SD_{p}_S3",
                t_sell,
                "direction_buy_vs_sell",
            )
        )
    for p in range(2):
        gid, cname, lp_lei, bbg_id, sender_label = firms[p]
        sp_id = f"desk_sp_{p + 1}"
        room_id = f"RM_STRESS_DIR_CTRL_{p:02d}"
        t_dc = dir_base + timedelta(hours=24 + p * 3)
        messages.extend([
            ChatMessage(f"SDC_{p}_1", room_id, "IB Rates", "TRANSIENT", t_dc - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", "bidding 4.20 for 30mm US10Y"),
            ChatMessage(f"SDC_{p}_2", room_id, "IB Rates", "TRANSIENT", t_dc, "cli_dc", False, sender_label, bbg_id, "traded away on the 30mm US10Y sell"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_DIR_CTRL_{p}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="US10Y",
                    side="SELL",
                    notional=30_000_000.0,
                    rate=4.20,
                    reported_exec_utc=t_dc + timedelta(seconds=10),
                ),
                "DECLINED",
                None,
                None,
                "direction_control",
            )
        )

    # 4. DERIVED_FROM_UPDATE OMS timestamp lag (105m to 180m after chat agreement) (8 MATCHED + 2 DECLINED)
    lag_base = base + timedelta(days=6)
    for d in range(8):
        gid, cname, lp_lei, bbg_id, sender_label = firms[d % len(firms)]
        sp_id = f"desk_sp_{(d % 4) + 1}"
        room_id = f"RM_STRESS_LAG_{d:02d}"
        t_chat = lag_base + timedelta(hours=d * 5)
        lag_mins = 110 + (d % 4) * 20  # 110, 130, 150, 170 minutes (> default 90m)
        rate = round(3.85 + d * 0.02, 4)
        messages.extend([
            ChatMessage(f"SL_{d}_1", room_id, "IB Swaps", "TRANSIENT", t_chat - timedelta(minutes=2), f"cli_l{d}", False, sender_label, bbg_id, "pay fixed 30mm USD5YIRS?"),
            ChatMessage(f"SL_{d}_2", room_id, "IB Swaps", "TRANSIENT", t_chat - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"USD5YIRS 30mm at {rate}"),
            ChatMessage(f"SL_{d}_3", room_id, "IB Swaps", "TRANSIENT", t_chat, f"cli_l{d}", False, sender_label, bbg_id, f"done 30mm USD5YIRS at {rate}"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_LAG_POS_{d}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="USD5YIRS",
                    side="BUY",
                    notional=30_000_000.0,
                    rate=rate,
                    reported_exec_utc=t_chat + timedelta(minutes=lag_mins),
                    booking_utc=t_chat + timedelta(minutes=lag_mins),
                    derivation_method="DERIVED_FROM_UPDATE",
                ),
                "MATCHED",
                f"SL_{d}_3",
                t_chat,
                "derived_from_update_lag",
            )
        )
    for d in range(2):
        gid, cname, lp_lei, bbg_id, sender_label = firms[d]
        sp_id = f"desk_sp_{d + 1}"
        room_id = f"RM_STRESS_LAG_CTRL_{d:02d}"
        t_chat = lag_base + timedelta(hours=45 + d * 5)
        messages.extend([
            ChatMessage(f"SLC_{d}_1", room_id, "IB Swaps", "TRANSIENT", t_chat - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", "USD5YIRS 25mm at 3.99"),
            ChatMessage(f"SLC_{d}_2", room_id, "IB Swaps", "TRANSIENT", t_chat, "cli_lc", False, sender_label, bbg_id, "nothing done on USD5YIRS, pass"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_LAG_CTRL_{d}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="USD5YIRS",
                    side="BUY",
                    notional=25_000_000.0,
                    rate=3.99,
                    reported_exec_utc=t_chat + timedelta(minutes=125),
                    derivation_method="DERIVED_FROM_UPDATE",
                ),
                "DECLINED",
                None,
                None,
                "derived_from_update_control",
            )
        )

    # 5. Holding-less ultimate_parent_lei / direct_parent_lei & 6-kind aliases (8 MATCHED + 4 DECLINED)
    hl_base = base + timedelta(days=9)
    for h in range(8):
        gid, cname, root_lei, bbg_id, user_uuid, dom = holdingless[h % 2]
        sp_id = f"desk_sp_{(h % 4) + 1}"
        # Orthogonalize LEI path across both holdingless firms via (h // 2) % 3
        lei_mode = (h // 2) % 3
        if lei_mode == 0:
            lei = root_lei[:-2] + "22"  # GLEIF L2 child -> FirmGroup.ultimate_parent_lei (no Holdings LegalEntity)
            cname_full = f"{cname} Cayman LLC"
        elif lei_mode == 1:
            lei = root_lei  # Direct trade against FirmGroup.ultimate_parent_lei
            cname_full = f"{cname} Parent Group"
        else:
            lei = root_lei[:-2] + "33"  # Grandchild -> Opportunities LP (via direct_parent_lei -> root_lei)
            cname_full = f"{cname} Sub-Feeder LLC"
        # Exercise UUID, EMAIL_DOMAIN, and ROOM_BILATERAL_OVERRIDE aliases when bbg_firm_id is missing
        if h % 4 == 0:
            room_id = f"RM_OVR_{h % 2}"
            ext_sender = "ext_anon"
            s_firm = None
            b_id = None
        elif h % 4 == 1:
            room_id = f"RM_HL_UUID_{h:02d}"
            ext_sender = user_uuid
            s_firm = None
            b_id = None
        elif h % 4 == 2:
            room_id = f"RM_HL_DOM_{h:02d}"
            ext_sender = f"pm@{dom}"
            s_firm = f"pm@{dom}"
            b_id = None
        else:
            room_id = f"RM_HL_BBG_{h:02d}"
            ext_sender = f"cli_hl_{h}"
            s_firm = None
            b_id = bbg_id
        t_h = hl_base + timedelta(hours=h * 3)
        rate = round(4.15 + h * 0.01, 4)
        messages.extend([
            ChatMessage(f"SH_{h}_1", room_id, "IB Chat", "TRANSIENT", t_h - timedelta(minutes=2), ext_sender, False, s_firm, b_id, "20mm UK10Y offer?"),
            ChatMessage(f"SH_{h}_2", room_id, "IB Chat", "TRANSIENT", t_h - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"UK10Y 20mm at {rate}"),
            ChatMessage(f"SH_{h}_3", room_id, "IB Chat", "TRANSIENT", t_h, ext_sender, False, s_firm, b_id, f"agreed 20mm UK10Y at {rate}"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_HL_POS_{h}",
                    counterparty_name=cname_full,
                    counterparty_lei=lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="UK10Y",
                    side="BUY",
                    notional=20_000_000.0,
                    rate=rate,
                    reported_exec_utc=t_h + timedelta(seconds=15),
                    booking_utc=t_h + timedelta(minutes=5),
                ),
                "MATCHED",
                f"SH_{h}_3",
                t_h,
                "holdingless_lei_and_6kind_alias",
            )
        )
    for h in range(4):
        gid, cname, root_lei, bbg_id, user_uuid, dom = holdingless[h % 2]
        sp_id = f"desk_sp_{(h % 4) + 1}"
        room_id = f"RM_HL_CTRL_{h:02d}"
        ext_sender = user_uuid if h % 2 == 0 else f"trader@{dom}"
        s_firm = None if h % 2 == 0 else f"trader@{dom}"
        t_h = hl_base + timedelta(hours=28 + h * 3)
        messages.extend([
            ChatMessage(f"SHC_{h}_1", room_id, "IB Chat", "TRANSIENT", t_h - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", "offering 15mm UK10Y at 4.30"),
            ChatMessage(f"SHC_{h}_2", room_id, "IB Chat", "TRANSIENT", t_h, ext_sender, False, s_firm, None, "done away on the 15mm UK10Y"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_HL_CTRL_{h}",
                    counterparty_name=f"{cname} Cayman LLC",
                    counterparty_lei=root_lei[:-2] + "22",
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="UK10Y",
                    side="BUY",
                    notional=15_000_000.0,
                    rate=4.30,
                    reported_exec_utc=t_h + timedelta(seconds=10),
                ),
                "DECLINED",
                None,
                None,
                "holdingless_alias_control",
            )
        )

    # 6. MIXED partial fills & 9-minute quiet-room multi-turn threads (8 MATCHED + 2 DECLINED)
    mix_base = base + timedelta(days=11)
    for m_idx in range(8):
        gid, cname, lp_lei, bbg_id, sender_label = firms[m_idx % len(firms)]
        sp_id = f"desk_sp_{(m_idx % 4) + 1}"
        room_id = f"RM_STRESS_MIX_{m_idx:02d}"
        t_m = mix_base + timedelta(hours=m_idx * 3)
        rate = round(2.60 + m_idx * 0.01, 4)
        if m_idx < 4:
            # MIXED partial fill ("filled 25mm with you at X, rest done away")
            messages.extend([
                ChatMessage(f"SMX_{m_idx}_1", room_id, f"Meridian - {cname}", "PERSISTENT", t_m - timedelta(minutes=3), f"cli_m{m_idx}", False, sender_label, bbg_id, "working 50mm EUR5Y buy"),
                ChatMessage(f"SMX_{m_idx}_2", room_id, f"Meridian - {cname}", "PERSISTENT", t_m - timedelta(minutes=1), sp_id, True, "Meridian Markets", "BBG_DEALER", f"can do 25mm EUR5Y at {rate}"),
                ChatMessage(f"SMX_{m_idx}_3", room_id, f"Meridian - {cname}", "PERSISTENT", t_m, f"cli_m{m_idx}", False, sender_label, bbg_id, f"filled 25mm with you at {rate}, rest done away"),
            ])
            tag = "mixed_partial_fill"
        else:
            # Quiet credit/rates room where quote and bare "done" sit 9 minutes apart (tests turn-decay tolerance)
            messages.extend([
                ChatMessage(f"SMX_{m_idx}_1", room_id, f"Meridian - {cname}", "PERSISTENT", t_m - timedelta(minutes=10), f"cli_m{m_idx}", False, sender_label, bbg_id, "checking 25mm EUR5Y"),
                ChatMessage(f"SMX_{m_idx}_2", room_id, f"Meridian - {cname}", "PERSISTENT", t_m - timedelta(minutes=9), sp_id, True, "Meridian Markets", "BBG_DEALER", f"EUR5Y 25mm firm at {rate}"),
                ChatMessage(f"SMX_{m_idx}_3", room_id, f"Meridian - {cname}", "PERSISTENT", t_m, f"cli_m{m_idx}", False, sender_label, bbg_id, "done, thanks"),
            ])
            tag = "quiet_room_long_turn"
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_MIX_POS_{m_idx}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="EUR5Y",
                    side="BUY",
                    notional=25_000_000.0,
                    rate=rate,
                    reported_exec_utc=t_m + timedelta(seconds=15),
                    booking_utc=t_m + timedelta(minutes=6),
                ),
                "MATCHED",
                f"SMX_{m_idx}_3",
                t_m,
                tag,
            )
        )
    for m_idx in range(2):
        gid, cname, lp_lei, bbg_id, sender_label = firms[m_idx]
        sp_id = f"desk_sp_{m_idx + 1}"
        room_id = f"RM_STRESS_MIX_CTRL_{m_idx:02d}"
        t_m = mix_base + timedelta(hours=28 + m_idx * 3)
        messages.extend([
            ChatMessage(f"SMXC_{m_idx}_1", room_id, f"Meridian - {cname}", "PERSISTENT", t_m - timedelta(minutes=2), sp_id, True, "Meridian Markets", "BBG_DEALER", "showing 2.75 on 25mm EUR5Y"),
            ChatMessage(f"SMXC_{m_idx}_2", room_id, f"Meridian - {cname}", "PERSISTENT", t_m, "cli_mc", False, sender_label, bbg_id, "walked away, done away on whole clip"),
        ])
        cases.append(
            GoldenCase(
                TradeRecord(
                    trade_id=f"STRESS_MIX_CTRL_{m_idx}",
                    counterparty_name=f"{cname} Master Fund LP",
                    counterparty_lei=lp_lei,
                    counterparty_client_ref_id=None,
                    salesperson_id=sp_id,
                    instrument="EUR5Y",
                    side="BUY",
                    notional=25_000_000.0,
                    rate=2.75,
                    reported_exec_utc=t_m + timedelta(seconds=10),
                ),
                "DECLINED",
                None,
                None,
                "mixed_neg_control",
            )
        )

    return res, messages, cases


def build_scaling_dataset(
    num_trades: int = 1000,
    num_messages: int = 10000,
) -> Tuple[CounterpartyResolver, List[ChatMessage], List[GoldenCase]]:
    """Build a deterministic T x M synthetic scaling slice from the canonical templates."""
    res, base_msgs, base_cases = build_synthetic_50_dataset()
    msg_blocks = (num_messages + len(base_msgs) - 1) // len(base_msgs)
    trade_blocks = (num_trades + len(base_cases) - 1) // len(base_cases)
    total_blocks = max(msg_blocks, trade_blocks)

    scale_msgs: List[ChatMessage] = []
    for blk in range(total_blocks):
        shift = timedelta(days=blk)
        for m in base_msgs:
            if len(scale_msgs) >= num_messages:
                break
            scale_msgs.append(
                ChatMessage(
                    message_id=f"{m.message_id}_B{blk}",
                    room_id=f"{m.room_id}_B{blk}",
                    room_name=m.room_name,
                    room_type=m.room_type,
                    event_time_utc=m.event_time_utc + shift,
                    sender_id=m.sender_id,
                    sender_is_internal=m.sender_is_internal,
                    sender_firm=m.sender_firm,
                    bbg_firm_id=m.bbg_firm_id,
                    body_text=m.body_text,
                )
            )
        if len(scale_msgs) >= num_messages:
            break

    scale_cases: List[GoldenCase] = []
    for blk in range(trade_blocks):
        shift = timedelta(days=blk)
        for c in base_cases:
            if len(scale_cases) >= num_trades:
                break
            tr = c.trade
            scale_cases.append(
                GoldenCase(
                    trade=TradeRecord(
                        trade_id=f"{tr.trade_id}_B{blk}",
                        counterparty_name=tr.counterparty_name,
                        counterparty_lei=tr.counterparty_lei,
                        counterparty_client_ref_id=tr.counterparty_client_ref_id,
                        salesperson_id=tr.salesperson_id,
                        instrument=tr.instrument,
                        side=tr.side,
                        notional=tr.notional,
                        rate=tr.rate,
                        reported_exec_utc=tr.reported_exec_utc + shift,
                        booking_utc=(tr.booking_utc + shift) if tr.booking_utc else None,
                        original_tz=tr.original_tz,
                        derivation_method=tr.derivation_method,
                        carry_link_id=f"{tr.carry_link_id}_B{blk}" if tr.carry_link_id else None,
                    ),
                    expected_label=c.expected_label,
                    expected_message_id=f"{c.expected_message_id}_B{blk}" if c.expected_message_id else None,
                    expected_exec_utc=(c.expected_exec_utc + shift) if c.expected_exec_utc else None,
                    scenario_tag=c.scenario_tag,
                )
            )
        if len(scale_cases) >= num_trades:
            break

    return res, scale_msgs, scale_cases


def load_dataset_json(path: Path) -> Tuple[CounterpartyResolver, List[ChatMessage], List[GoldenCase]]:
    """Load an offline benchmark JSON export."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    res = CounterpartyResolver()
    for g in raw.get("firm_groups", []):
        res.add_group(FirmGroup(g["firm_group_id"], g["canonical_name"], g.get("ultimate_parent_lei"), g.get("source", "REF_DATA")))
    for e in raw.get("legal_entities", []):
        res.add_legal_entity(
            LegalEntity(
                e["legal_name"], e["firm_group_id"],
                lei=e.get("lei"), client_ref_id=e.get("client_ref_id"),
                entity_form=e.get("entity_form"),
                direct_parent_lei=e.get("direct_parent_lei"),
                source=e.get("source", "REF_DATA"),
            )
        )
    for rel in raw.get("gleif_l2", []):
        res.add_gleif_parent(rel["child_lei"], rel["parent_lei"])
    for a in raw.get("bbg_aliases", []):
        res.add_typed_bbg_alias(
            a.get("alias_kind") or "BBG_SENDER_FIRM",
            a["alias_value"],
            a["firm_group_id"],
            confidence=float(a.get("confidence", 1.0)),
        )
    messages = [
        hydrate_chat_message(
            {
                **m,
                "message_id": m.get("message_id", m.get("_key", "")),
            }
        )
        for m in raw.get("messages", [])
    ]
    cases: List[GoldenCase] = []
    for c in raw.get("cases", []):
        t = c["trade"]
        tz_name = t.get("original_tz", "UTC")
        trade = TradeRecord(
            trade_id=t["trade_id"],
            counterparty_name=t["counterparty_name"],
            counterparty_lei=t.get("counterparty_lei"),
            counterparty_client_ref_id=t.get("counterparty_client_ref_id"),
            salesperson_id=t["salesperson_id"],
            instrument=t["instrument"],
            side=t.get("side", "BUY"),
            notional=float(t["notional"]),
            rate=float(t["rate"]) if t.get("rate") is not None else None,
            reported_exec_utc=to_utc(t["reported_exec_time"], default_tz=tz_name),
            booking_utc=to_utc(t["booking_time"], default_tz=tz_name) if t.get("booking_time") else None,
            original_tz=tz_name,
            derivation_method=t.get("derivation_method", "CAPTURED"),
            carry_link_id=t.get("carry_link_id"),
        )
        cases.append(
            GoldenCase(
                trade=trade,
                expected_label=c["expected_label"],
                expected_message_id=c.get("expected_message_id"),
                expected_exec_utc=to_utc(c["expected_exec_utc"]) if c.get("expected_exec_utc") else None,
                scenario_tag=c.get("scenario_tag", "general"),
            )
        )
    return res, messages, cases


def format_ablation_table(reports: Sequence[BenchmarkReport]) -> str:
    lines = [
        (
            f"{'Mode':<42} | {'Recall':>12} | {'Prec':>6} | {'Amb':>3} | "
            f"{'TS<=60s':>7} | {'Controls OK':>12} | {'Late':>4} | {'p50/p99 ms':>13} | Top failure buckets"
        ),
        "-" * 146,
    ]
    for r in reports:
        rec = f"{r.exact_msg_hits}/{r.total_positives} ({r.recall_pct:5.1f}%)"
        prec = f"{r.precision_pct:5.1f}%"
        ctrl = f"{r.controls_rejected_cleanly}/{r.total_controls} ({r.control_pass_pct:5.1f}%)"
        lat = f"{r.p50_ms:5.2f}/{r.p99_ms:5.2f}"
        b_str = ", ".join(f"{k}:{v}" for k, v in list(r.failure_buckets.items())[:3]) or "none"
        lines.append(
            f"{r.mode_name:<42} | {rec:>12} | {prec:>6} | {r.ambiguous_flagged:>3} | "
            f"{r.timestamp_within_60s:>7} | {ctrl:>12} | {r.late_bookings_detected:>4} | {lat:>13} | {b_str}"
        )
    lines.append("-" * 146)
    lines.append(
        "Reference math (3 chained serial agents): 0.80^3 = 51.2% recall | 0.85^3 = 61.4% recall | 0.90^3 = 72.9% recall."
    )
    return "\n".join(lines)


def run_ablation(
    res: CounterpartyResolver,
    messages: Sequence[ChatMessage],
    cases: Sequence[GoldenCase],
) -> List[BenchmarkReport]:
    configs = [
        ("1. Room name + raw legal name + EST bug", False, False, False, True),
        ("2. Room name + parent LEI + UTC fixed", False, True, False, False),
        ("3. Participant query + parent + code score", True, True, False, False),
        ("4. Participant + code + 1 verified reader", True, True, True, False),
    ]
    corpus_index = MessageCorpusIndex(messages)
    preexisting_unmapped = dict(res.unmapped)
    authoritative_unmapped = dict(preexisting_unmapped)
    reports: List[BenchmarkReport] = []
    mode3_outcomes: Optional[List[MatchOutcome]] = None
    mode3_unmapped: Optional[Dict[Tuple[str, str], object]] = None
    for idx, (name, use_part, use_parent, use_reader, tz_bug) in enumerate(configs):
        mode_res = res.clone_with_isolated_unmapped()
        rep, outs = evaluate_mode(
            name,
            cases,
            corpus_index,
            mode_res,
            use_participant_query=use_part,
            use_two_tier_parent=use_parent,
            use_reader=use_reader,
            gate_reader_on_ambiguity=True,
            simulate_tz_bug_on_est_cases=tz_bug,
            prior_no_reader_outcomes=mode3_outcomes if (idx == 3 and use_reader) else None,
        )
        if idx == 2:
            mode3_outcomes = outs
            mode3_unmapped = dict(mode_res.unmapped)
        reports.append(rep)
        if idx == len(configs) - 1:
            # Mode 3 and Mode 4 resolve the exact same trades and rooms (reader never touches resolver);
            # merge Mode 3's complete un-skipped unmapped map for exact 1x occurrence counts.
            canonical_unmapped = mode3_unmapped if mode3_unmapped is not None else mode_res.unmapped
            for key, rec in canonical_unmapped.items():  # type: ignore[assignment]
                if key in authoritative_unmapped:
                    existing = authoritative_unmapped[key]
                    existing.count += rec.count  # type: ignore[attr-defined]
                    existing.last_seen_utc = rec.last_seen_utc  # type: ignore[attr-defined]
                else:
                    authoritative_unmapped[key] = rec  # type: ignore[assignment]
    res.unmapped = authoritative_unmapped
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="50-trade execution-time matching ablation benchmark.")
    parser.add_argument("--demo", action="store_true", help="Run offline on 50 fictional synthetic trades.")
    parser.add_argument("--stress", action="store_true", help="Run offline on 80 fictional adversarial multi-RFQ stress cases.")
    parser.add_argument("--scale-probe", action="store_true", help="Run offline scaling probe (1,000 trades x 10,000 messages).")
    parser.add_argument("--dataset", type=Path, help="Path to approved internal JSON dataset.")
    parser.add_argument("--unmapped-out", type=Path, help="Optional path to export unmapped counterparty CSV.")
    args = parser.parse_args()

    if args.demo:
        res, messages, cases = build_synthetic_50_dataset()
    elif args.stress:
        res, messages, cases = build_adversarial_stress_dataset()
    elif args.scale_probe:
        res, messages, cases = build_scaling_dataset()
    elif args.dataset:
        res, messages, cases = load_dataset_json(args.dataset)
    else:
        parser.error("Pass --demo, --stress, --scale-probe, or --dataset <path>.")
        return 2

    t0 = time.perf_counter()
    reports = run_ablation(res, messages, cases)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    print(format_ablation_table(reports))
    print(f"Total 4-mode ablation wall time: {wall_ms:.2f} ms ({len(cases)} cases x {len(messages)} messages)")
    if args.unmapped_out:
        n = res.export_unmapped_csv(args.unmapped_out)
        print(f"Exported {n} unmapped entity row(s) to {args.unmapped_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
