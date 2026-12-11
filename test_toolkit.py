"""Unit and integration tests for python-toolkit (standard-library unittest)."""

from __future__ import annotations

import contextlib
import csv
import http.server
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from dataclasses import fields as dataclass_fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

from aql_queries import (
    ArangoSchemaConfig,
    ParticipantWindowRequest,
    assert_read_only_aql,
    build_coalesced_window_queries,
    build_header_inspection_query,
    build_participant_window_query,
    build_phase0_diagnostic_bundle,
)
from benchmark_50 import (
    BenchmarkReport,
    GoldenCase,
    build_adversarial_stress_dataset,
    build_scaling_dataset,
    build_synthetic_50_dataset,
    evaluate_mode,
    format_ablation_table,
    load_dataset_json,
    run_ablation,
)
from batch_pipeline import main as batch_cli_main
from entity_resolver import CounterpartyResolver, FirmGroup, LegalEntity
from http_reader import (
    HttpEvidenceReader,
    HttpReaderConfig,
    ReaderTransportError,
    parse_evidence_choice_payload,
)
from participant_matcher import (
    ChatMessage,
    EvidenceChoice,
    MessageCorpusIndex,
    TradeRecord,
    classify_resolution_text,
    deterministic_evidence_reader,
    extract_sizes,
    hydrate_chat_message,
    match_trade,
    match_trades_batch,
    to_utc,
)


class TestEntityResolver(unittest.TestCase):
    def test_two_tier_lp_and_llc_resolve_to_same_parent_without_losing_entity(self) -> None:
        r = CounterpartyResolver()
        root_lei = "549300ALPHA000000001"
        lp_lei = "549300ALPHA000000011"
        llc_lei = "549300ALPHA000000022"
        r.add_group(FirmGroup("GRP_ALPHA", "Alpha", ultimate_parent_lei=root_lei))
        r.add_legal_entity(LegalEntity("Alpha Holdings LLC", "GRP_ALPHA", lei=root_lei, client_ref_id="REF001", entity_form="LLC"))
        r.add_legal_entity(LegalEntity("Alpha Partners LP", "GRP_ALPHA", lei=lp_lei, client_ref_id="REF002", entity_form="LP", direct_parent_lei=root_lei))
        r.add_gleif_parent(llc_lei, root_lei)

        res_lp = r.resolve_trade_counterparty(lei=lp_lei, legal_name="Alpha Partners LP")
        res_llc = r.resolve_trade_counterparty(lei=llc_lei, legal_name="Alpha Cayman LLC")
        self.assertTrue(res_lp.matched and res_llc.matched)
        self.assertEqual(res_lp.firm_group_id, "GRP_ALPHA")
        self.assertEqual(res_llc.firm_group_id, "GRP_ALPHA")
        self.assertEqual(res_lp.method, "EXACT_LEI")
        self.assertEqual(res_lp.legal_entity.client_ref_id, "REF002")  # type: ignore[union-attr]
        self.assertEqual(res_llc.method, "GLEIF_PARENT_LEI")

    def test_unmapped_new_firm_goes_to_exception_queue_csv(self) -> None:
        r = CounterpartyResolver()
        r.add_group(FirmGroup("GRP_BETA", "Beta Capital"))
        miss1 = r.resolve_bbg_firm(sender_firm="Newcomer Macro LP", context="room:R9")
        miss2 = r.resolve_bbg_firm(sender_firm="Newcomer Macro LP", context="room:R10")
        hint_miss = r.resolve_bbg_firm(sender_firm="Beta Offshore LLC", context="room:R11")
        self.assertFalse(miss1.matched or miss2.matched or hint_miss.matched)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "unmapped.csv"
            count = r.export_unmapped_csv(out)
            self.assertEqual(count, 2)
            with out.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["raw_value"], "Newcomer Macro LP")
            self.assertEqual(rows[0]["occurrence_count"], "2")
            self.assertEqual(rows[1]["suggested_group_id_hint"], "GRP_BETA")

    def test_csv_loaders_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "ent.csv").write_text(
                "firm_group_id,canonical_group_name,legal_name,lei,client_ref_id,entity_form,direct_parent_lei\n"
                "GRP_X,Xenon,Xenon Partners LP,549300XENON000000001,REFX1,LP,\n"
            )
            (d / "l2.csv").write_text(
                "child_lei,parent_lei\n"
                "549300XENON000000099,549300XENON000000001\n"
            )
            (d / "bbg.csv").write_text(
                "alias_kind,alias_value,firm_group_id,confidence\n"
                "BBG_FIRM_ID,BBG999,GRP_X,1.0\n"
            )
            r = CounterpartyResolver()
            self.assertEqual(r.load_entities_csv(d / "ent.csv"), 1)
            self.assertEqual(r.load_gleif_l2_csv(d / "l2.csv"), 1)
            self.assertEqual(r.load_bbg_aliases_csv(d / "bbg.csv"), 1)
            self.assertEqual(r.resolve_trade_counterparty(lei="549300XENON000000099").firm_group_id, "GRP_X")
            self.assertEqual(r.resolve_bbg_firm(bbg_firm_id="BBG999").firm_group_id, "GRP_X")

    def test_fl1_holdingless_ultimate_parent_lei_6kind_aliases_and_1x_ablation_unmapped(self) -> None:
        r = CounterpartyResolver()
        root_lei = "549300HOLDLESS000001"
        lp_lei = "549300HOLDLESS000011"
        llc_lei = "549300HOLDLESS000022"
        grandchild_lei = "549300HOLDLESS000033"
        # Register FirmGroup with ultimate_parent_lei but NO Holdings LegalEntity row in by_lei
        r.add_group(FirmGroup("GRP_HL", "Holdless Macro", ultimate_parent_lei=root_lei))
        r.add_legal_entity(
            LegalEntity(
                "Holdless Master LP",
                "GRP_HL",
                lei=lp_lei,
                client_ref_id="REF_HL_LP",
                entity_form="LP",
                direct_parent_lei=root_lei,
            )
        )
        r.add_gleif_parent(llc_lei, root_lei)
        r.add_gleif_parent(grandchild_lei, lp_lei)

        # Preserve LP vs LLC LegalEntity separation while resolving holdingless parents/children
        res_lp = r.resolve_trade_counterparty(lei=lp_lei)
        self.assertTrue(res_lp.matched)
        self.assertEqual(res_lp.method, "EXACT_LEI")
        self.assertEqual(res_lp.legal_entity.entity_form, "LP")  # type: ignore[union-attr]

        res_root = r.resolve_trade_counterparty(lei=root_lei)
        self.assertTrue(res_root.matched)
        self.assertEqual(res_root.firm_group_id, "GRP_HL")
        self.assertIsNone(res_root.legal_entity)
        self.assertEqual(res_root.method, "GLEIF_PARENT_LEI")

        res_llc = r.resolve_trade_counterparty(lei=llc_lei)
        self.assertTrue(res_llc.matched)
        self.assertEqual(res_llc.firm_group_id, "GRP_HL")
        self.assertIsNone(res_llc.legal_entity)
        self.assertEqual(res_llc.method, "GLEIF_PARENT_LEI")

        res_grand = r.resolve_trade_counterparty(lei=grandchild_lei)
        self.assertTrue(res_grand.matched)
        self.assertEqual(res_grand.firm_group_id, "GRP_HL")

        # Ambiguity guard: two groups claiming the same ultimate_parent_lei must never guess silently
        amb_lei = "549300UMBRELLA000099"
        r.add_group(FirmGroup("GRP_U1", "Umbrella One", ultimate_parent_lei=amb_lei))
        r.add_group(FirmGroup("GRP_U2", "Umbrella Two", ultimate_parent_lei=amb_lei))
        amb_res = r.resolve_trade_counterparty(lei=amb_lei)
        self.assertFalse(amb_res.matched)
        self.assertIn("Ambiguous", amb_res.note)

        # 6-kind alias specificity order: ROOM_BILATERAL_OVERRIDE > BBG_FIRM_ID > BBG_USER_UUID > EMAIL_DOMAIN > BBG_SENDER_FIRM > MANUAL_ALIAS
        r.add_group(FirmGroup("GRP_OVR", "Override Group"))
        r.add_group(FirmGroup("GRP_FID", "FirmId Group"))
        r.add_group(FirmGroup("GRP_UID", "Uuid Group"))
        r.add_group(FirmGroup("GRP_DOM", "Domain Group"))
        r.add_group(FirmGroup("GRP_SND", "Sender Group"))
        r.add_group(FirmGroup("GRP_MAN", "Manual Group"))
        r.add_typed_bbg_alias("ROOM_BILATERAL_OVERRIDE", "RM_SPEC_1", "GRP_OVR")
        r.add_typed_bbg_alias("BBG_FIRM_ID", "BBG_SPEC", "GRP_FID")
        r.add_typed_bbg_alias("BBG_USER_UUID", "UUID_SPEC", "GRP_UID")
        r.add_typed_bbg_alias("EMAIL_DOMAIN", "spec.example", "GRP_DOM")
        r.add_typed_bbg_alias("BBG_SENDER_FIRM", "Spec Sender", "GRP_SND")
        r.add_typed_bbg_alias("MANUAL_ALIAS", "Spec Manual", "GRP_MAN")

        self.assertEqual(
            r.resolve_bbg_firm(room_id="RM_SPEC_1", bbg_firm_id="BBG_SPEC", sender_id="UUID_SPEC", sender_firm="u@spec.example").firm_group_id,
            "GRP_OVR",
        )
        self.assertEqual(
            r.resolve_bbg_firm(room_id="RM_OTHER", bbg_firm_id="BBG_SPEC", sender_id="UUID_SPEC", sender_firm="u@spec.example").firm_group_id,
            "GRP_FID",
        )
        self.assertEqual(
            r.resolve_bbg_firm(sender_id="UUID_SPEC", sender_firm="u@spec.example").firm_group_id,
            "GRP_UID",
        )
        self.assertEqual(
            r.resolve_bbg_firm(sender_id="trader@spec.example", sender_firm="Spec Sender").firm_group_id,
            "GRP_DOM",
        )
        self.assertEqual(
            r.resolve_bbg_firm(sender_firm="Spec Sender").firm_group_id,
            "GRP_SND",
        )
        self.assertEqual(
            r.resolve_bbg_firm(sender_firm="Spec Manual").firm_group_id,
            "GRP_MAN",
        )

        # Isolated unmapped capture across 4-mode run_ablation (1x count, zero 3x inflation)
        ab_res = CounterpartyResolver()
        t = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)
        msgs = [ChatMessage("M1", "R1", "Chat", "TRANSIENT", t, "sp1", True, "Meridian", "BBG_DEALER", "hi")]
        unmapped_case = GoldenCase(
            TradeRecord("T_UNM", "Brand New Fund LP", "549300BRANDNEW000001", None, "sp1", "US10Y", "BUY", 10_000_000, 4.25, t),
            "MATCHED",
            "M1",
            t,
            "unmapped_isolation",
        )
        run_ablation(ab_res, msgs, [unmapped_case])
        self.assertEqual(len(ab_res.unmapped), 1)
        only_rec = next(iter(ab_res.unmapped.values()))
        self.assertEqual(only_rec.count, 1)


class TestAqlGuardrails(unittest.TestCase):
    def test_valid_participant_query_is_read_only_and_bounded(self) -> None:
        start = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
        end = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)
        q, binds = build_participant_window_query(
            salesperson_ids=["sp1"],
            external_firm_tokens=["bbg1001", "northbridge"],
            window_start=start,
            window_end=end,
            max_rooms=10,
            max_messages=200,
        )
        assert_read_only_aql(q)
        self.assertIn("LIMIT @max_messages", q)
        self.assertEqual(binds["max_rooms"], 10)
        self.assertEqual(binds["salesperson_ids"], ["sp1"])

    def test_rejects_naive_dt_oversized_window_and_mutations(self) -> None:
        with self.assertRaises(ValueError):
            build_participant_window_query(
                salesperson_ids=["sp1"],
                external_firm_tokens=["bbg1"],
                window_start=datetime(2026, 12, 7, 13, 0),  # naive
                window_end=datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc),
            )
        with self.assertRaises(ValueError):
            build_participant_window_query(
                salesperson_ids=["sp1"],
                external_firm_tokens=["bbg1"],
                window_start=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
                window_end=datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc),  # > 24h
            )
        with self.assertRaises(ValueError):
            assert_read_only_aql("FOR m IN messages REMOVE m IN messages")
        with self.assertRaises(ValueError):
            build_header_inspection_query("messages; DROP")
        with self.assertRaises(ValueError):
            ArangoSchemaConfig(messages_collection="messages FOR x").validate()


class TestParticipantMatcher(unittest.TestCase):
    def test_shorthand_sizes_and_negative_override(self) -> None:
        self.assertIn(50_000_000.0, extract_sizes("done 50 at 4.25"))
        self.assertIn(25_000_000.0, extract_sizes("buying 25mm"))
        self.assertIn(500_000.0, extract_sizes("small ticket 500k"))
        self.assertIn(1_500_000_000.0, extract_sizes("1.5bn clip"))
        self.assertEqual(classify_resolution_text("done away at tighter"), "NEGATIVE")
        self.assertEqual(classify_resolution_text("traded away thanks"), "NEGATIVE")
        self.assertEqual(classify_resolution_text("done 50 at 4.25"), "POSITIVE")
        self.assertEqual(classify_resolution_text("half done with you, rest done away"), "MIXED")

    def test_timezone_est_to_utc_conversion(self) -> None:
        # Dec 7 is EST (UTC-5)
        dt_utc = to_utc("2026-12-07T10:42:00", default_tz="America/New_York")
        self.assertEqual(dt_utc, datetime(2026, 12, 7, 15, 42, 0, tzinfo=timezone.utc))

    def test_rejects_fabricated_llm_quote(self) -> None:
        res = CounterpartyResolver()
        res.add_legal_entity(LegalEntity("Acme LP", "GRP_A", lei="549300ACME0000000001"))
        res.add_bbg_alias("BBG_ACME", "GRP_A", is_firm_id=True)
        t = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)
        msgs = [
            ChatMessage("M1", "R1", "Chat 1", "TRANSIENT", t - timedelta(minutes=1), "sp1", True, "Meridian", "BBG_DEALER", "US10Y 4.25 for 50mm"),
            ChatMessage("M2", "R1", "Chat 1", "TRANSIENT", t, "c1", False, "Acme", "BBG_ACME", "done 50mm at 4.25"),
        ]
        trade = TradeRecord("T1", "Acme LP", "549300ACME0000000001", None, "sp1", "US10Y", "BUY", 50_000_000, 4.25, t + timedelta(seconds=20))

        def hallucinating_reader(_trade, _msgs):
            return EvidenceChoice("FILLED_WITH_US", "M2", "completely invented quote", 0.99)

        out = match_trade(trade, msgs, res, reader=hallucinating_reader)
        self.assertEqual(out.evidence_label, "UNMATCHED")
        self.assertEqual(out.failure_bucket, "MODEL_QUOTE_UNVERIFIED")

    def test_tier_1_id_returns_linked_and_tier_2_never_returns_linked(self) -> None:
        res = CounterpartyResolver()
        res.add_legal_entity(LegalEntity("Acme LP", "GRP_A", lei="549300ACME0000000001"))
        res.add_bbg_alias("BBG_ACME", "GRP_A", is_firm_id=True)
        t = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)
        msgs = [
            ChatMessage("M1", "R1", "Chat 1", "PERSISTENT", t - timedelta(minutes=1), "sp1", True, "Meridian", "BBG_DEALER", "US10Y 4.25"),
            ChatMessage("M2", "R1", "Chat 1", "PERSISTENT", t, "c1", False, "Acme", "BBG_ACME", "done 50mm at 4.25"),
        ]
        t1 = TradeRecord("T1", "Acme LP", "549300ACME0000000001", None, "sp1", "US10Y", "BUY", 50_000_000, 4.25, t, t + timedelta(minutes=20), carry_link_id="M2")
        t2 = TradeRecord("T2", "Acme LP", "549300ACME0000000001", None, "sp1", "US10Y", "BUY", 50_000_000, 4.25, t, t + timedelta(minutes=5))
        o1 = match_trade(t1, msgs, res)
        o2 = match_trade(t2, msgs, res, reader=deterministic_evidence_reader)
        self.assertEqual(o1.evidence_label, "LINKED")
        self.assertTrue(o1.late_flag)
        self.assertEqual(o2.evidence_label, "MATCHED")
        self.assertFalse(o2.late_flag)

    def test_flags_collision_in_multi_rfq_room(self) -> None:
        res = CounterpartyResolver()
        res.add_legal_entity(LegalEntity("Acme LP", "GRP_A", lei="549300ACME0000000001"))
        res.add_bbg_alias("BBG_ACME", "GRP_A", is_firm_id=True)
        t = datetime(2026, 12, 7, 14, 20, tzinfo=timezone.utc)
        msgs = [
            ChatMessage("M1", "R1", "Meridian Acme", "PERSISTENT", t - timedelta(minutes=15), "sp1", True, "Meridian", "BBG_DEALER", "US10Y 4.25"),
            ChatMessage("M2", "R1", "Meridian Acme", "PERSISTENT", t - timedelta(minutes=10), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y at 4.25"),
            ChatMessage("M3", "R1", "Meridian Acme", "PERSISTENT", t - timedelta(minutes=3), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y at 4.25"),
        ]
        trade = TradeRecord("T_COLL", "Acme LP", "549300ACME0000000001", None, "sp1", "US10Y", "BUY", 50_000_000, 4.25, t)
        out = match_trade(trade, msgs, res)
        self.assertEqual(out.evidence_label, "AMBIGUOUS")
        self.assertEqual(out.collision_count, 1)

    def test_synthetic_50_trade_ablation_lifts_recall_dramatically(self) -> None:
        res, msgs, cases = build_synthetic_50_dataset()
        self.assertEqual(len(cases), 50)
        reports = run_ablation(res, msgs, cases)
        baseline, parent_utc, participant, full = reports
        # Raw legal name + room name misses LP/LLC, transient rooms, and EST bugs.
        self.assertLess(baseline.recall_pct, 20.0)
        # Adding parent group + UTC recovers persistent rooms but still misses transient rooms (12 of 40).
        self.assertEqual(parent_utc.exact_msg_hits, 28)
        # Adding participant query recovers all 40 (including transient rooms and block allocations).
        self.assertEqual(participant.exact_msg_hits, 40)
        self.assertEqual(full.exact_msg_hits, 40)
        self.assertEqual(full.controls_rejected_cleanly, 10)
        self.assertEqual(full.false_positives_on_controls, 0)
        self.assertEqual(full.late_bookings_detected, 10)
        # Mode 1 misses all rooms (ROOM_NAME_MISS / TZ bug); UNMATCHED must never inflate clean rejections.
        self.assertEqual(baseline.controls_rejected_cleanly, 0)
        self.assertEqual(baseline.controls_unmatched, 10)


def simulate_aql_participant_query(
    aql: str,
    bind_vars: Dict[str, Any],
    docs: Sequence[Dict[str, Any]],
    schema: ArangoSchemaConfig = ArangoSchemaConfig(),
) -> List[Dict[str, Any]]:
    """Pure-stdlib behavioral simulator of build_participant_window_query over message dicts."""
    assert_read_only_aql(aql)
    start_iso = bind_vars["start_iso"]
    end_iso = bind_vars.get("end_iso_hi", bind_vars.get("end_iso", ""))
    start_epoch_ms = bind_vars.get("start_epoch_ms")
    end_epoch_ms = bind_vars.get("end_epoch_ms")
    sp_ids = set(bind_vars["salesperson_ids"])
    firm_tokens = set(bind_vars["firm_tokens"])
    max_rooms = int(bind_vars["max_rooms"])
    max_messages = int(bind_vars["max_messages"])
    max_rooms_scan = int(bind_vars.get("max_rooms_scan", max_rooms * 4))

    def _in_time_window(doc: Dict[str, Any]) -> bool:
        raw_t = doc.get(schema.msg_time_field)
        if raw_t is None:
            return False
        t_str = str(raw_t)
        if not (start_iso <= t_str <= end_iso):
            return False
        if start_epoch_ms is not None and end_epoch_ms is not None:
            dt_ms = round(to_utc(t_str).timestamp() * 1000)
            return int(start_epoch_ms) <= dt_ms <= int(end_epoch_ms)
        return True

    # Extract projected keys from RETURN { key: m.field, ... }
    ret_match = re.search(r"RETURN\s*\{([^}]+)\}", aql, re.DOTALL)
    projected_map: Dict[str, str] = {}
    if ret_match:
        for line in ret_match.group(1).split(","):
            line = line.strip()
            if ":" in line:
                out_k, expr = line.split(":", 1)
                col = expr.strip().split(".")[-1].strip()
                projected_map[out_k.strip()] = col

    # Pass 1: sp_rooms in encounter order (matching unsorted COLLECT rid LIMIT @max_rooms_scan)
    sp_rooms: List[str] = []
    sp_seen = set()
    for d in docs:
        if _in_time_window(d) and d.get(schema.msg_sender_field) in sp_ids:
            rid = str(d.get(schema.msg_room_field, ""))
            if rid not in sp_seen:
                sp_seen.add(rid)
                sp_rooms.append(rid)
                if "max_rooms_scan" in bind_vars and len(sp_rooms) >= max_rooms_scan:
                    break
    sp_room_set = set(sp_rooms)

    # Pass 2: matched_rooms (honors opt-in normalized fields per predicate)
    matched_rooms: List[str] = []
    matched_seen = set()
    for d in docs:
        rid = str(d.get(schema.msg_room_field, ""))
        if rid in sp_room_set and _in_time_window(d):
            if schema.msg_firm_id_norm_field:
                fid = str(d.get(schema.msg_firm_id_norm_field) or "")
            else:
                fid_raw = d.get(schema.msg_firm_id_field)
                fid = str("" if fid_raw is None else fid_raw).lower()
            if schema.msg_sender_firm_norm_field:
                sf = str(d.get(schema.msg_sender_firm_norm_field) or "")
            else:
                sf_raw = d.get(schema.msg_sender_firm_field)
                sf = str("" if sf_raw is None else sf_raw).lower()
            if fid in firm_tokens or sf in firm_tokens:
                if rid not in matched_seen:
                    matched_seen.add(rid)
                    matched_rooms.append(rid)
                    if len(matched_rooms) >= max_rooms:
                        break
    matched_set = set(matched_rooms)

    # Pass 3: message projection sorted by (room_id ASC, event_time_utc ASC)
    window_docs = [
        d for d in docs
        if str(d.get(schema.msg_room_field, "")) in matched_set
        and _in_time_window(d)
    ]
    window_docs.sort(
        key=lambda d: (str(d.get(schema.msg_room_field, "")), str(d.get(schema.msg_time_field, "")))
    )
    per_room_cap = bind_vars.get("max_messages_per_room")
    if per_room_cap is not None:
        kept: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        for d in window_docs:
            rid = str(d.get(schema.msg_room_field, ""))
            c = counts.get(rid, 0)
            if c < int(per_room_cap):
                counts[rid] = c + 1
                kept.append(d)
        window_docs = kept[:max_messages]
    else:
        window_docs = window_docs[:max_messages]

    return [{out_k: d.get(src_col) for out_k, src_col in projected_map.items()} for d in window_docs]


def inspect_pg17_schema_ddl(sql_path: Path) -> Dict[str, Any]:
    """Static DDL inspector for schema_pg17.sql invariants (zero live PG17 required)."""
    sql = sql_path.read_text(encoding="utf-8")
    tables = set(re.findall(r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z0-9_]+)", sql, re.I))
    Foreach_match = re.search(r"FOREACH\s+tbl\s+IN\s+ARRAY\s+ARRAY\[([^\]]+)\]", sql, re.I | re.DOTALL)
    immutable_tables = set()
    if Foreach_match:
        immutable_tables = set(re.findall(r"'([a-zA-Z0-9_]+)'", Foreach_match.group(1)))
    has_before_truncate = bool(re.search(r"BEFORE\s+TRUNCATE", sql, re.I))
    indexes = re.findall(
        r"CREATE\s+(UNIQUE\s+)?INDEX\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z0-9_]+)\s+ON\s+([a-zA-Z0-9_]+)\s*(?:USING\s+[a-zA-Z0-9_]+\s*)?\(([^)]+)\)",
        sql,
        re.I,
    )
    supersedes_indexed_tables = {
        tbl.lower()
        for _uniq, _idx_name, tbl, cols in indexes
        if "supersedes_" in cols.lower()
    }
    has_legal_hold_detach_fn = bool(
        re.search(r"FUNCTION\s+(?:trade_recon\.)?detach_expired_partition", sql, re.I)
        and re.search(r"FOR\s+UPDATE", sql, re.I)
        and re.search(r"IF\s+v_reg\.legal_hold\s+THEN", sql, re.I)
    )
    has_single_count_partial_unique = bool(
        re.search(
            r"CREATE\s+UNIQUE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+uq_attribution_active_root\s+ON\s+attribution\s*\(\s*trade_id\s*,\s*method_version\s*\)\s*WHERE\s+supersedes_id\s+IS\s+NULL",
            sql,
            re.I | re.DOTALL,
        )
    )
    unique_supersedes_tables = {
        tbl.lower()
        for uniq, _idx_name, tbl, cols in indexes
        if uniq and "supersedes_" in cols.lower()
    }
    has_child_partition_truncate_loop = bool(
        re.search(r"FROM\s+pg_inherits", sql, re.I)
        and re.search(r"BEFORE\s+TRUNCATE\s+ON\s+trade_recon\.%I", sql, re.I)
    )
    has_detach_public_revoke = bool(
        re.search(
            r"REVOKE\s+ALL\s+ON\s+FUNCTION\s+(?:trade_recon\.)?detach_expired_partition\s*\(\s*TEXT\s*,\s*TEXT\s*,\s*TEXT\s*\)\s+FROM\s+PUBLIC",
            sql,
            re.I,
        )
    )
    has_current_exec_event_view = bool(
        re.search(r"CREATE\s+OR\s+REPLACE\s+VIEW\s+v_current_execution_event", sql, re.I)
        and re.search(r"LEFT\s+JOIN\s+v_current_execution_event\s+e", sql, re.I)
    )
    has_unreviewed_promotion_check = "chk_no_unreviewed_promotion" in sql
    partitioned_parents = set(
        re.findall(
            r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z0-9_]+)\s*\([^;]*?\)\s*PARTITION\s+BY\s+RANGE\s*\(\s*event_time\s*\)",
            sql,
            re.I | re.DOTALL,
        )
    )
    parent_with_storage_params = bool(
        re.search(r"PARTITION\s+BY\s+RANGE\s*\([^)]+\)\s*WITH\s*\(", sql, re.I)
    )
    has_generalized_monthly_partition_fn = bool(
        re.search(r"FUNCTION\s+(?:trade_recon\.)?create_monthly_partition\s*\(", sql, re.I)
        and re.search(r"p_parent_table\s+NOT\s+IN\s*\(\s*'message'\s*,\s*'execution_event'\s*\)", sql, re.I)
    )
    has_exec_event_brin = bool(
        re.search(
            r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_exec_event_time_brin\s+ON\s+execution_event\s+USING\s+brin\s*\(\s*event_time\s*\)",
            sql,
            re.I,
        )
    )
    has_covering_exec_trade_idx = bool(
        re.search(
            r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_exec_event_trade\s+ON\s+execution_event\s*\(\s*trade_id\s*,\s*time_kind\s*\)\s*INCLUDE\s*\(\s*event_time\s*,\s*derivation_method\s*,\s*exec_event_id\s*\)",
            sql,
            re.I | re.DOTALL,
        )
    )
    has_covering_link_trade_idx = bool(
        re.search(
            r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_link_trade\s+ON\s+trade_chat_link\s*\(\s*trade_id\s*,\s*recorded_at\s+DESC\s*\)\s*INCLUDE\s*\(\s*link_id\s*,\s*room_id\s*,\s*evidence_label\s*,\s*verification_stage\s*\)",
            sql,
            re.I | re.DOTALL,
        )
    )
    has_leading_exec_supersedes_idx = bool(
        re.search(
            r"CREATE\s+UNIQUE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+uq_exec_event_supersedes\s+ON\s+execution_event\s*\(\s*supersedes_id\s*,\s*event_time\s*\)\s*INCLUDE\s*\(\s*recorded_at\s*\)",
            sql,
            re.I | re.DOTALL,
        )
    )
    return {
        "tables": tables,
        "immutable_tables": immutable_tables,
        "partitioned_parents": {p.lower() for p in partitioned_parents},
        "parent_with_storage_params": parent_with_storage_params,
        "has_generalized_monthly_partition_fn": has_generalized_monthly_partition_fn,
        "has_exec_event_brin": has_exec_event_brin,
        "has_covering_exec_trade_idx": has_covering_exec_trade_idx,
        "has_covering_link_trade_idx": has_covering_link_trade_idx,
        "has_leading_exec_supersedes_idx": has_leading_exec_supersedes_idx,
        "has_before_truncate": has_before_truncate,
        "has_child_partition_truncate_loop": has_child_partition_truncate_loop,
        "has_detach_public_revoke": has_detach_public_revoke,
        "has_current_exec_event_view": has_current_exec_event_view,
        "supersedes_indexed_tables": supersedes_indexed_tables,
        "unique_supersedes_tables": unique_supersedes_tables,
        "has_single_count_partial_unique": has_single_count_partial_unique,
        "has_legal_hold_detach_fn": has_legal_hold_detach_fn,
        "has_unreviewed_promotion_check": has_unreviewed_promotion_check,
        "indexes": indexes,
    }


class TestAdversarialStressAndScorecard(unittest.TestCase):
    def test_fl3_precision_counts_wrong_message_and_decouples_unmatched_controls(self) -> None:
        res = CounterpartyResolver()
        res.add_legal_entity(LegalEntity("Acme LP", "GRP_A", lei="549300ACME0000000001"))
        res.add_bbg_alias("BBG_ACME", "GRP_A", is_firm_id=True)
        t = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)
        # M_WRONG has full explicit attributes; M_EXPECTED is bare 'done' 10m later, causing baseline wrong-message pick
        msgs = [
            ChatMessage("M0", "R1", "Chat 1", "PERSISTENT", t - timedelta(minutes=21), "sp1", True, "Meridian", "BBG_DEALER", "US10Y 50mm 4.25"),
            ChatMessage("M_WRONG", "R1", "Chat 1", "PERSISTENT", t - timedelta(minutes=20), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y at 4.25"),
            ChatMessage("M_EXPECTED", "R1", "Chat 1", "PERSISTENT", t, "c1", False, "Acme", "BBG_ACME", "thanks"),
        ]
        pos_case = GoldenCase(
            TradeRecord("T_POS", "Acme LP", "549300ACME0000000001", None, "sp1", "US10Y", "BUY", 50_000_000, 4.25, t + timedelta(seconds=10)),
            "MATCHED",
            "M_EXPECTED",
            t,
            "wrong_msg_test",
        )
        ctrl_unmatched_case = GoldenCase(
            TradeRecord("T_CTRL_MISS", "Unknown Corp", "549300UNKN0000000099", None, "sp1", "US10Y", "BUY", 10_000_000, 4.25, t + timedelta(seconds=10)),
            "DECLINED",
            None,
            None,
            "unmatched_ctrl_test",
        )
        rep, _ = evaluate_mode(
            "scorecard_check",
            [pos_case, ctrl_unmatched_case],
            msgs,
            res,
            use_participant_query=True,
            use_two_tier_parent=True,
            use_reader=False,
        )
        self.assertEqual(rep.exact_msg_hits, 0)
        self.assertEqual(rep.wrong_message_picks, 1)
        self.assertEqual(rep.precision_pct, 0.0)
        self.assertEqual(rep.f1_pct, 0.0)
        self.assertEqual(rep.controls_rejected_cleanly, 0)
        self.assertEqual(rep.controls_unmatched, 1)
        self.assertGreaterEqual(rep.p99_ms, 0.0)
        table = format_ablation_table([rep])
        self.assertIn("Prec", table)
        self.assertIn("p50/p99 ms", table)

        # Exact unrounded F1 check (guards against cascaded double-rounding drift: 40/70 = 57.1428% -> 57.1%, NOT 57.2%)
        f1_rep = BenchmarkReport(
            mode_name="f1_exact_check",
            total_positives=40,
            exact_msg_hits=20,
            timestamp_within_60s=20,
            ambiguous_flagged=0,
            total_controls=10,
            controls_rejected_cleanly=10,
            false_positives_on_controls=0,
            late_bookings_detected=0,
            failure_buckets={},
            wrong_message_picks=10,
        )
        self.assertEqual(f1_rep.f1_pct, 57.1)
        high_fp_rep = BenchmarkReport(
            mode_name="f1_high_fp",
            total_positives=60,
            exact_msg_hits=1,
            timestamp_within_60s=1,
            ambiguous_flagged=0,
            total_controls=10,
            controls_rejected_cleanly=10,
            false_positives_on_controls=0,
            late_bookings_detected=0,
            failure_buckets={},
            wrong_message_picks=2000,
        )
        self.assertEqual(high_fp_rep.f1_pct, 0.1)

    def test_fl5_adversarial_stress_dataset_runs_under_one_second(self) -> None:
        t0 = time.perf_counter()
        res, msgs, cases = build_adversarial_stress_dataset()
        self.assertEqual(len(cases), 80)
        pos_count = sum(1 for c in cases if c.expected_label == "MATCHED")
        ctrl_count = sum(1 for c in cases if c.expected_label == "DECLINED")
        self.assertEqual(pos_count, 60)
        self.assertEqual(ctrl_count, 20)
        reports = run_ablation(res, msgs, cases)
        elapsed_s = time.perf_counter() - t0
        self.assertLess(elapsed_s, 1.0, f"Adversarial stress suite exceeded 1.0s budget: {elapsed_s:.3f}s")
        self.assertEqual(len(reports), 4)
        # SF2 gated scorecard: Modes 3 and 4 hit 100% recall, 100% precision, and 20/20 controls on 80-case adversarial stress suite
        self.assertEqual(reports[2].exact_msg_hits, 60)
        self.assertEqual(reports[2].precision_pct, 100.0)
        self.assertEqual(reports[2].controls_rejected_cleanly, 20)
        self.assertEqual(reports[3].exact_msg_hits, 60)
        self.assertEqual(reports[3].precision_pct, 100.0)
        self.assertEqual(reports[3].controls_rejected_cleanly, 20)
        self.assertLessEqual(reports[3].reader_rate_pct, 20.0)

    def test_scaling_dataset_builder_shape(self) -> None:
        _res, msgs, cases = build_scaling_dataset(num_trades=120, num_messages=600)
        self.assertEqual(len(cases), 120)
        self.assertEqual(len(msgs), 600)


class TestAqlBehavioralSimulator(unittest.TestCase):
    def test_aql_simulator_verifies_window_and_chatmessage_field_inventory(self) -> None:
        start = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
        end = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)
        q, binds = build_participant_window_query(
            salesperson_ids=["sp1"],
            external_firm_tokens=["bbg1001"],
            window_start=start,
            window_end=end,
            max_rooms=5,
            max_messages=20,
        )
        docs = [
            {
                "_key": "M1",
                "room_id": "R_ALPHA",
                "room_name": "IB Chat Alpha",
                "room_type": "TRANSIENT",
                "event_time_utc": "2026-12-07T13:30:00+00:00",
                "sender_id": "sp1",
                "sender_is_internal": True,
                "sender_firm": "Meridian",
                "bbg_firm_id": "BBG_DEALER",
                "body_text": "showing 4.25",
            },
            {
                "_key": "M2",
                "room_id": "R_ALPHA",
                "room_name": "IB Chat Alpha",
                "room_type": "TRANSIENT",
                "event_time_utc": "2026-12-07T13:31:00+00:00",
                "sender_id": "c1",
                "sender_is_internal": False,
                "sender_firm": "Northbridge",
                "bbg_firm_id": "BBG1001",
                "body_text": "done 50mm at 4.25",
            },
        ]
        rows = simulate_aql_participant_query(q, binds, docs)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["message_id"], "M1")
        required_chat_fields = {f.name for f in dataclass_fields(ChatMessage)}
        # FL4: AQL RETURN must project 100% of ChatMessage fields 1:1
        self.assertEqual(set(rows[0].keys()), required_chat_fields)
        hydrated = hydrate_chat_message(rows[1])
        self.assertEqual(hydrated.message_id, "M2")
        self.assertEqual(hydrated.room_name, "IB Chat Alpha")
        self.assertEqual(hydrated.room_type, "TRANSIENT")
        self.assertFalse(hydrated.sender_is_internal)

        # Opt-in pre-normalized index fields remove LOWER(TO_STRING(...)) while preserving read-only guardrails
        opt_schema = ArangoSchemaConfig(
            msg_firm_id_norm_field="bbg_firm_id_norm",
            msg_sender_firm_norm_field="sender_firm_norm",
        )
        q_opt, binds_opt = build_participant_window_query(
            salesperson_ids=["sp1"],
            external_firm_tokens=["bbg1001"],
            window_start=start,
            window_end=end,
            schema=opt_schema,
        )
        assert_read_only_aql(q_opt)
        self.assertNotIn("LOWER(TO_STRING(", q_opt)
        self.assertIn("m.bbg_firm_id_norm IN @firm_tokens", q_opt)
        docs_with_norm_and_z = [
            {
                **docs[0],
                "event_time_utc": "2026-12-07T13:00:00z",  # lowercase z at exact lower boundary
                "bbg_firm_id_norm": "bbg_dealer",
                "sender_firm_norm": "meridian",
            },
            {
                **docs[1],
                "event_time_utc": "2026-12-07T15:00:00Z",  # uppercase Z at exact upper boundary
                "bbg_firm_id_norm": "bbg1001",
                "sender_firm_norm": "northbridge",
            },
        ]
        rows_opt = simulate_aql_participant_query(q_opt, binds_opt, docs_with_norm_and_z, schema=opt_schema)
        self.assertEqual(len(rows_opt), 2)

        # Sub-second Z vs +00:00 window boundary precision & trailing-newline / whitespace validation
        q_sub, binds_sub = build_participant_window_query(
            salesperson_ids=["sp1"],
            external_firm_tokens=["bbg1001"],
            window_start=datetime(2026, 12, 7, 13, 0, 0, 500000, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 7, 15, 0, 0, 500000, tzinfo=timezone.utc),
        )
        sub_docs = [
            {**docs[0], "_key": "EARLY_DROP", "event_time_utc": "2026-12-07T13:00:00Z"},
            {**docs[0], "_key": "IN_SP", "event_time_utc": "2026-12-07T13:00:00.600Z"},
            {**docs[1], "_key": "AT_END_Z", "event_time_utc": "2026-12-07T15:00:00Z"},
        ]
        rows_sub = simulate_aql_participant_query(q_sub, binds_sub, sub_docs)
        self.assertEqual([r["message_id"] for r in rows_sub], ["IN_SP", "AT_END_Z"])

        with self.assertRaises(ValueError):
            ArangoSchemaConfig(messages_collection="messages\n").validate()
        with self.assertRaises(ValueError):
            build_header_inspection_query("messages\n")
        with self.assertRaises(ValueError):
            build_participant_window_query(
                salesperson_ids=["   "],
                external_firm_tokens=["bbg1001"],
                window_start=start,
                window_end=end,
            )
        with self.assertRaises(ValueError):
            build_participant_window_query(
                salesperson_ids=["sp1"],
                external_firm_tokens=["   "],
                window_start=start,
                window_end=end,
            )

        # JSON dataset loader & PG17 CSV alias_value_raw round-trip with null/int/lowercase-z fields
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "pg_aliases.csv").write_text(
                "alias_kind,alias_value_raw,alias_value_norm,firm_group_id,confidence\n"
                "BBG_FIRM_ID,1001,1001,GRP_J,1.0\n",
                encoding="utf-8",
            )
            r_csv = CounterpartyResolver()
            r_csv.add_group(FirmGroup("GRP_J", "JsonGroup"))
            self.assertEqual(r_csv.load_bbg_aliases_csv(d / "pg_aliases.csv"), 1)

            (d / "ds.json").write_text(
                '{"firm_groups":[{"firm_group_id":"GRP_J","canonical_name":"JsonGroup"}],'
                '"legal_entities":[{"legal_name":"Json LP","firm_group_id":"GRP_J","lei":"549300JSON0000000001"}],'
                '"bbg_aliases":[{"alias_kind":"BBG_FIRM_ID","alias_value":"1001","firm_group_id":"GRP_J"}],'
                '"messages":[{"_key":"M_J1","room_id":"RJ","room_name":null,"room_type":"bilateral",'
                '"event_time_utc":"2026-12-07T14:00:00z","sender_id":"sp1","sender_is_internal":true,'
                '"sender_firm":null,"bbg_firm_id":null,"body_text":"US10Y 4.25"},'
                '{"message_id":"M_J2","room_id":"RJ","room_name":null,"room_type":null,'
                '"event_time_utc":"2026-12-07T14:00:10z","sender_id":999,"sender_is_internal":false,'
                '"sender_firm":null,"bbg_firm_id":1001,"body_text":"done 10mm US10Y at 4.25"}],'
                '"cases":[{"trade":{"trade_id":"TJ1","counterparty_name":"Json LP","counterparty_lei":"549300JSON0000000001",'
                '"salesperson_id":"sp1","instrument":"US10Y","side":"BUY","notional":10000000,"rate":4.25,'
                '"reported_exec_time":"2026-12-07T14:00:30z"},"expected_label":"MATCHED","expected_message_id":"M_J2"}]}',
                encoding="utf-8",
            )
            res_j, msgs_j, cases_j = load_dataset_json(d / "ds.json")
            reps_j = run_ablation(res_j, msgs_j, cases_j)
            self.assertEqual(reps_j[-1].exact_msg_hits, 1)

        # Phase 0 diagnostic bundle must pass read-only guardrails on all queries
        diag = build_phase0_diagnostic_bundle()
        for entry in diag["header_inspections"].values():
            assert_read_only_aql(entry["query"])
        assert_read_only_aql(diag["explain_fallback_cast_plan"]["payload"]["query"])
        assert_read_only_aql(diag["explain_optin_indexed_norm_plan"]["payload"]["query"])
        assert_read_only_aql(diag["explain_coalesced_fused_plan"]["payload"]["query"])

    def test_fl4_derived_from_update_adaptive_lookback_recovers_lagged_trade(self) -> None:
        res = CounterpartyResolver()
        res.add_legal_entity(LegalEntity("Acme LP", "GRP_A", lei="549300ACME0000000001"))
        res.add_bbg_alias("BBG_ACME", "GRP_A", is_firm_id=True)
        t_chat = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
        msgs = [
            ChatMessage("M1", "R1", "IB Swaps", "TRANSIENT", t_chat - timedelta(minutes=1), "sp1", True, "Meridian", "BBG_DEALER", "USD5YIRS 30mm at 3.91"),
            ChatMessage("M2", "R1", "IB Swaps", "TRANSIENT", t_chat, "c1", False, "Acme", "BBG_ACME", "done 30mm USD5YIRS at 3.91"),
        ]
        # 140m lag (> 90m default lookback, <= 240m DERIVED_FROM_UPDATE adaptive lookback)
        lagged_derived = TradeRecord(
            "T_LAG",
            "Acme LP",
            "549300ACME0000000001",
            None,
            "sp1",
            "USD5YIRS",
            "BUY",
            30_000_000,
            3.91,
            t_chat + timedelta(minutes=140),
            derivation_method="DERIVED_FROM_UPDATE",
        )
        out = match_trade(lagged_derived, msgs, res)
        self.assertEqual(out.evidence_label, "MATCHED")
        self.assertEqual(out.message_id, "M2")


class TestPg17SchemaAndBitemporalSqlite(unittest.TestCase):
    def test_pg17_schema_core_tables_and_bitemporal_sqlite_oracle(self) -> None:
        schema_path = Path(__file__).resolve().parent / "schema_pg17.sql"
        info = inspect_pg17_schema_ddl(schema_path)
        expected_class_a = {
            "message",
            "inquiry",
            "quote_event",
            "execution_event",
            "trade_chat_link",
            "hop_event",
            "attribution",
        }
        self.assertTrue(expected_class_a.issubset(info["tables"]))
        self.assertTrue(info["has_unreviewed_promotion_check"])
        # FL2 invariants: all 7 Class A tables (including partitioned 'message') block UPDATE/DELETE/TRUNCATE
        self.assertEqual(info["immutable_tables"], expected_class_a)
        self.assertTrue(info["has_before_truncate"])
        self.assertTrue(info["has_child_partition_truncate_loop"])
        self.assertTrue(info["has_detach_public_revoke"])
        self.assertTrue(info["has_current_exec_event_view"])
        # All 4 supersession tables have partial unique supersedes_* indexes, single-count active root, and legal_hold detach guard
        self.assertEqual(
            info["unique_supersedes_tables"],
            {"inquiry", "execution_event", "trade_chat_link", "attribution"},
        )
        self.assertTrue(info["has_single_count_partial_unique"])
        self.assertTrue(info["has_legal_hold_detach_fn"])
        # SF4 pure Class A partitioning & covering index invariants (zero mutable Class B rollup tables)
        self.assertEqual(info["partitioned_parents"], {"message", "execution_event"})
        self.assertFalse(info["parent_with_storage_params"])
        self.assertTrue(info["has_generalized_monthly_partition_fn"])
        self.assertTrue(info["has_exec_event_brin"])
        self.assertTrue(info["has_covering_exec_trade_idx"])
        self.assertTrue(info["has_covering_link_trade_idx"])
        self.assertTrue(info["has_leading_exec_supersedes_idx"])
        self.assertFalse({"trade_chat_link_head", "trade_exec_delay_rollup"} & info["tables"])

        # Portable sqlite3 verification of bitemporal supersession anti-joins & supervision delay math
        con = sqlite3.connect(":memory:")
        con.executescript(
            """
            CREATE TABLE trade_chat_link (
                link_id INTEGER PRIMARY KEY,
                trade_id TEXT NOT NULL,
                room_id TEXT NOT NULL,
                tier TEXT NOT NULL,
                evidence_label TEXT NOT NULL,
                verification_stage TEXT NOT NULL,
                reviewer_id TEXT,
                decided_at TEXT,
                supersedes_link_id INTEGER REFERENCES trade_chat_link(link_id),
                recorded_at TEXT NOT NULL,
                CHECK (
                    evidence_label <> 'LINKED'
                    OR tier = 'TIER_1_ID'
                    OR (verification_stage = 'ACCEPTED' AND reviewer_id IS NOT NULL AND decided_at IS NOT NULL)
                )
            );
            CREATE TABLE execution_event (
                exec_event_id INTEGER PRIMARY KEY,
                trade_id TEXT,
                time_kind TEXT NOT NULL,
                derivation_method TEXT NOT NULL,
                event_time INTEGER NOT NULL,
                supersedes_id INTEGER REFERENCES execution_event(exec_event_id)
            );
            CREATE VIEW v_current_trade_chat_link AS
            SELECT l.*
            FROM trade_chat_link l
            WHERE NOT EXISTS (
                SELECT 1 FROM trade_chat_link newer WHERE newer.supersedes_link_id = l.link_id
            );
            CREATE VIEW v_current_execution_event AS
            SELECT e.*
            FROM execution_event e
            WHERE NOT EXISTS (
                SELECT 1 FROM execution_event newer WHERE newer.supersedes_id = e.exec_event_id
            );
            """
        )
        # Tier 2 cannot insert LINKED without reviewer approval
        with self.assertRaises(sqlite3.IntegrityError):
            con.execute(
                "INSERT INTO trade_chat_link VALUES (1,'T1','R1','TIER_2_SCORED','LINKED','OBSERVED',NULL,NULL,NULL,'2026-12-07T14:00:00Z')"
            )
        # Valid revision chain: OBSERVED MATCHED -> ACCEPTED LINKED
        con.execute(
            "INSERT INTO trade_chat_link VALUES (1,'T1','R1','TIER_2_SCORED','MATCHED','OBSERVED',NULL,NULL,NULL,'2026-12-07T14:00:00Z')"
        )
        con.execute(
            "INSERT INTO trade_chat_link VALUES (2,'T1','R1','TIER_2_SCORED','LINKED','ACCEPTED','sup_1','2026-12-07T14:10:00Z',1,'2026-12-07T14:10:00Z')"
        )
        # Insert superseded execution_event id=1 (1000) replaced by id=4 (1050, supersedes_id=1)
        con.executemany(
            "INSERT INTO execution_event VALUES (?,?,?,?,?,?)",
            [
                (1, "T1", "CHAT_MESSAGE_TS", "CAPTURED", 1000, None),
                (2, "T1", "TRADE_EXECUTION", "DERIVED_FROM_UPDATE", 1900, None),
                (3, "T1", "BOOKING_ENTRY", "CAPTURED", 2200, None),
                (4, "T1", "CHAT_MESSAGE_TS", "CAPTURED", 1050, 1),
            ],
        )
        cur_rows = con.execute("SELECT link_id, evidence_label FROM v_current_trade_chat_link").fetchall()
        self.assertEqual(cur_rows, [(2, "LINKED")])
        delay = con.execute(
            """
            SELECT
                MIN(CASE WHEN e.time_kind='BOOKING_ENTRY' THEN e.event_time END)
                - MIN(CASE WHEN e.time_kind='CHAT_MESSAGE_TS' THEN e.event_time END)
            FROM v_current_trade_chat_link l
            LEFT JOIN v_current_execution_event e ON e.trade_id = l.trade_id
            GROUP BY l.trade_id
            """
        ).fetchone()[0]
        self.assertEqual(delay, 1150)
        con.close()


def simulate_coalesced_aql_query(
    aql: str,
    binds: Dict[str, Any],
    docs: Sequence[Dict[str, Any]],
    schema: ArangoSchemaConfig = ArangoSchemaConfig(),
) -> List[Dict[str, Any]]:
    """Pure-stdlib simulator for build_coalesced_window_queries single-pass fused AQL."""
    assert_read_only_aql(aql)
    start_iso = binds["start_iso"]
    end_iso = binds["end_iso_hi"]
    start_ms = int(binds["start_epoch_ms"])
    end_ms = int(binds["end_epoch_ms"])
    sp_ids = set(binds["salesperson_ids"])
    firm_tokens = set(binds["firm_tokens"])
    max_rooms = int(binds["max_rooms"])
    per_room = int(binds["max_messages_per_room"])
    max_msgs = int(binds["max_messages"])

    by_room: Dict[str, List[Dict[str, Any]]] = {}
    sp_latest: Dict[str, str] = {}
    for d in docs:
        t_s = str(d.get(schema.msg_time_field, ""))
        if not (start_iso <= t_s <= end_iso):
            continue
        ts_ms = round(to_utc(t_s).timestamp() * 1000)
        if not (start_ms <= ts_ms <= end_ms):
            continue
        rid = str(d[schema.msg_room_field])
        by_room.setdefault(rid, []).append(d)
        if d.get(schema.msg_sender_field) in sp_ids:
            if rid not in sp_latest or t_s > sp_latest[rid]:
                sp_latest[rid] = t_s

    ordered_rooms = [r for r, _ in sorted(sp_latest.items(), key=lambda kv: kv[1], reverse=True)]
    rows: List[Dict[str, Any]] = []
    matched_rooms = 0
    for rid in ordered_rooms:
        rmsgs = by_room.get(rid, [])
        ext_hit = False
        for m in rmsgs:
            fid = (
                str(m.get(schema.msg_firm_id_norm_field) or "")
                if schema.msg_firm_id_norm_field
                else str(m.get(schema.msg_firm_id_field) or "").lower()
            )
            sf = (
                str(m.get(schema.msg_sender_firm_norm_field) or "")
                if schema.msg_sender_firm_norm_field
                else str(m.get(schema.msg_sender_firm_field) or "").lower()
            )
            if fid in firm_tokens or sf in firm_tokens:
                ext_hit = True
                break
        if not ext_hit:
            continue
        matched_rooms += 1
        for m in sorted(rmsgs, key=lambda x: str(x[schema.msg_time_field]))[:per_room]:
            rows.append(
                {
                    "message_id": m[schema.msg_id_field],
                    "room_id": m[schema.msg_room_field],
                    "room_name": m.get(schema.msg_room_name_field),
                    "room_type": m.get(schema.msg_room_type_field),
                    "event_time_utc": m[schema.msg_time_field],
                    "sender_id": m[schema.msg_sender_field],
                    "sender_is_internal": m.get(schema.msg_sender_internal_field),
                    "sender_firm": m.get(schema.msg_sender_firm_field),
                    "bbg_firm_id": m.get(schema.msg_firm_id_field),
                    "body_text": m.get(schema.msg_text_field),
                }
            )
            if len(rows) >= max_msgs:
                break
        if matched_rooms >= max_rooms or len(rows) >= max_msgs:
            break
    return rows[:max_msgs]


class TestWave5OptimizationsAndInvariants(unittest.TestCase):
    def test_sf1_corpus_index_parity_mutation_isolation_and_resolver_lineage(self) -> None:
        res, msgs, cases = build_adversarial_stress_dataset()
        mutable_input = list(msgs)
        idx = MessageCorpusIndex(mutable_input)
        # Mutating caller's list after index construction must never corrupt MessageCorpusIndex
        mutable_input.clear()
        self.assertEqual(len(idx), len(msgs))

        r_raw = res.clone_with_isolated_unmapped()
        r_idx = res.clone_with_isolated_unmapped()
        for c in cases:
            o_raw = match_trade(c.trade, msgs, r_raw, reader=deterministic_evidence_reader)
            o_idx = match_trade(c.trade, idx, r_idx, reader=deterministic_evidence_reader)
            self.assertEqual(o_raw, o_idx)
        self.assertEqual(r_raw.unmapped, r_idx.unmapped)

        # Cross-resolver cache isolation even when two distinct CounterpartyResolver instances have equal epoch
        t = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
        shared_msgs = [
            ChatMessage("MX1", "RX", "Chat", "TRANSIENT", t - timedelta(minutes=1), "sp1", True, "Meridian", "BBG_DEALER", "offering 10mm US10Y at 4.20"),
            ChatMessage("MX2", "RX", "Chat", "TRANSIENT", t, "c1", False, "Ext", "BBG_SHARED", "done 10mm US10Y at 4.20"),
        ]
        shared_idx = MessageCorpusIndex(shared_msgs)
        res_a = CounterpartyResolver()
        res_a.add_legal_entity(LegalEntity("Alpha LP", "GRP_ALPHA", lei="549300ALPHA000000001"))
        res_a.add_bbg_alias("BBG_SHARED", "GRP_ALPHA", is_firm_id=True)

        res_b = CounterpartyResolver()
        res_b.add_legal_entity(LegalEntity("Beta LP", "GRP_BETA", lei="549300BETA0000000002"))
        res_b.add_bbg_alias("BBG_OTHER", "GRP_BETA", is_firm_id=True)
        self.assertEqual(res_a.epoch, res_b.epoch)
        self.assertNotEqual(res_a.lineage_id, res_b.lineage_id)

        tr_a = TradeRecord("TA", "Alpha LP", "549300ALPHA000000001", None, "sp1", "US10Y", "BUY", 10_000_000, 4.20, t + timedelta(seconds=10))
        tr_b = TradeRecord("TB", "Beta LP", "549300BETA0000000002", None, "sp1", "US10Y", "BUY", 10_000_000, 4.20, t + timedelta(seconds=10))
        self.assertEqual(match_trade(tr_a, shared_idx, res_a).evidence_label, "MATCHED")
        self.assertEqual(match_trade(tr_b, shared_idx, res_b).failure_bucket, "NO_PARTICIPANT_OVERLAP")

    def test_sf2_bare_int_scrubbing_crossover_turns_and_reader_gating(self) -> None:
        # Clock times ('10:43') and credit series numbers ('CDX IG 43', 'ITRAXX MAIN 42') never leak bare-int millions
        self.assertEqual(extract_sizes("at 10:43 offering 52.25 for 25mm CDX IG 43"), [25_000_000.0])
        self.assertEqual(extract_sizes("at 10:43 offering 52.25 for 43mm CDX IG 43"), [43_000_000.0])
        self.assertEqual(extract_sizes("level on ITRAXX MAIN 42 at 09:15 utc"), [])
        self.assertEqual(extract_sizes("done 50 at 4.25"), [50_000_000.0])

        res = CounterpartyResolver()
        res.add_legal_entity(LegalEntity("Acme LP", "GRP_A", lei="549300ACME0000000001"))
        res.add_bbg_alias("BBG_ACME", "GRP_A", is_firm_id=True)
        t0 = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)

        # (1) Lagged BUY/SELL inversion: reported_exec_utc is 20s from SELL fill vs 200s from BUY fill
        t_buy = t0
        t_sell = t0 + timedelta(minutes=3)
        dir_msgs = [
            ChatMessage("D0", "R_DIR", "Meridian Acme", "PERSISTENT", t_buy - timedelta(seconds=45), "sp1", True, "Meridian", "BBG_DEALER", "two-way 4.245 / 4.25 on 50mm US10Y"),
            ChatMessage("DB1", "R_DIR", "Meridian Acme", "PERSISTENT", t_buy - timedelta(seconds=30), "c1", False, "Acme", "BBG_ACME", "looking to buy 50mm US10Y"),
            ChatMessage("DB2", "R_DIR", "Meridian Acme", "PERSISTENT", t_buy, "c1", False, "Acme", "BBG_ACME", "mine, lifting 50mm US10Y at 4.25"),
            ChatMessage("DS1", "R_DIR", "Meridian Acme", "PERSISTENT", t_sell - timedelta(seconds=30), "c1", False, "Acme", "BBG_ACME", "now selling 50mm US10Y"),
            ChatMessage("DS2", "R_DIR", "Meridian Acme", "PERSISTENT", t_sell, "c1", False, "Acme", "BBG_ACME", "yours, hitting 50mm US10Y at 4.245"),
        ]
        lagged_buy = TradeRecord("T_LBUY", "Acme LP", "549300ACME0000000001", None, "sp1", "US10Y", "BUY", 50_000_000, 4.25, t_sell + timedelta(seconds=20))
        out_lb = match_trade(lagged_buy, dir_msgs, res)
        self.assertEqual(out_lb.evidence_label, "MATCHED")
        self.assertEqual(out_lb.message_id, "DB2")

        # (2) Persistent room: t=0 'done away' followed at t=+20m by quote + t=+29m bare 'done, thanks'
        decl_bare_msgs = [
            ChatMessage("P1", "R_DB", "Meridian Acme", "PERSISTENT", t0 - timedelta(minutes=1), "sp1", True, "Meridian", "BBG_DEALER", "offering 25mm EUR5Y at 2.95"),
            ChatMessage("P2", "R_DB", "Meridian Acme", "PERSISTENT", t0, "c1", False, "Acme", "BBG_ACME", "done away on 25mm EUR5Y, sorry"),
            ChatMessage("P3", "R_DB", "Meridian Acme", "PERSISTENT", t0 + timedelta(minutes=20), "sp1", True, "Meridian", "BBG_DEALER", "EUR5Y 25mm firm at 2.63"),
            ChatMessage("P4", "R_DB", "Meridian Acme", "PERSISTENT", t0 + timedelta(minutes=29), "c1", False, "Acme", "BBG_ACME", "done, thanks"),
        ]
        tr_db = TradeRecord("T_DB", "Acme LP", "549300ACME0000000001", None, "sp1", "EUR5Y", "BUY", 25_000_000, 2.63, t0 + timedelta(minutes=29, seconds=15))
        out_db = match_trade(tr_db, decl_bare_msgs, res, reader=deterministic_evidence_reader, gate_reader_on_ambiguity=True)
        self.assertEqual(out_db.evidence_label, "MATCHED")
        self.assertEqual(out_db.message_id, "P4")

        # (3) Unverified DECLINED_AWAY quote must fail closed to MODEL_QUOTE_UNVERIFIED
        def fake_decline_reader(_tr, _ms):
            return EvidenceChoice("DECLINED_AWAY", "P4", "invented done away text", 0.95)

        out_fake_decl = match_trade(tr_db, decl_bare_msgs, res, reader=fake_decline_reader, gate_reader_on_ambiguity=False)
        self.assertEqual(out_fake_decl.evidence_label, "UNMATCHED")
        self.assertEqual(out_fake_decl.failure_bucket, "MODEL_QUOTE_UNVERIFIED")

        # (4) Reader gating skips confident (>=0.85) unambiguous fill when gate_reader_on_ambiguity=True
        stats_gated: Dict[str, int] = {}
        out_gated = match_trade(lagged_buy, dir_msgs, res, reader=fake_decline_reader, gate_reader_on_ambiguity=True, reader_stats=stats_gated)
        self.assertEqual(out_gated.evidence_label, "MATCHED")
        self.assertEqual(stats_gated.get("reader_invoked", 0), 0)

        # (5) BELOW_SCORE_THRESHOLD clamps MatchOutcome.confidence <= 1.0 even when min_accept_score > 1.0
        out_high_thr = match_trade(lagged_buy, dir_msgs, res, min_accept_score=1.50)
        self.assertEqual(out_high_thr.failure_bucket, "BELOW_SCORE_THRESHOLD")
        self.assertLessEqual(out_high_thr.confidence, 1.0)
        self.assertGreaterEqual(out_high_thr.confidence, 0.0)

        # (6) 6-candidate top5-truncation parity in evaluate_mode(..., prior_no_reader_outcomes=...)
        six_cand_msgs = [
            ChatMessage("SC0", "R_6C", "Meridian Acme", "PERSISTENT", t0 - timedelta(minutes=80), "sp1", True, "Meridian", "BBG_DEALER", "offering 50mm US10Y at 4.25"),
            ChatMessage("SC_NEG6", "R_6C", "Meridian Acme", "PERSISTENT", t0 - timedelta(minutes=75), "c1", False, "Acme", "BBG_ACME", "done away on 50mm US10Y at 4.25"),
            ChatMessage("SC_P5", "R_6C", "Meridian Acme", "PERSISTENT", t0 - timedelta(minutes=60), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y"),
            ChatMessage("SC_P4", "R_6C", "Meridian Acme", "PERSISTENT", t0 - timedelta(minutes=48), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y"),
            ChatMessage("SC_P3", "R_6C", "Meridian Acme", "PERSISTENT", t0 - timedelta(minutes=36), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y"),
            ChatMessage("SC_P2", "R_6C", "Meridian Acme", "PERSISTENT", t0 - timedelta(minutes=24), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y"),
            ChatMessage("SC_BEST", "R_6C", "Meridian Acme", "PERSISTENT", t0 - timedelta(seconds=10), "c1", False, "Acme", "BBG_ACME", "done 50mm US10Y"),
        ]
        six_case = [
            GoldenCase(
                TradeRecord("T_6C", "Acme LP", "549300ACME0000000001", None, "sp1", "US10Y", "BUY", 50_000_000, 4.25, t0),
                "MATCHED",
                "SC_BEST",
                t0 - timedelta(seconds=10),
                "top5_truncation_guard",
            )
        ]
        _, m3_outs = evaluate_mode(
            "m3", six_case, six_cand_msgs, res.clone_with_isolated_unmapped(),
            use_participant_query=True, use_two_tier_parent=True, use_reader=False,
        )
        rep_reused, outs_reused = evaluate_mode(
            "m4_reused", six_case, six_cand_msgs, res.clone_with_isolated_unmapped(),
            use_participant_query=True, use_two_tier_parent=True, use_reader=True,
            prior_no_reader_outcomes=m3_outs,
        )
        rep_fresh, outs_fresh = evaluate_mode(
            "m4_fresh", six_case, six_cand_msgs, res.clone_with_isolated_unmapped(),
            use_participant_query=True, use_two_tier_parent=True, use_reader=True,
            prior_no_reader_outcomes=None,
        )
        self.assertEqual(outs_reused, outs_fresh)
        self.assertEqual(rep_reused.reader_calls, rep_fresh.reader_calls)

    def test_sf3_coalesced_aql_transient_survival_and_batch_threadpool_parity(self) -> None:
        base = datetime(2026, 12, 11, 8, 0, tzinfo=timezone.utc)
        # 30-hour span for sp_1 splits automatically into <= 24h sub-buckets
        reqs = [
            ParticipantWindowRequest("sp_1", ("bbg_f1",), base, base + timedelta(hours=2)),
            ParticipantWindowRequest("sp_1", ("bbg_f2",), base + timedelta(hours=5), base + timedelta(hours=7)),
            ParticipantWindowRequest("sp_1", ("bbg_f3",), base + timedelta(hours=26), base + timedelta(hours=28)),
        ]
        queries = build_coalesced_window_queries(reqs, max_bucket_hours=12.0)
        self.assertEqual(len(queries), 2)
        for q, b in queries:
            assert_read_only_aql(q)
            span_ms = int(b["end_epoch_ms"]) - int(b["start_epoch_ms"])
            self.assertLessEqual(span_ms, 24 * 3600 * 1000)

        with self.assertRaises(ValueError):
            build_coalesced_window_queries([("sp_1", ["bbg_f1"], base, base + timedelta(hours=25))])
        with self.assertRaises(ValueError):
            build_coalesced_window_queries(reqs, max_bucket_hours=float("nan"))

        # Busy RM_AAA_BUSY (160 msgs) + 210 RM_AAA_NOISE rooms must NOT starve RM_ZZZ_TR_001 transient fill
        docs: List[Dict[str, Any]] = []
        for n in range(210):
            tn = (base + timedelta(minutes=n % 90)).strftime("%Y-%m-%dT%H:%M:%SZ")
            docs.append({
                "_key": f"N_{n}", "room_id": f"RM_AAA_NOISE_{n:03d}", "room_name": "Noise",
                "room_type": "PERSISTENT", "event_time_utc": tn, "sender_id": "sp_1",
                "sender_is_internal": True, "sender_firm": "Meridian", "bbg_firm_id": "BBG_DEALER",
                "body_text": "axe",
            })
        for k in range(160):
            tb = (base + timedelta(minutes=k % 90, seconds=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
            is_int = (k % 2 == 0)
            docs.append({
                "_key": f"B_{k}", "room_id": "RM_AAA_BUSY_00", "room_name": "Busy",
                "room_type": "PERSISTENT", "event_time_utc": tb,
                "sender_id": "sp_1" if is_int else "c_f1", "sender_is_internal": is_int,
                "sender_firm": "Meridian" if is_int else "Firm1", "bbg_firm_id": "BBG_DEALER" if is_int else "BBG_F1",
                "body_text": "chatter",
            })
        t_tr = base + timedelta(minutes=50)
        docs.extend([
            {
                "_key": "ZZZ_1", "room_id": "RM_ZZZ_TR_001", "room_name": "IB Chat",
                "room_type": "TRANSIENT", "event_time_utc": (t_tr - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "sender_id": "sp_1", "sender_is_internal": True, "sender_firm": "Meridian",
                "bbg_firm_id": "BBG_DEALER", "body_text": "offering 25mm US10Y at 4.25",
            },
            {
                "_key": "ZZZ_2", "room_id": "RM_ZZZ_TR_001", "room_name": "IB Chat",
                "room_type": "TRANSIENT", "event_time_utc": t_tr.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "sender_id": "c_f1", "sender_is_internal": False, "sender_firm": "Firm1",
                "bbg_firm_id": "BBG_F1", "body_text": "done 25mm US10Y at 4.25",
            },
        ])
        cq, cb = build_coalesced_window_queries(
            [("sp_1", ["bbg_f1"], base, base + timedelta(hours=2))],
            max_rooms_per_query=10,
            max_messages_per_room=25,
            max_messages_total=200,
        )[0]
        c_rows = simulate_coalesced_aql_query(cq, cb, docs)
        retrieved_ids = {r["message_id"] for r in c_rows}
        self.assertIn("ZZZ_2", retrieved_ids)

        # match_trades_batch 8-worker ThreadPoolExecutor deterministic parity (outcomes + unmapped)
        res_s, msgs_s, cases_s = build_adversarial_stress_dataset()
        unmapped_extra = TradeRecord(
            "T_BATCH_UNM", "Unseen Counterparty LP", "549300UNSEEN00000099", None,
            "desk_sp_1", "US10Y", "BUY", 10_000_000, 4.25,
            cases_s[0].trade.reported_exec_utc,
        )
        batch_trades = [c.trade for c in cases_s] + [unmapped_extra]

        def delayed_reader(tr: TradeRecord, cands: Sequence[ChatMessage]) -> EvidenceChoice:
            time.sleep(0.002)
            return deterministic_evidence_reader(tr, cands)

        res_seq = res_s.clone_with_isolated_unmapped()
        stats_seq: Dict[str, int] = {}
        seq_outs = [
            match_trade(
                tr, msgs_s, res_seq, reader=delayed_reader,
                gate_reader_on_ambiguity=True, reader_stats=stats_seq,
            )
            for tr in batch_trades
        ]

        res_par = res_s.clone_with_isolated_unmapped()
        stats_par: Dict[str, int] = {}
        par_outs = match_trades_batch(
            batch_trades, msgs_s, res_par, reader=delayed_reader,
            gate_reader_on_ambiguity=True, max_reader_workers=8, reader_stats=stats_par,
        )
        self.assertEqual(seq_outs, par_outs)
        self.assertEqual(res_seq.unmapped.keys(), res_par.unmapped.keys())
        for k in res_seq.unmapped:
            self.assertEqual(res_seq.unmapped[k].count, res_par.unmapped[k].count)
        self.assertEqual(stats_seq, stats_par)
        self.assertGreater(stats_par.get("reader_invoked", 0), 0)


class TestHttpEvidenceReaderAndBatchPipeline(unittest.TestCase):
    def test_http_reader_guardrails_retry_redirect_block_and_verbatim_verification(self) -> None:
        # Security & config validation guardrails
        with self.assertRaises(ValueError):
            HttpReaderConfig(endpoint_url="http://remote.example.com/v1/chat/completions").validate()
        with self.assertRaises(ValueError):
            HttpReaderConfig(endpoint_url="file:///etc/passwd").validate()
        with self.assertRaises(ValueError):
            HttpReaderConfig(
                endpoint_url="https://gateway.example.com/v1/chat/completions",
                extra_headers=(("X-Bad\r\nInjected", "1"),),
            ).validate()
        with self.assertRaises(ValueError):
            parse_evidence_choice_payload({"verdict": "INVENTED_VERDICT", "confidence": 0.5})
        with self.assertRaises(ValueError):
            parse_evidence_choice_payload({"verdict": "NO_MATCH", "confidence": True})

        call_counts: Dict[str, int] = {"retry_ok": 0}

        class _TestGatewayHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/retry_ok":
                    call_counts["retry_ok"] += 1
                    if call_counts["retry_ok"] == 1:
                        self.send_response(429)
                        self.end_headers()
                        self.wfile.write(b'{"error":"rate_limited"}')
                        return
                    payload = {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "```json\n"
                                        '{"verdict":"FILLED_WITH_US","message_id":"HM2",'
                                        '"verbatim_quote":"done, thanks","confidence":0.94,'
                                        '"reason":"confirmed after 9m firm quote"}\n'
                                        "```"
                                    )
                                }
                            }
                        ]
                    }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path == "/hallucinate":
                    payload = {
                        "verdict": "FILLED_WITH_US",
                        "message_id": "HM2",
                        "verbatim_quote": "fabricated non-existent quote",
                        "confidence": 0.99,
                    }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:9/leak")
                    self.end_headers()
                elif self.path == "/oversized":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b"{" + b" " * 2048 + b"}")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TestGatewayHandler)
        port = server.server_address[1]
        srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        srv_thread.start()
        try:
            res = CounterpartyResolver()
            res.add_legal_entity(LegalEntity("Acme LP", "GRP_A", lei="549300ACME0000000001"))
            res.add_bbg_alias("BBG_ACME", "GRP_A", is_firm_id=True)
            t0 = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
            msgs = [
                ChatMessage("HM1", "R_HTTP", "Chat", "PERSISTENT", t0 - timedelta(minutes=9), "sp1", True, "Meridian", "BBG_DEALER", "EUR5Y 25mm firm at 2.63"),
                ChatMessage("HM2", "R_HTTP", "Chat", "PERSISTENT", t0, "c1", False, "Acme", "BBG_ACME", "done, thanks"),
            ]
            tr = TradeRecord("T_HTTP", "Acme LP", "549300ACME0000000001", None, "sp1", "EUR5Y", "BUY", 25_000_000, 2.63, t0 + timedelta(seconds=15))

            # 1. Transient 429 retries and unwraps ```json``` fence -> verified MATCHED
            reader_ok = HttpEvidenceReader(
                HttpReaderConfig(
                    endpoint_url=f"http://127.0.0.1:{port}/retry_ok",
                    max_retries=1,
                    retry_backoff_seconds=0.01,
                )
            )
            out_ok = match_trade(tr, msgs, res, reader=reader_ok, gate_reader_on_ambiguity=False)
            self.assertEqual(call_counts["retry_ok"], 2)
            self.assertEqual(out_ok.evidence_label, "MATCHED")
            self.assertEqual(out_ok.message_id, "HM2")

            # 2. Fabricated quote over real HTTP fails closed to MODEL_QUOTE_UNVERIFIED
            reader_hal = HttpEvidenceReader(
                HttpReaderConfig(endpoint_url=f"http://127.0.0.1:{port}/hallucinate", max_retries=0)
            )
            out_hal = match_trade(tr, msgs, res, reader=reader_hal, gate_reader_on_ambiguity=False)
            self.assertEqual(out_hal.evidence_label, "UNMATCHED")
            self.assertEqual(out_hal.failure_bucket, "MODEL_QUOTE_UNVERIFIED")

            # 3. 302 redirect is blocked without following cross-host hop
            reader_redir = HttpEvidenceReader(
                HttpReaderConfig(endpoint_url=f"http://127.0.0.1:{port}/redirect", max_retries=0)
            )
            choice_redir = reader_redir(tr, msgs)
            self.assertEqual(choice_redir.verdict, "NO_MATCH")

            # 4. Oversized payload fails closed or raises ReaderTransportError when configured
            reader_big = HttpEvidenceReader(
                HttpReaderConfig(
                    endpoint_url=f"http://127.0.0.1:{port}/oversized",
                    max_response_bytes=512,
                    max_retries=0,
                    fail_closed_on_error=False,
                )
            )
            with self.assertRaises(ReaderTransportError):
                reader_big(tr, msgs)
        finally:
            server.shutdown()
            server.server_close()

    def test_batch_pipeline_cli_plan_match_dedup_and_pg17_staging(self) -> None:
        class _BatchLlmHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_body = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = json.loads(req_body["messages"][1]["content"])
                cands = user_msg["candidate_messages"]
                # Deterministically pick candidate containing "filled 25mm" or "done"
                chosen = cands[-1]
                payload = {
                    "verdict": "FILLED_WITH_US",
                    "message_id": chosen["message_id"],
                    "verbatim_quote": chosen["body_text"][:40],
                    "confidence": 0.91,
                    "reason": "verified via loopback gateway",
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BatchLlmHandler)
        port = server.server_address[1]
        srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                (d / "entities.csv").write_text(
                    "firm_group_id,canonical_group_name,legal_name,lei,client_ref_id,entity_form,direct_parent_lei\n"
                    "GRP_NB,Northbridge,Northbridge Master LP,549300NORTHBR0000011,REF_NB_LP,LP,549300NORTHBR0000001\n",
                    encoding="utf-8",
                )
                (d / "gleif.csv").write_text(
                    "child_lei,parent_lei\n"
                    "549300NORTHBR0000022,549300NORTHBR0000001\n",
                    encoding="utf-8",
                )
                (d / "aliases.csv").write_text(
                    "alias_kind,alias_value,firm_group_id,confidence\n"
                    "BBG_FIRM_ID,BBG1001,GRP_NB,1.0\n",
                    encoding="utf-8",
                )
                (d / "trades.csv").write_text(
                    "trade_id,counterparty_name,counterparty_lei,client_ref_id,salesperson_id,instrument,side,notional,rate,reported_exec_time,booking_time,original_tz,derivation_method,carry_link_id,trade_source\n"
                    "TR_TIER1,Northbridge Master LP,549300NORTHBR0000011,,desk_sp_1,US10Y,BUY,50000000,4.25,2026-12-10T13:01:00Z,2026-12-10T13:20:00Z,UTC,CAPTURED,BM_T1,OMS_RATES\n"
                    "TR_PARTIAL,Northbridge Cayman LLC,549300NORTHBR0000022,,desk_sp_1,EUR5Y,BUY,25000000,2.60,2026-12-10T14:00:15Z,2026-12-10T14:05:00Z,UTC,CAPTURED,,OMS_RATES\n"
                    "TR_DECL,Northbridge Master LP,549300NORTHBR0000011,,desk_sp_1,UK10Y,BUY,20000000,4.41,2026-12-10T16:00:10Z,,UTC,CAPTURED,,OMS_RATES\n"
                    "TR_UNMAP,Unknown Fund LP,549300UNKNWN00000099,,desk_sp_1,US10Y,BUY,10000000,4.25,2026-12-10T16:05:00Z,,UTC,CAPTURED,,OMS_RATES\n",
                    encoding="utf-8",
                )

                # Step 1: CLI plan subcommand
                plan_path = d / "aql_plan.json"
                unm_plan_path = d / "plan_unmapped.csv"
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_plan = batch_cli_main(
                        [
                            "plan",
                            "--trades", str(d / "trades.csv"),
                            "--entities-csv", str(d / "entities.csv"),
                            "--gleif-csv", str(d / "gleif.csv"),
                            "--aliases-csv", str(d / "aliases.csv"),
                            "--out-plan", str(plan_path),
                            "--unmapped-out", str(unm_plan_path),
                        ]
                    )
                self.assertEqual(rc_plan, 0)
                plan_obj = json.loads(plan_path.read_text(encoding="utf-8"))
                self.assertEqual(plan_obj["trade_count"], 4)
                self.assertEqual(plan_obj["mapped_trade_count"], 3)
                self.assertEqual(plan_obj["unmapped_trade_count"], 1)
                self.assertGreaterEqual(plan_obj["query_count"], 1)
                for q_entry in plan_obj["queries"]:
                    assert_read_only_aql(q_entry["query"])

                # Step 2: CLI match subcommand (include duplicate JSONL line to verify deduplication)
                msg_rows = [
                    {"message_id": "BM_T1", "room_id": "R_T1", "room_name": "Meridian NB", "room_type": "PERSISTENT", "event_time_utc": "2026-12-10T13:00:00Z", "sender_id": "c1", "sender_is_internal": False, "sender_firm": "Northbridge", "bbg_firm_id": "BBG1001", "body_text": "done 50mm US10Y at 4.25"},
                    {"message_id": "BM_P1", "room_id": "R_P", "room_name": "IB Chat", "room_type": "TRANSIENT", "event_time_utc": "2026-12-10T13:59:00Z", "sender_id": "desk_sp_1", "sender_is_internal": True, "sender_firm": "Meridian", "bbg_firm_id": "BBG_DEALER", "body_text": "can do 25mm EUR5Y at 2.60"},
                    {"message_id": "BM_P2", "room_id": "R_P", "room_name": "IB Chat", "room_type": "TRANSIENT", "event_time_utc": "2026-12-10T14:00:00Z", "sender_id": "c1", "sender_is_internal": False, "sender_firm": "Northbridge", "bbg_firm_id": "BBG1001", "body_text": "filled 25mm with you at 2.60, rest done away"},
                    {"message_id": "BM_P2", "room_id": "R_P", "room_name": "IB Chat", "room_type": "TRANSIENT", "event_time_utc": "2026-12-10T14:00:00Z", "sender_id": "c1", "sender_is_internal": False, "sender_firm": "Northbridge", "bbg_firm_id": "BBG1001", "body_text": "filled 25mm with you at 2.60, rest done away"},
                    {"message_id": "BM_D1", "room_id": "R_D", "room_name": "Meridian NB", "room_type": "PERSISTENT", "event_time_utc": "2026-12-10T15:59:00Z", "sender_id": "desk_sp_1", "sender_is_internal": True, "sender_firm": "Meridian", "bbg_firm_id": "BBG_DEALER", "body_text": "offering 20mm UK10Y at 4.41"},
                    {"message_id": "BM_D2", "room_id": "R_D", "room_name": "Meridian NB", "room_type": "PERSISTENT", "event_time_utc": "2026-12-10T16:00:00Z", "sender_id": "c1", "sender_is_internal": False, "sender_firm": "Northbridge", "bbg_firm_id": "BBG1001", "body_text": "done away on 20mm UK10Y"},
                ]
                msgs_path = d / "messages.jsonl"
                msgs_path.write_text("\n".join(json.dumps(r) for r in msg_rows) + "\n", encoding="utf-8")

                out_dir = d / "staging_out"
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_match = batch_cli_main(
                        [
                            "match",
                            "--trades", str(d / "trades.csv"),
                            "--messages", str(msgs_path),
                            "--entities-csv", str(d / "entities.csv"),
                            "--gleif-csv", str(d / "gleif.csv"),
                            "--aliases-csv", str(d / "aliases.csv"),
                            "--out-dir", str(out_dir),
                            "--workers", "4",
                            "--llm-endpoint", f"http://127.0.0.1:{port}/v1/chat/completions",
                        ]
                    )
                self.assertEqual(rc_match, 0)
                summary = json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["deduped_message_count"], 5)
                self.assertEqual(summary["outcome_labels"]["LINKED"], 1)
                self.assertEqual(summary["outcome_labels"]["MATCHED"], 1)
                self.assertEqual(summary["outcome_labels"]["DECLINED_CONTROL"], 1)
                self.assertEqual(summary["outcome_labels"]["UNMATCHED"], 1)
                self.assertEqual(summary["staged_trade_chat_link_rows"], 3)
                self.assertEqual(summary["late_bookings_flagged"], 1)

                links = [
                    json.loads(line)
                    for line in (out_dir / "trade_chat_link.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                by_tid = {r["trade_id"]: r for r in links}
                self.assertEqual(by_tid["TR_TIER1"]["evidence_label"], "LINKED")
                self.assertEqual(by_tid["TR_TIER1"]["tier"], "TIER_1_ID")
                # Tier 2 matched row NEVER auto-promotes to LINKED in PG17 staging
                self.assertEqual(by_tid["TR_PARTIAL"]["evidence_label"], "MATCHED")
                self.assertEqual(by_tid["TR_PARTIAL"]["verification_stage"], "OBSERVED")
                self.assertEqual(by_tid["TR_DECL"]["evidence_label"], "REJECTED")
                self.assertNotIn("TR_UNMAP", by_tid)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
