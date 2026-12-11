"""Two-tier counterparty identity resolver for OTC trade, GLEIF, and chat records.

Separates:
  - LegalEntity (exact LEI and client reference ID, preserving LP vs LLC for booking/allocations)
  - FirmGroup   (parent asset manager / trading group, used for chat room recall)

Any unseen chat firm or trade LEI is appended to an in-memory exception queue
and exported to CSV so newly onboarded counterparties never fail silently.
Standard-library Python 3 only (no third-party packages required).
"""

from __future__ import annotations

import csv
import itertools
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

_LEGAL_SUFFIX_RE = re.compile(
    r"\b("
    r"l\.?p\.?|l\.?l\.?c\.?|l\.?l\.?p\.?|ltd\.?|limited|inc\.?|incorporated|"
    r"corp\.?|corporation|plc|p\.l\.c\.|s\.?a\.?|s\.?a\.?r\.?l\.?|gmbh|ag|nv|bv|"
    r"co\.?|company|holdings?|partners?|management|capital|advisors?|advisers?|"
    r"asset|assets|global|group|fund|funds|master|feeder|offshore|onshore|"
    r"international|intl|uk|us|usa|europe|emea|americas|asia|cayman|luxembourg|dac|icav"
    r")\b",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_LEI_RE = re.compile(r"^[A-Z0-9]{20}$")
_RESOLVER_LINEAGE_SEQ = itertools.count(1)


def normalize_token(value: str) -> str:
    """Lowercase and collapse punctuation/whitespace for exact key comparison."""
    return _NON_ALNUM_RE.sub(" ", (value or "").strip().lower()).strip()


def extract_core_name(value: str) -> str:
    """Strip legal form words (LP, LLC, Ltd, etc.) ONLY as a diagnostic hint."""
    cleaned = _NON_ALNUM_RE.sub(" ", (value or "").strip().lower())
    stripped = _LEGAL_SUFFIX_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", stripped).strip()


def validate_lei(lei: Optional[str]) -> Optional[str]:
    """Return uppercased 20-char LEI or None if empty/invalid."""
    if not lei:
        return None
    candidate = lei.strip().upper()
    return candidate if _LEI_RE.match(candidate) else None


@dataclass(frozen=True, slots=True)
class FirmGroup:
    firm_group_id: str
    canonical_name: str
    ultimate_parent_lei: Optional[str] = None
    source: str = "REF_DATA"


@dataclass(frozen=True, slots=True)
class LegalEntity:
    legal_name: str
    firm_group_id: str
    lei: Optional[str] = None
    client_ref_id: Optional[str] = None
    entity_form: Optional[str] = None
    direct_parent_lei: Optional[str] = None
    source: str = "REF_DATA"


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    matched: bool
    firm_group_id: Optional[str]
    legal_entity: Optional[LegalEntity]
    method: str  # 'EXACT_LEI', 'GLEIF_PARENT_LEI', 'EXACT_CLIENT_REF', 'ROOM_BILATERAL_OVERRIDE', 'BBG_FIRM_ID', 'BBG_USER_UUID', 'EMAIL_DOMAIN', 'BBG_SENDER_FIRM', 'MANUAL_ALIAS', 'EXACT_NAME', 'UNMAPPED'
    confidence: float
    raw_input: str
    note: str = ""


VALID_BBG_ALIAS_KINDS = (
    "ROOM_BILATERAL_OVERRIDE",
    "BBG_FIRM_ID",
    "BBG_USER_UUID",
    "EMAIL_DOMAIN",
    "BBG_SENDER_FIRM",
    "MANUAL_ALIAS",
)


def _normalize_email_domain(value: Optional[str]) -> str:
    if not value:
        return ""
    raw = value.strip().lower()
    if "@" in raw:
        raw = raw.rsplit("@", 1)[-1]
    # Strip trailing punctuation/angle brackets while keeping domain dots/hyphens
    raw = raw.strip(" <>()[]\"',;")
    return raw if "." in raw and len(raw) >= 4 else normalize_token(raw)


@dataclass
class UnmappedRecord:
    kind: str
    raw_value: str
    normalized: str
    sample_context: str
    first_seen_utc: str
    last_seen_utc: str
    count: int = 1
    suggested_group_id: Optional[str] = None


class CounterpartyResolver:
    """In-memory two-tier counterparty table with automatic exception tracking."""

    def __init__(self) -> None:
        self.groups: Dict[str, FirmGroup] = {}
        self.by_lei: Dict[str, LegalEntity] = {}
        self.by_ultimate_parent_lei: Dict[str, str] = {}
        self.ambiguous_ultimate_parent_leis: set[str] = set()
        self.by_client_ref: Dict[str, LegalEntity] = {}
        self.by_legal_name: Dict[str, LegalEntity] = {}
        self.gleif_parent_of: Dict[str, str] = {}  # child_lei -> parent_lei
        self._gleif_chain_cache: Dict[str, Tuple[str, ...]] = {}
        self.room_override_to_group: Dict[str, Tuple[str, float]] = {}
        self.bbg_firm_id_to_group: Dict[str, Tuple[str, float]] = {}
        self.bbg_user_uuid_to_group: Dict[str, Tuple[str, float]] = {}
        self.email_domain_to_group: Dict[str, Tuple[str, float]] = {}
        self.bbg_sender_to_group: Dict[str, Tuple[str, float]] = {}
        self.manual_alias_to_group: Dict[str, Tuple[str, float]] = {}
        self.group_core_index: Dict[str, List[str]] = {}
        self.unmapped: Dict[Tuple[str, str], UnmappedRecord] = {}
        self._lineage_id: int = next(_RESOLVER_LINEAGE_SEQ)
        self._epoch: int = 0

    @property
    def lineage_id(self) -> int:
        return self._lineage_id

    @property
    def epoch(self) -> int:
        return self._epoch

    def clone_with_isolated_unmapped(self) -> "CounterpartyResolver":
        """Share immutable reference dictionaries in O(1) while isolating unmapped capture."""
        clone = CounterpartyResolver.__new__(CounterpartyResolver)
        clone.groups = self.groups
        clone.by_lei = self.by_lei
        clone.by_ultimate_parent_lei = self.by_ultimate_parent_lei
        clone.ambiguous_ultimate_parent_leis = self.ambiguous_ultimate_parent_leis
        clone.by_client_ref = self.by_client_ref
        clone.by_legal_name = self.by_legal_name
        clone.gleif_parent_of = self.gleif_parent_of
        clone._gleif_chain_cache = self._gleif_chain_cache
        clone.room_override_to_group = self.room_override_to_group
        clone.bbg_firm_id_to_group = self.bbg_firm_id_to_group
        clone.bbg_user_uuid_to_group = self.bbg_user_uuid_to_group
        clone.email_domain_to_group = self.email_domain_to_group
        clone.bbg_sender_to_group = self.bbg_sender_to_group
        clone.manual_alias_to_group = self.manual_alias_to_group
        clone.group_core_index = self.group_core_index
        clone.unmapped = {}
        clone._lineage_id = self._lineage_id
        clone._epoch = self._epoch
        return clone

    def _register_ultimate_parent_lei(self, raw_lei: Optional[str], firm_group_id: str) -> None:
        ulei = validate_lei(raw_lei)
        if not ulei:
            return
        if ulei in self.ambiguous_ultimate_parent_leis:
            return
        existing = self.by_ultimate_parent_lei.get(ulei)
        if existing is not None and existing != firm_group_id:
            del self.by_ultimate_parent_lei[ulei]
            self.ambiguous_ultimate_parent_leis.add(ulei)
        else:
            self.by_ultimate_parent_lei[ulei] = firm_group_id

    def add_group(self, group: FirmGroup) -> None:
        self._epoch += 1
        self.groups[group.firm_group_id] = group
        self._register_ultimate_parent_lei(group.ultimate_parent_lei, group.firm_group_id)
        core = extract_core_name(group.canonical_name)
        if core and len(core) >= 3:
            bucket = self.group_core_index.setdefault(core, [])
            if group.firm_group_id not in bucket:
                bucket.append(group.firm_group_id)

    def add_legal_entity(self, entity: LegalEntity) -> None:
        self._epoch += 1
        if entity.firm_group_id not in self.groups:
            self.add_group(
                FirmGroup(
                    firm_group_id=entity.firm_group_id,
                    canonical_name=entity.legal_name,
                    ultimate_parent_lei=entity.direct_parent_lei,
                    source=entity.source,
                )
            )
        lei = validate_lei(entity.lei)
        dparent = validate_lei(entity.direct_parent_lei)
        if lei:
            self.by_lei[lei] = entity
        if lei and dparent and lei != dparent:
            self.gleif_parent_of[lei] = dparent
            self._gleif_chain_cache.clear()
        if entity.client_ref_id:
            self.by_client_ref[entity.client_ref_id.strip().upper()] = entity
        norm_name = normalize_token(entity.legal_name)
        if norm_name:
            self.by_legal_name[norm_name] = entity

    def add_gleif_parent(self, child_lei: str, parent_lei: str) -> None:
        c = validate_lei(child_lei)
        p = validate_lei(parent_lei)
        if c and p and c != p:
            self._epoch += 1
            self.gleif_parent_of[c] = p
            self._gleif_chain_cache.clear()

    def add_typed_bbg_alias(
        self,
        alias_kind: str,
        alias_value: str,
        firm_group_id: str,
        *,
        confidence: float = 1.0,
    ) -> None:
        kind = (alias_kind or "BBG_SENDER_FIRM").strip().upper()
        if kind not in VALID_BBG_ALIAS_KINDS:
            raise ValueError(f"Unsupported alias_kind {kind!r}; expected one of {VALID_BBG_ALIAS_KINDS}")
        if kind == "EMAIL_DOMAIN":
            key = _normalize_email_domain(alias_value)
        else:
            key = normalize_token(alias_value)
        if not key:
            return
        self._epoch += 1
        target_map = {
            "ROOM_BILATERAL_OVERRIDE": self.room_override_to_group,
            "BBG_FIRM_ID": self.bbg_firm_id_to_group,
            "BBG_USER_UUID": self.bbg_user_uuid_to_group,
            "EMAIL_DOMAIN": self.email_domain_to_group,
            "BBG_SENDER_FIRM": self.bbg_sender_to_group,
            "MANUAL_ALIAS": self.manual_alias_to_group,
        }[kind]
        target_map[key] = (firm_group_id, confidence)

    def add_bbg_alias(
        self,
        alias_value: str,
        firm_group_id: str,
        *,
        is_firm_id: bool = False,
        confidence: float = 1.0,
        alias_kind: Optional[str] = None,
    ) -> None:
        kind = alias_kind or ("BBG_FIRM_ID" if is_firm_id else "BBG_SENDER_FIRM")
        self.add_typed_bbg_alias(kind, alias_value, firm_group_id, confidence=confidence)

    def _get_gleif_ancestors(self, lei: str, max_depth: int = 8) -> Tuple[str, ...]:
        cached = self._gleif_chain_cache.get(lei)
        if cached is not None:
            return cached
        ancestors: List[str] = []
        cur = lei
        seen = {cur}
        for _ in range(max_depth):
            nxt = self.gleif_parent_of.get(cur)
            if not nxt or nxt in seen:
                break
            seen.add(nxt)
            ancestors.append(nxt)
            cur = nxt
        res = tuple(ancestors)
        self._gleif_chain_cache[lei] = res
        return res

    def _walk_gleif_root(self, lei: str, max_depth: int = 8) -> str:
        ancestors = self._get_gleif_ancestors(lei, max_depth=max_depth)
        return ancestors[-1] if ancestors else lei

    def _record_unmapped(self, kind: str, raw_value: str, context: str = "") -> None:
        norm = normalize_token(raw_value)
        if not norm:
            return
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        key = (kind, norm)
        if key in self.unmapped:
            rec = self.unmapped[key]
            rec.count += 1
            rec.last_seen_utc = now
            return
        # Provide a non-authoritative hint ONLY for the human reviewer queue.
        core = extract_core_name(raw_value)
        hint_list = self.group_core_index.get(core, [])
        hint = hint_list[0] if len(hint_list) == 1 else None
        self.unmapped[key] = UnmappedRecord(
            kind=kind,
            raw_value=raw_value,
            normalized=norm,
            sample_context=context,
            first_seen_utc=now,
            last_seen_utc=now,
            count=1,
            suggested_group_id=hint,
        )

    def resolve_trade_counterparty(
        self,
        *,
        lei: Optional[str] = None,
        client_ref_id: Optional[str] = None,
        legal_name: Optional[str] = None,
        context: str = "",
    ) -> ResolutionResult:
        """Resolve a trade-side counterparty strictly from IDs first, then exact name."""
        clean_lei = validate_lei(lei)
        if clean_lei and clean_lei in self.by_lei:
            ent = self.by_lei[clean_lei]
            return ResolutionResult(
                matched=True,
                firm_group_id=ent.firm_group_id,
                legal_entity=ent,
                method="EXACT_LEI",
                confidence=1.0,
                raw_input=clean_lei,
            )

        ambiguous_parent_note = ""
        if clean_lei:
            if clean_lei in self.by_ultimate_parent_lei:
                return ResolutionResult(
                    matched=True,
                    firm_group_id=self.by_ultimate_parent_lei[clean_lei],
                    legal_entity=None,
                    method="GLEIF_PARENT_LEI",
                    confidence=0.95,
                    raw_input=clean_lei,
                    note=f"Resolved parent LEI {clean_lei} via FirmGroup.ultimate_parent_lei",
                )
            if clean_lei in self.ambiguous_ultimate_parent_leis:
                ambiguous_parent_note = f"Ambiguous ultimate_parent_lei {clean_lei} shared across multiple groups; "

            ancestors = self._get_gleif_ancestors(clean_lei)
            for anc_lei in reversed(ancestors):
                if anc_lei in self.by_lei:
                    parent_ent = self.by_lei[anc_lei]
                    return ResolutionResult(
                        matched=True,
                        firm_group_id=parent_ent.firm_group_id,
                        legal_entity=None,
                        method="GLEIF_PARENT_LEI",
                        confidence=0.95,
                        raw_input=clean_lei,
                        note=f"Resolved child LEI {clean_lei} via GLEIF parent {anc_lei}",
                    )
                if anc_lei in self.by_ultimate_parent_lei:
                    return ResolutionResult(
                        matched=True,
                        firm_group_id=self.by_ultimate_parent_lei[anc_lei],
                        legal_entity=None,
                        method="GLEIF_PARENT_LEI",
                        confidence=0.95,
                        raw_input=clean_lei,
                        note=f"Resolved child LEI {clean_lei} via FirmGroup.ultimate_parent_lei {anc_lei}",
                    )
                if anc_lei in self.ambiguous_ultimate_parent_leis:
                    ambiguous_parent_note = (
                        f"Ambiguous ultimate_parent_lei {anc_lei} shared across multiple groups; "
                    )

        if client_ref_id:
            clean_ref = client_ref_id.strip().upper()
            if clean_ref in self.by_client_ref:
                ent = self.by_client_ref[clean_ref]
                return ResolutionResult(
                    matched=True,
                    firm_group_id=ent.firm_group_id,
                    legal_entity=ent,
                    method="EXACT_CLIENT_REF",
                    confidence=1.0,
                    raw_input=clean_ref,
                )

        if legal_name:
            norm_name = normalize_token(legal_name)
            if norm_name in self.by_legal_name:
                ent = self.by_legal_name[norm_name]
                return ResolutionResult(
                    matched=True,
                    firm_group_id=ent.firm_group_id,
                    legal_entity=ent,
                    method="EXACT_NAME",
                    confidence=0.90,
                    raw_input=legal_name,
                )

        raw = clean_lei or (client_ref_id or "") or (legal_name or "")
        self._record_unmapped("TRADE_COUNTERPARTY", raw, context=context)
        return ResolutionResult(
            matched=False,
            firm_group_id=None,
            legal_entity=None,
            method="UNMAPPED",
            confidence=0.0,
            raw_input=raw,
            note=f"{ambiguous_parent_note}Queued for one-time human mapping; never guessed silently.",
        )

    def resolve_bbg_firm(
        self,
        *,
        bbg_firm_id: Optional[str] = None,
        sender_firm: Optional[str] = None,
        sender_id: Optional[str] = None,
        room_id: Optional[str] = None,
        context: str = "",
    ) -> ResolutionResult:
        """Resolve a Bloomberg chat participant to a parent FirmGroup in strict specificity order.

        Specificity precedence (highest to lowest):
          1. ROOM_BILATERAL_OVERRIDE (room_id)
          2. BBG_FIRM_ID (bbg_firm_id)
          3. BBG_USER_UUID (sender_id)
          4. EMAIL_DOMAIN (domain extracted from sender_id or sender_firm)
          5. BBG_SENDER_FIRM (sender_firm)
          6. MANUAL_ALIAS (bbg_firm_id or sender_firm or sender_id)
          7. EXACT_NAME (exact legal entity name on sender_firm)
        """
        if room_id and self.room_override_to_group:
            rkey = normalize_token(room_id)
            if rkey in self.room_override_to_group:
                gid, conf = self.room_override_to_group[rkey]
                return ResolutionResult(
                    matched=True,
                    firm_group_id=gid,
                    legal_entity=None,
                    method="ROOM_BILATERAL_OVERRIDE",
                    confidence=conf,
                    raw_input=room_id,
                )

        firm_id_key = normalize_token(bbg_firm_id) if bbg_firm_id else ""
        if firm_id_key and firm_id_key in self.bbg_firm_id_to_group:
            gid, conf = self.bbg_firm_id_to_group[firm_id_key]
            return ResolutionResult(
                matched=True,
                firm_group_id=gid,
                legal_entity=None,
                method="BBG_FIRM_ID",
                confidence=conf,
                raw_input=bbg_firm_id or "",
            )

        sender_id_key = normalize_token(sender_id) if sender_id else ""
        if sender_id_key and sender_id_key in self.bbg_user_uuid_to_group:
            gid, conf = self.bbg_user_uuid_to_group[sender_id_key]
            return ResolutionResult(
                matched=True,
                firm_group_id=gid,
                legal_entity=None,
                method="BBG_USER_UUID",
                confidence=conf,
                raw_input=sender_id or "",
            )

        if self.email_domain_to_group:
            for candidate_email in (sender_id, sender_firm):
                if candidate_email and ("@" in candidate_email or "." in candidate_email):
                    dom = _normalize_email_domain(candidate_email)
                    if dom and dom in self.email_domain_to_group:
                        gid, conf = self.email_domain_to_group[dom]
                        return ResolutionResult(
                            matched=True,
                            firm_group_id=gid,
                            legal_entity=None,
                            method="EMAIL_DOMAIN",
                            confidence=conf,
                            raw_input=candidate_email,
                        )

        sender_firm_key = normalize_token(sender_firm) if sender_firm else ""
        if sender_firm_key and sender_firm_key in self.bbg_sender_to_group:
            gid, conf = self.bbg_sender_to_group[sender_firm_key]
            return ResolutionResult(
                matched=True,
                firm_group_id=gid,
                legal_entity=None,
                method="BBG_SENDER_FIRM",
                confidence=conf,
                raw_input=sender_firm or "",
            )

        if self.manual_alias_to_group:
            for raw_cand, norm_cand in (
                (bbg_firm_id, firm_id_key),
                (sender_firm, sender_firm_key),
                (sender_id, sender_id_key),
            ):
                if norm_cand and norm_cand in self.manual_alias_to_group:
                    gid, conf = self.manual_alias_to_group[norm_cand]
                    return ResolutionResult(
                        matched=True,
                        firm_group_id=gid,
                        legal_entity=None,
                        method="MANUAL_ALIAS",
                        confidence=conf,
                        raw_input=raw_cand or "",
                    )

        if sender_firm_key and sender_firm_key in self.by_legal_name:
            ent = self.by_legal_name[sender_firm_key]
            return ResolutionResult(
                matched=True,
                firm_group_id=ent.firm_group_id,
                legal_entity=ent,
                method="EXACT_NAME",
                confidence=0.90,
                raw_input=sender_firm or "",
            )

        raw = bbg_firm_id or sender_firm or sender_id or ""
        if raw:
            self._record_unmapped("BBG_FIRM", raw, context=context)
        return ResolutionResult(
            matched=False,
            firm_group_id=None,
            legal_entity=None,
            method="UNMAPPED",
            confidence=0.0,
            raw_input=raw,
            note="Queued in unmapped_firm_queue.csv.",
        )

    # ---- CSV loaders (for reference entity, GLEIF L2, and chat alias exports) ----

    def load_entities_csv(self, path: Path, source: str = "REF_DATA") -> int:
        """Expected columns: firm_group_id, canonical_group_name, legal_name, lei, client_ref_id, entity_form, direct_parent_lei."""
        loaded = 0
        with path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                gid = (row.get("firm_group_id") or "").strip()
                if not gid:
                    continue
                gname = (row.get("canonical_group_name") or row.get("legal_name") or gid).strip()
                ulei = validate_lei(row.get("ultimate_parent_lei") or row.get("direct_parent_lei"))
                if gid not in self.groups:
                    self.add_group(
                        FirmGroup(
                            firm_group_id=gid,
                            canonical_name=gname,
                            ultimate_parent_lei=ulei,
                            source=source,
                        )
                    )
                elif ulei:
                    self._register_ultimate_parent_lei(ulei, gid)
                self.add_legal_entity(
                    LegalEntity(
                        legal_name=(row.get("legal_name") or gname).strip(),
                        firm_group_id=gid,
                        lei=row.get("lei"),
                        client_ref_id=(row.get("client_ref_id") or row.get("internal_client_id")),
                        entity_form=(row.get("entity_form") or "").strip() or None,
                        direct_parent_lei=validate_lei(row.get("direct_parent_lei")),
                        source=source,
                    )
                )
                loaded += 1
        return loaded

    def load_gleif_l2_csv(self, path: Path) -> int:
        """Expected columns: child_lei, parent_lei (from GLEIF relationship records)."""
        loaded = 0
        with path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                c = validate_lei(row.get("child_lei") or row.get("Relationship.StartNode.NodeID"))
                p = validate_lei(row.get("parent_lei") or row.get("Relationship.EndNode.NodeID"))
                if c and p:
                    self.add_gleif_parent(c, p)
                    loaded += 1
        return loaded

    def load_bbg_aliases_csv(self, path: Path) -> int:
        """Expected columns: alias_kind (6 PG17 bbg_firm_alias kinds), alias_value (or alias_value_raw/alias_value_norm), firm_group_id, confidence."""
        loaded = 0
        with path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                kind = (row.get("alias_kind") or "BBG_SENDER_FIRM").strip().upper()
                val = (
                    row.get("alias_value")
                    or row.get("alias_value_raw")
                    or row.get("alias_value_norm")
                    or ""
                ).strip()
                gid = (row.get("firm_group_id") or "").strip()
                conf = float(row.get("confidence") or 1.0)
                if val and gid:
                    self.add_typed_bbg_alias(kind, val, gid, confidence=conf)
                    loaded += 1
        return loaded

    def export_unmapped_csv(self, path: Path) -> int:
        """Write every unmapped entity/firm once for human-in-the-loop review."""
        rows: Iterable[UnmappedRecord] = sorted(
            self.unmapped.values(), key=lambda r: (-r.count, r.kind, r.normalized)
        )
        rows_list = list(rows)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "kind",
                    "raw_value",
                    "normalized",
                    "occurrence_count",
                    "suggested_group_id_hint",
                    "sample_context",
                    "first_seen_utc",
                    "last_seen_utc",
                    "approved_firm_group_id",
                    "reviewer",
                ]
            )
            for r in rows_list:
                writer.writerow(
                    [
                        r.kind,
                        r.raw_value,
                        r.normalized,
                        r.count,
                        r.suggested_group_id or "",
                        r.sample_context,
                        r.first_seen_utc,
                        r.last_seen_utc,
                        "",
                        "",
                    ]
                )
        return len(rows_list)
