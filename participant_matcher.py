"""Code-first participant-based trade-to-chat matcher with single-LLM evidence slot.

Design rules:
  1. Code normalizes timezones (UTC), shorthand sizes ('50mm' -> 50_000_000),
     and resolves counterparties via two-tier hierarchy (parent firm group).
  2. Code selects candidate rooms by PARTICIPANT (internal salesperson +
     external parent firm group inside UTC window), handling BOTH persistent
     bilateral rooms and transient one-off chats.
  3. Code detects collisions and explicit negative cues ('done away', 'traded away',
     'will pass') and renders the FINAL verdict.
  4. At most ONE language-model call reads the shortlisted chat to judge natural
     language, and EVERY returned quote is verified as an exact substring of the
     stored message text (prevents fabricated citations).
  5. Tier 2 matches NEVER auto-label as 'LINKED'; they emit 'MATCHED', 'AMBIGUOUS',
     'DECLINED_CONTROL', or 'UNMATCHED' with a diagnostic reason code.
"""

from __future__ import annotations

import concurrent.futures
import functools
import math
import re
import threading
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

from entity_resolver import CounterpartyResolver, ResolutionResult, normalize_token

# ---- Shorthand parsing ----

_SIZE_RE = re.compile(
    r"(?<![a-z0-9.])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(bn|b|bio|mm|mio|mn|m|yard|yards|k)?(?![a-z0-9])",
    re.IGNORECASE,
)
_RATE_RE = re.compile(r"(?<![a-z0-9.])(\d{1,4}\.\d{1,6})(?![a-z0-9])")

_POSITIVE_DONE_RE = re.compile(
    r"\b(done|agreed|all in|yours|mine|confirmed|filled|booked|lift|hit|we(?:'| a)?re on|done at)\b",
    re.IGNORECASE,
)
_NEGATIVE_DONE_RE = re.compile(
    r"\b(done away|traded away|pass|will pass|passing|no thanks|nothing done|"
    r"cancel(?:led|ed)?|pull(?:ed|ing)?|missed|lost|dnd|too wide|off for now|walked away)\b",
    re.IGNORECASE,
)
_STATED_TIME_RE = re.compile(r"\b(?:at\s+)?(\d{1,2}:\d{2}(?::\d{2})?)\s*(am|pm|utc|gmt|est|edt|bst)?\b", re.I)
_CLOCK_STRIP_RE = re.compile(
    r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|utc|gmt|est|edt|bst)?\b",
    re.IGNORECASE,
)
_SERIES_STRIP_RE = re.compile(
    r"\b(cdx|itraxx|itrx|cmb[sx]|abx|lcdx)((?:\s+[a-z]{2,8}){0,3})\s+(?:s(?:eries)?\s*)?\d{1,3}\b",
    re.IGNORECASE,
)
_PARTIAL_FILL_RE = re.compile(
    r"\b(half|partial(?:ly)?|rest\s+(?:done\s+|traded\s+)?away|"
    r"filled\s+\d+(?:\.\d+)?\s*(?:bn|b|bio|mm|mio|mn|m|k)?(?:\s+with\s+(?:you|us))?)\b",
    re.IGNORECASE,
)
_CLIENT_BUY_RE = re.compile(r"\b(buy|buying|lift|lifting|mine|pay\s+fixed|take|taking)\b", re.I)
_CLIENT_SELL_RE = re.compile(r"\b(sell|selling|hit|hitting|yours|receive\s+fixed|give|giving)\b", re.I)
_DEALER_OFFER_TO_BUYER_RE = re.compile(r"\b(offer|offering|offered)\b", re.I)
_DEALER_BID_TO_SELLER_RE = re.compile(r"\b(bid|bidding)\b", re.I)
_GENERIC_TICKER_RE = re.compile(
    r"\b(?:(?:us|uk|eur|de|jp|cad|aud)\d{1,2}y(?:irs)?|(?:cdx|itraxx)\s+[a-z]{2,6}\s+\d{1,3}|cdx[a-z]{2,4}\d{1,3})\b",
    re.IGNORECASE,
)

_UNIT_MULTIPLIERS = {
    "k": 1_000.0,
    "m": 1_000_000.0,
    "mm": 1_000_000.0,
    "mn": 1_000_000.0,
    "mio": 1_000_000.0,
    "b": 1_000_000_000.0,
    "bn": 1_000_000_000.0,
    "bio": 1_000_000_000.0,
    "yard": 1_000_000_000.0,
    "yards": 1_000_000_000.0,
}


@functools.lru_cache(maxsize=64)
def _cached_zoneinfo(tz_name: str) -> ZoneInfo:
    return ZoneInfo(tz_name)


def to_utc(ts: datetime | str, default_tz: str = "UTC") -> datetime:
    """Parse ISO-8601 or datetime and convert strictly to UTC."""
    if isinstance(ts, str):
        raw = ts.strip()
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    else:
        dt = ts
    if dt.tzinfo is None:
        tz = timezone.utc if default_tz == "UTC" else _cached_zoneinfo(default_tz)
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(timezone.utc)


def extract_sizes(text: str, assume_millions_for_bare_integers: bool = True) -> List[float]:
    """Extract plausible trade sizes from dealer chat shorthand (e.g. '50', '50mm', '500k').

    Explicit unit sizes ('43mm', '500k', '1.5bn') and explicit full amounts (>=100,000) are
    extracted first; inline clock timestamps ('10:43') and credit/index series numbers
    ('CDX IG 43', 'ITRAXX MAIN 42') are scrubbed before bare-integer million inference.
    """
    if not text:
        return []
    values: List[float] = []
    for num_s, unit_s in _SIZE_RE.findall(text):
        num = float(num_s.replace(",", ""))
        if num <= 0:
            continue
        unit = (unit_s or "").lower()
        if unit in _UNIT_MULTIPLIERS:
            values.append(num * _UNIT_MULTIPLIERS[unit])
        elif num >= 100_000:
            values.append(num)
    if assume_millions_for_bare_integers:
        scrubbed = _CLOCK_STRIP_RE.sub(" ", text)
        scrubbed = _SERIES_STRIP_RE.sub(r"\1\2 ", scrubbed)
        for num_s, unit_s in _SIZE_RE.findall(scrubbed):
            if unit_s:
                continue
            num = float(num_s.replace(",", ""))
            if num.is_integer() and 1 <= num <= 2000:
                val = num * 1_000_000.0
                if val not in values:
                    values.append(val)
    return values


def extract_rates(text: str) -> List[float]:
    return [float(x) for x in _RATE_RE.findall(text or "")]


def classify_resolution_text(text: str) -> str:
    """Return NEGATIVE, POSITIVE, MIXED, or NEUTRAL. Negative cues override plain 'done'."""
    has_neg = bool(_NEGATIVE_DONE_RE.search(text or ""))
    has_pos = bool(_POSITIVE_DONE_RE.search(text or ""))
    if has_neg and has_pos:
        # Handle "done away" containing the substring "done".
        cleaned = _NEGATIVE_DONE_RE.sub(" ", text or "")
        if _POSITIVE_DONE_RE.search(cleaned):
            return "MIXED"
        return "NEGATIVE"
    if has_neg:
        return "NEGATIVE"
    if has_pos:
        return "POSITIVE"
    return "NEUTRAL"


# ---- Data structures ----

@dataclass(frozen=True, slots=True)
class ChatMessage:
    message_id: str
    room_id: str
    room_name: str
    room_type: str  # 'PERSISTENT', 'TRANSIENT', 'UNKNOWN'
    event_time_utc: datetime
    sender_id: str
    sender_is_internal: bool
    sender_firm: Optional[str]
    bbg_firm_id: Optional[str]
    body_text: str


def hydrate_chat_message(row: Mapping[str, Any], default_tz: str = "UTC") -> ChatMessage:
    """Hydrate a ChatMessage 1:1 from an AQL RETURN projection or JSON export row."""
    raw_type = str(row.get("room_type") or "UNKNOWN").strip().upper()
    if raw_type not in ("PERSISTENT", "TRANSIENT", "UNKNOWN"):
        raw_type = "UNKNOWN"
    return ChatMessage(
        message_id=str(row["message_id"]),
        room_id=str(row["room_id"]),
        room_name=str(row.get("room_name") or ""),
        room_type=raw_type,
        event_time_utc=to_utc(row["event_time_utc"], default_tz=default_tz),
        sender_id=str(row["sender_id"]),
        sender_is_internal=bool(row.get("sender_is_internal", False)),
        sender_firm=str(row["sender_firm"]) if row.get("sender_firm") is not None else None,
        bbg_firm_id=str(row["bbg_firm_id"]) if row.get("bbg_firm_id") is not None else None,
        body_text=str(row.get("body_text") or ""),
    )


@dataclass(frozen=True, slots=True)
class TradeRecord:
    trade_id: str
    counterparty_name: str
    counterparty_lei: Optional[str]
    counterparty_client_ref_id: Optional[str]
    salesperson_id: str
    instrument: str  # e.g. 'EURUSD', 'US10Y', 'CDX IG 43'
    side: str        # 'BUY' or 'SELL'
    notional: float
    rate: Optional[float]
    reported_exec_utc: datetime
    booking_utc: Optional[datetime] = None
    original_tz: str = "UTC"
    derivation_method: str = "CAPTURED"  # flag 'DERIVED_FROM_UPDATE' for update-derived OMS clocks
    carry_link_id: Optional[str] = None  # Tier 1 exact message link ID if carried through booking


@dataclass(frozen=True, slots=True)
class EvidenceChoice:
    """Strict output schema required from the single pluggable LLM reader."""

    verdict: str  # 'FILLED_WITH_US', 'DECLINED_AWAY', 'AMBIGUOUS', 'NO_MATCH'
    message_id: Optional[str]
    verbatim_quote: Optional[str]
    confidence: float
    stated_time_text: Optional[str] = None
    reason: str = ""


class SingleEvidenceReader(Protocol):
    def select_evidence(
        self,
        trade: TradeRecord,
        candidate_messages: Sequence[ChatMessage],
    ) -> EvidenceChoice:
        ...


@dataclass(frozen=True, slots=True)
class CandidateScore:
    room_id: str
    room_type: str
    message: ChatMessage
    score: float
    matched_fields: Tuple[str, ...]
    resolution_tag: str
    time_delta_seconds: float


@dataclass(frozen=True, slots=True)
class MatchOutcome:
    trade_id: str
    tier: str               # 'TIER_1_ID', 'TIER_2_SCORED', 'NONE'
    evidence_label: str     # 'LINKED', 'MATCHED', 'AMBIGUOUS', 'DECLINED_CONTROL', 'UNMATCHED'
    failure_bucket: str     # 'OK' or exact diagnostic reason code
    room_id: Optional[str]
    message_id: Optional[str]
    chat_exec_utc: Optional[datetime]
    verbatim_quote: Optional[str]
    confidence: float
    collision_count: int
    top_candidates: Tuple[CandidateScore, ...]
    chat_to_book_seconds: Optional[float]
    late_flag: Optional[bool]
    notes: Tuple[str, ...] = ()


def verify_quote_verbatim(
    choice: EvidenceChoice, messages: Sequence[ChatMessage]
) -> Tuple[bool, Optional[ChatMessage]]:
    """Reject any LLM citation whose quote is not an exact substring of the stored text."""
    if not choice.message_id or not choice.verbatim_quote:
        return False, None
    by_id = {m.message_id: m for m in messages}
    msg = by_id.get(choice.message_id)
    if msg is None:
        return False, None
    quote_norm = re.sub(r"\s+", " ", choice.verbatim_quote.strip()).lower()
    body_norm = re.sub(r"\s+", " ", msg.body_text.strip()).lower()
    if len(quote_norm) < 2 or quote_norm not in body_norm:
        return False, None
    return True, msg


def deterministic_evidence_reader(
    trade: TradeRecord,
    candidate_messages: Sequence[ChatMessage],
    *,
    min_accept_score: float = 0.55,
    collision_margin: float = 0.06,
) -> EvidenceChoice:
    """Offline fallback reader (zero API calls) demonstrating the exact verified contract."""
    if not candidate_messages:
        return EvidenceChoice("NO_MATCH", None, None, 0.0, reason="empty candidates")

    by_room: Dict[str, List[ChatMessage]] = {}
    for m in candidate_messages:
        by_room.setdefault(m.room_id, []).append(m)

    scored: List[CandidateScore] = []
    for rmsgs in by_room.values():
        rmsgs_sorted = sorted(rmsgs, key=lambda x: x.event_time_utc)
        scored.extend(score_room_messages(trade, rmsgs_sorted))
    scored.sort(key=lambda c: (-c.score, abs(c.time_delta_seconds)))

    if not scored:
        return EvidenceChoice("NO_MATCH", None, None, 0.2, reason="no resolution cue")

    top_pos = [c for c in scored if c.resolution_tag in ("POSITIVE", "MIXED")]
    top_neg = [c for c in scored if c.resolution_tag == "NEGATIVE"]

    if top_neg and (
        not top_pos
        or top_pos[0].score < min_accept_score
        or top_neg[0].score >= top_pos[0].score
    ):
        neg = top_neg[0]
        return EvidenceChoice(
            verdict="DECLINED_AWAY",
            message_id=neg.message.message_id,
            verbatim_quote=neg.message.body_text.strip()[:120],
            confidence=min(0.99, round(neg.score, 4)),
            reason="turn-matched explicit negative cue",
        )

    best = top_pos[0]
    if best.score < min_accept_score:
        return EvidenceChoice(
            "NO_MATCH", None, None, min(0.99, round(best.score, 4)), reason="below threshold"
        )

    collisions = [
        c for c in top_pos[1:]
        if (best.score - c.score) <= collision_margin
        and (
            c.room_id != best.room_id
            or abs((c.message.event_time_utc - best.message.event_time_utc).total_seconds()) > 90
        )
    ]
    if collisions:
        return EvidenceChoice(
            verdict="AMBIGUOUS",
            message_id=best.message.message_id,
            verbatim_quote=best.message.body_text.strip()[:120],
            confidence=0.50,
            reason="unresolved same-score turn collision",
        )

    st = _STATED_TIME_RE.search(best.message.body_text or "")
    return EvidenceChoice(
        verdict="FILLED_WITH_US",
        message_id=best.message.message_id,
        verbatim_quote=best.message.body_text.strip()[:120],
        confidence=min(0.99, round(best.score, 4)),
        stated_time_text=st.group(0) if st else None,
        reason="turn-matched positive resolution",
    )


@functools.lru_cache(maxsize=256)
def build_instrument_pattern(instrument: str) -> re.Pattern[str]:
    """Compile a boundary-safe instrument matcher supporting spaced, compact, slash, and size-glued tickers."""
    norm = normalize_token(instrument)
    compact = norm.replace(" ", "")
    alts: List[str] = []
    if norm:
        alts.append(r"\s+".join(re.escape(p) for p in norm.split()))
    if compact and compact != norm:
        alts.append(re.escape(compact))
    if len(compact) == 6 and compact.isalpha():
        alts.append(rf"{re.escape(compact[:3])}\s+{re.escape(compact[3:])}")
    if not alts:
        return re.compile(r"(?!x)x")
    joined = "|".join(alts)
    return re.compile(rf"(?:\b|(?<=\dmm)|(?<=\dbn)|(?<=\d[mbk]))(?:{joined})\b", re.IGNORECASE)


def infer_message_side(body_text: str, sender_is_internal: bool) -> Optional[str]:
    """Infer client BUY vs SELL direction from dealer bid/offer or client lift/hit phrasing."""
    txt = body_text or ""
    if sender_is_internal:
        has_buy = bool(_DEALER_OFFER_TO_BUYER_RE.search(txt))
        has_sell = bool(_DEALER_BID_TO_SELLER_RE.search(txt))
    else:
        has_buy = bool(_CLIENT_BUY_RE.search(txt))
        has_sell = bool(_CLIENT_SELL_RE.search(txt))
    if has_buy and not has_sell:
        return "BUY"
    if has_sell and not has_buy:
        return "SELL"
    return None


@dataclass(frozen=True, slots=True)
class ParsedMessageFeatures:
    """Precomputed trade-invariant lexical extractions for a single ChatMessage."""

    resolution_tag: str
    body_norm: str
    has_any_ticker: bool
    sizes: Tuple[float, ...]
    rates: Tuple[float, ...]
    inferred_side: Optional[str]
    is_partial_fill: bool


@functools.lru_cache(maxsize=16384)
def _extract_message_features(body_text: str, sender_is_internal: bool) -> ParsedMessageFeatures:
    body = body_text or ""
    b_norm = normalize_token(body)
    tag = classify_resolution_text(body)
    return ParsedMessageFeatures(
        resolution_tag=tag,
        body_norm=b_norm,
        has_any_ticker=bool(_GENERIC_TICKER_RE.search(b_norm)),
        sizes=tuple(extract_sizes(body)),
        rates=tuple(extract_rates(body)),
        inferred_side=infer_message_side(body, sender_is_internal),
        is_partial_fill=bool(_PARTIAL_FILL_RE.search(body)) if tag == "MIXED" else False,
    )


def score_room_messages(
    trade: TradeRecord,
    room_messages: Sequence[ChatMessage],
    *,
    rate_tol_abs: float = 0.02,
    size_tol_rel: float = 0.02,
    block_allocation_allowed: bool = True,
    turn_window_seconds: float = 900.0,
    turn_decay_tau: float = 1800.0,
    feature_map: Optional[Mapping[int, ParsedMessageFeatures]] = None,
) -> List[CandidateScore]:
    """Score candidate resolution messages inside a single shortlisted room using causal turn decay."""
    if not room_messages:
        return []
    inst_re = build_instrument_pattern(trade.instrument)
    trade_side = (trade.side or "").strip().upper()
    tau_trade = 7200.0 if trade.derivation_method == "DERIVED_FROM_UPDATE" else 1800.0

    feats: List[ParsedMessageFeatures] = []
    has_inst: List[bool] = []
    other_inst: List[bool] = []

    for m in room_messages:
        f = feature_map.get(id(m)) if feature_map is not None else None
        if f is None:
            f = _extract_message_features(m.body_text or "", m.sender_is_internal)
        feats.append(f)
        inst_hit = bool(inst_re.search(f.body_norm))
        has_inst.append(inst_hit)
        other_inst.append((not inst_hit) and f.has_any_ticker)

    scored: List[CandidateScore] = []
    for i, msg in enumerate(room_messages):
        f_i = feats[i]
        tag = f_i.resolution_tag
        if tag == "NEUTRAL":
            continue

        effective_tag = tag
        fields: List[str] = []
        score = 0.0

        if tag == "POSITIVE":
            score += 0.30
            fields.append("positive_cue")
        elif tag == "NEGATIVE":
            score += 0.30
            fields.append("negative_cue")
        else:  # MIXED
            if f_i.is_partial_fill:
                effective_tag = "POSITIVE"
                score += 0.30
                fields.append("partial_fill_positive_cue")
            else:
                effective_tag = "NEGATIVE"
                score += 0.25
                fields.append("mixed_negative_cue")

        turn_inst_weight = 1.0 if has_inst[i] else 0.0
        turn_exact_size_weight = 0.0
        turn_block_size_weight = 0.0
        turn_has_any_size = bool(f_i.sizes)
        turn_rate_weight = 0.0
        turn_has_any_rate = bool(f_i.rates)
        turn_side: Optional[str] = f_i.inferred_side

        if trade.notional > 0 and f_i.sizes:
            if any(abs(s - trade.notional) / trade.notional <= size_tol_rel for s in f_i.sizes):
                turn_exact_size_weight = 1.0
            elif block_allocation_allowed and any(
                trade.notional < s <= trade.notional * 10.0 for s in f_i.sizes
            ):
                turn_block_size_weight = 1.0

        if trade.rate is not None and f_i.rates:
            if any(abs(r - trade.rate) <= rate_tol_abs for r in f_i.rates):
                turn_rate_weight = 1.0

        saw_target_inst = has_inst[i]
        for j in range(i - 1, -1, -1):
            prev_msg = room_messages[j]
            if prev_msg.room_id != msg.room_id:
                continue
            dt_turn = (msg.event_time_utc - prev_msg.event_time_utc).total_seconds()
            if dt_turn > turn_window_seconds or dt_turn < 0:
                break
            f_j = feats[j]
            if f_j.resolution_tag != "NEUTRAL" and dt_turn > 90.0:
                break
            if other_inst[j] and saw_target_inst:
                break

            w = max(0.80, math.exp(-dt_turn / turn_decay_tau))
            if has_inst[j]:
                saw_target_inst = True
                if w > turn_inst_weight:
                    turn_inst_weight = w
            if f_j.sizes:
                turn_has_any_size = True
                if trade.notional > 0:
                    if any(abs(s - trade.notional) / trade.notional <= size_tol_rel for s in f_j.sizes):
                        if w > turn_exact_size_weight:
                            turn_exact_size_weight = w
                    elif block_allocation_allowed and any(
                        trade.notional < s <= trade.notional * 10.0 for s in f_j.sizes
                    ):
                        if w > turn_block_size_weight:
                            turn_block_size_weight = w
            if f_j.rates:
                turn_has_any_rate = True
                if trade.rate is not None and any(abs(r - trade.rate) <= rate_tol_abs for r in f_j.rates):
                    if w > turn_rate_weight:
                        turn_rate_weight = w
            if turn_side is None and f_j.inferred_side is not None:
                turn_side = f_j.inferred_side

        if turn_inst_weight >= 0.999:
            score += 0.22
            fields.append("instrument_msg")
        elif turn_inst_weight > 0:
            score += round(0.20 * turn_inst_weight, 4)
            fields.append("instrument_turn")
        elif other_inst[i]:
            score -= 0.18
            fields.append("instrument_conflict")

        if turn_exact_size_weight >= 0.999:
            score += 0.22
            fields.append("size_exact")
        elif turn_exact_size_weight > 0:
            score += round(0.19 * turn_exact_size_weight, 4)
            fields.append("size_turn")
        elif turn_block_size_weight > 0:
            score += round(0.10 * turn_block_size_weight, 4)
            fields.append("size_block_slice")
        elif turn_has_any_size and trade.notional > 0:
            score -= 0.14
            fields.append("size_conflict")

        if turn_rate_weight >= 0.999:
            score += 0.20
            fields.append("rate")
        elif turn_rate_weight > 0:
            score += round(0.18 * turn_rate_weight, 4)
            fields.append("rate_turn")
        elif turn_has_any_rate and trade.rate is not None:
            score -= 0.18
            fields.append("rate_conflict")

        if trade_side in ("BUY", "SELL") and turn_side is not None:
            if turn_side == trade_side:
                score += 0.18
                fields.append("side_match")
            else:
                score -= 0.10
                fields.append("side_conflict")

        delta_s = (trade.reported_exec_utc - msg.event_time_utc).total_seconds()
        if 0 <= delta_s <= max(7200.0, tau_trade * 2.5):
            score += round(0.12 * math.exp(-delta_s / tau_trade), 4)
            fields.append("time_prior_decay")
        elif -120.0 <= delta_s < 0:
            score += round(0.08 * math.exp(-abs(delta_s) / 120.0), 4)
            fields.append("time_clock_skew")

        if not msg.sender_is_internal and effective_tag == "POSITIVE":
            score += 0.04
            fields.append("external_acceptance")

        scored.append(
            CandidateScore(
                room_id=msg.room_id,
                room_type=msg.room_type,
                message=msg,
                score=round(max(0.0, score), 4),
                matched_fields=tuple(fields),
                resolution_tag=effective_tag,
                time_delta_seconds=round(delta_s, 1),
            )
        )

    scored.sort(key=lambda c: (-c.score, abs(c.time_delta_seconds)))
    return scored


def build_turn_shortlist(
    room_msgs: Sequence[ChatMessage],
    candidates: Sequence[CandidateScore],
    radius_s: float = 900.0,
) -> List[ChatMessage]:
    """Slice a room window down to the local conversational turn(s) around top candidate anchors."""
    anchors = [c.message.event_time_utc for c in candidates[:3] if c.room_id == (room_msgs[0].room_id if room_msgs else c.room_id)]
    if not anchors:
        return list(room_msgs)
    return [
        m for m in room_msgs
        if any(-120.0 <= (t_a - m.event_time_utc).total_seconds() <= radius_s for t_a in anchors)
    ]


class MessageCorpusIndex:
    """Immutable O(M log M) sorted-UTC & salesperson-room bisect index over ChatMessage rows."""

    def __init__(self, messages: Sequence[ChatMessage]) -> None:
        snapshot = list(messages)
        self.empty: bool = len(snapshot) == 0
        self.by_id: Dict[str, ChatMessage] = {}
        for m in snapshot:
            self.by_id.setdefault(m.message_id, m)

        indexed = sorted(enumerate(snapshot), key=lambda pair: (pair[1].event_time_utc, pair[0]))
        self.sorted_msgs: List[ChatMessage] = [m for _, m in indexed]
        self.sorted_times: List[datetime] = [m.event_time_utc for m in self.sorted_msgs]
        self.sorted_ranks: List[int] = [orig_rk for orig_rk, _ in indexed]
        self.db_min: Optional[datetime] = self.sorted_times[0] if self.sorted_times else None
        self.db_max: Optional[datetime] = self.sorted_times[-1] if self.sorted_times else None

        self.room_msgs: Dict[str, List[ChatMessage]] = {}
        self.room_times: Dict[str, List[datetime]] = {}
        self.room_min_ranks: Dict[str, List[int]] = {}
        self.room_name_norm: Dict[str, str] = {}
        self.sp_events: Dict[str, Tuple[List[datetime], List[str]]] = {}
        sp_temp: Dict[str, List[Tuple[datetime, str]]] = {}

        self.features_by_msg_id: Dict[int, ParsedMessageFeatures] = {}

        for m, rk in zip(self.sorted_msgs, self.sorted_ranks):
            rid = m.room_id
            if rid not in self.room_msgs:
                self.room_msgs[rid] = []
                self.room_times[rid] = []
                self.room_min_ranks[rid] = []
                self.room_name_norm[rid] = normalize_token(m.room_name)
            self.room_msgs[rid].append(m)
            self.room_times[rid].append(m.event_time_utc)
            self.room_min_ranks[rid].append(rk)
            if m.sender_is_internal:
                sp_temp.setdefault(m.sender_id, []).append((m.event_time_utc, rid))

            self.features_by_msg_id[id(m)] = _extract_message_features(
                m.body_text or "", m.sender_is_internal
            )

        for sp_id, pairs in sp_temp.items():
            self.sp_events[sp_id] = ([p[0] for p in pairs], [p[1] for p in pairs])

        self._cache_lock = threading.Lock()
        self._firm_caches: Dict[
            Tuple[int, int],
            Dict[Tuple[Optional[str], Optional[str], Optional[str], str], ResolutionResult],
        ] = {}

    def __bool__(self) -> bool:
        return not self.empty

    def __len__(self) -> int:
        return len(self.sorted_msgs)

    def has_any_in_range(self, start: datetime, end: datetime) -> bool:
        lo = bisect_left(self.sorted_times, start)
        return lo < len(self.sorted_times) and self.sorted_times[lo] <= end

    def has_sp_in_range(self, sp_id: str, start: datetime, end: datetime) -> bool:
        entry = self.sp_events.get(sp_id)
        if not entry:
            return False
        ts_list, _ = entry
        lo = bisect_left(ts_list, start)
        return lo < len(ts_list) and ts_list[lo] <= end

    def slice_room(self, rid: str, start: datetime, end: datetime) -> List[ChatMessage]:
        rtimes = self.room_times[rid]
        lo = bisect_left(rtimes, start)
        hi = bisect_right(rtimes, end)
        return self.room_msgs[rid][lo:hi]

    def resolve_firm_cached(
        self,
        resolver: CounterpartyResolver,
        m: ChatMessage,
        rid: str,
    ) -> ResolutionResult:
        state_key = (resolver.lineage_id, resolver.epoch)
        bucket = self._firm_caches.get(state_key)
        if bucket is None:
            with self._cache_lock:
                bucket = self._firm_caches.get(state_key)
                if bucket is None:
                    if len(self._firm_caches) >= 16:
                        oldest_key = next(iter(self._firm_caches))
                        self._firm_caches.pop(oldest_key, None)
                    bucket = {}
                    self._firm_caches[state_key] = bucket
        key = (m.bbg_firm_id, m.sender_firm, m.sender_id, rid)
        cached = bucket.get(key)
        if cached is not None:
            return cached
        res = resolver.resolve_bbg_firm(
            bbg_firm_id=m.bbg_firm_id,
            sender_firm=m.sender_firm,
            sender_id=m.sender_id,
            room_id=rid,
            context=f"room:{rid}",
        )
        if res.matched:
            bucket[key] = res
        return res


@dataclass(frozen=True, slots=True)
class _PreparedTradeMatch:
    """Immutable deterministic Phase-1 scoring artifact before optional Phase-2 reader I/O."""

    immediate_outcome: Optional[MatchOutcome]
    best: Optional[CandidateScore] = None
    collisions: Tuple[CandidateScore, ...] = ()
    all_scored_top5: Tuple[CandidateScore, ...] = ()
    shortlist_msgs: Tuple[ChatMessage, ...] = ()
    notes: Tuple[str, ...] = ()


def _finalize_reader_choice(
    trade: TradeRecord,
    prep: _PreparedTradeMatch,
    choice: Optional[EvidenceChoice],
    *,
    deadline_seconds: int,
    collision_margin: float,
) -> MatchOutcome:
    assert prep.best is not None
    best = prep.best
    collisions = list(prep.collisions)
    notes = list(prep.notes)
    chosen_msg = best.message
    chosen_quote = best.message.body_text.strip()[:120]
    chosen_conf = min(1.0, round(best.score, 4))
    unresolved_collisions = list(collisions)

    if choice is not None:
        if choice.verdict == "DECLINED_AWAY":
            ok, vmsg = verify_quote_verbatim(choice, prep.shortlist_msgs)
            if not ok or vmsg is None:
                return MatchOutcome(
                    trade.trade_id, "TIER_2_SCORED", "UNMATCHED", "MODEL_QUOTE_UNVERIFIED",
                    best.room_id, None, None, None, 0.0, len(collisions),
                    prep.all_scored_top5, None, None,
                    tuple(notes + ["Rejected LLM decline: verbatim quote failed substring check."]),
                )
            return MatchOutcome(
                trade.trade_id, "TIER_2_SCORED", "DECLINED_CONTROL", "DONE_AWAY_REJECTED",
                vmsg.room_id, vmsg.message_id, vmsg.event_time_utc, choice.verbatim_quote,
                min(1.0, max(0.0, round(choice.confidence, 4))), len(collisions),
                prep.all_scored_top5, None, None,
                tuple(notes + [f"Reader rejected: {choice.reason}"]),
            )
        if choice.verdict == "FILLED_WITH_US":
            ok, vmsg = verify_quote_verbatim(choice, prep.shortlist_msgs)
            if not ok or vmsg is None:
                return MatchOutcome(
                    trade.trade_id, "TIER_2_SCORED", "UNMATCHED", "MODEL_QUOTE_UNVERIFIED",
                    best.room_id, None, None, None, 0.0, len(collisions),
                    prep.all_scored_top5, None, None,
                    tuple(notes + ["Rejected LLM choice: verbatim quote failed substring check."]),
                )
            chosen_msg = vmsg
            chosen_quote = choice.verbatim_quote or chosen_quote
            chosen_conf = min(1.0, max(0.0, round((min(1.0, best.score) + choice.confidence) / 2.0, 4)))
            unresolved_collisions = [c for c in collisions if c.room_id != chosen_msg.room_id]
        elif choice.verdict == "AMBIGUOUS":
            return MatchOutcome(
                trade.trade_id, "TIER_2_SCORED", "AMBIGUOUS", "COLLISION_AMBIGUOUS",
                best.room_id, None, None, None,
                min(1.0, max(0.0, round(choice.confidence, 4))), max(1, len(collisions)),
                prep.all_scored_top5, None, None,
                tuple(notes + [f"Reader flagged ambiguous: {choice.reason}"]),
            )
        else:
            return MatchOutcome(
                trade.trade_id, "TIER_2_SCORED", "UNMATCHED", "MODEL_MISS",
                best.room_id, None, None, None,
                min(1.0, max(0.0, round(choice.confidence, 4))), len(collisions),
                prep.all_scored_top5, None, None, tuple(notes),
            )

    if unresolved_collisions:
        return MatchOutcome(
            trade.trade_id, "TIER_2_SCORED", "AMBIGUOUS", "COLLISION_AMBIGUOUS",
            chosen_msg.room_id, chosen_msg.message_id, chosen_msg.event_time_utc,
            chosen_quote, chosen_conf, len(unresolved_collisions), prep.all_scored_top5,
            None, None,
            tuple(notes + [f"{len(unresolved_collisions)} competing candidate(s) within {collision_margin} score margin."]),
        )

    delay_s: Optional[float] = None
    late_flag: Optional[bool] = None
    if trade.booking_utc is not None:
        delay_s = round((trade.booking_utc - chosen_msg.event_time_utc).total_seconds(), 1)
        late_flag = delay_s > deadline_seconds

    # Note: NEVER emits 'LINKED' here (Tier 2 requires supervisor approval to promote).
    return MatchOutcome(
        trade_id=trade.trade_id,
        tier="TIER_2_SCORED",
        evidence_label="MATCHED",
        failure_bucket="OK",
        room_id=chosen_msg.room_id,
        message_id=chosen_msg.message_id,
        chat_exec_utc=chosen_msg.event_time_utc,
        verbatim_quote=chosen_quote,
        confidence=chosen_conf,
        collision_count=0,
        top_candidates=prep.all_scored_top5,
        chat_to_book_seconds=delay_s,
        late_flag=late_flag,
        notes=tuple(notes),
    )


def _prepare_trade_match(
    trade: TradeRecord,
    all_messages: Union[Sequence[ChatMessage], MessageCorpusIndex],
    resolver: CounterpartyResolver,
    *,
    lookback_minutes: int = 90,
    derived_update_lookback_minutes: int = 240,
    lookahead_minutes: int = 5,
    deadline_seconds: int = 900,  # 15 minutes
    collision_margin: float = 0.06,
    min_accept_score: float = 0.55,
    has_reader: bool = False,
    gate_reader_on_ambiguity: bool = False,
    reader_high_conf_threshold: float = 0.85,
    use_participant_query: bool = True,
    use_two_tier_parent: bool = True,
    simulate_naive_tz_bug_hours: int = 0,
    reader_stats: Optional[Dict[str, int]] = None,
) -> _PreparedTradeMatch:
    """Deterministic single-thread Phase 1: entity resolution, window slice, and causal turn scoring."""
    notes: List[str] = []

    effective_lookback = lookback_minutes
    if trade.derivation_method == "DERIVED_FROM_UPDATE":
        max_24h_lookback = max(1, 24 * 60 - max(0, lookahead_minutes))
        effective_lookback = min(
            max(lookback_minutes, derived_update_lookback_minutes),
            max_24h_lookback,
        )
        notes.append(
            f"Warning: trade execution timestamp is DERIVED_FROM_UPDATE; widened lookback to {effective_lookback}m (<=24h cap)."
        )

    idx = all_messages if isinstance(all_messages, MessageCorpusIndex) else None

    # Tier 1: Exact carried link ID (zero fuzzy matching)
    if trade.carry_link_id:
        m_hit: Optional[ChatMessage] = None
        if idx is not None:
            m_hit = idx.by_id.get(trade.carry_link_id)
        else:
            for m in all_messages:  # type: ignore[union-attr]
                if m.message_id == trade.carry_link_id:
                    m_hit = m
                    break
        if m_hit is not None:
            delay = (
                (trade.booking_utc - m_hit.event_time_utc).total_seconds()
                if trade.booking_utc
                else None
            )
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade_id=trade.trade_id,
                    tier="TIER_1_ID",
                    evidence_label="LINKED",
                    failure_bucket="OK",
                    room_id=m_hit.room_id,
                    message_id=m_hit.message_id,
                    chat_exec_utc=m_hit.event_time_utc,
                    verbatim_quote=m_hit.body_text.strip()[:120],
                    confidence=1.0,
                    collision_count=0,
                    top_candidates=(),
                    chat_to_book_seconds=delay,
                    late_flag=(delay > deadline_seconds) if delay is not None else None,
                    notes=tuple(notes),
                )
            )

    if idx is not None:
        if idx.empty or idx.db_min is None or idx.db_max is None:
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade.trade_id, "NONE", "UNMATCHED", "MISSING_FROM_DB",
                    None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                )
            )
        db_min, db_max = idx.db_min, idx.db_max
    else:
        if not all_messages:
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade.trade_id, "NONE", "UNMATCHED", "MISSING_FROM_DB",
                    None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                )
            )
        it = iter(all_messages)  # type: ignore[arg-type]
        first_ts = next(it).event_time_utc
        db_min = first_ts
        db_max = first_ts
        for m in it:
            ts = m.event_time_utc
            if ts < db_min:
                db_min = ts
            elif ts > db_max:
                db_max = ts

    ref_time = trade.reported_exec_utc + timedelta(hours=simulate_naive_tz_bug_hours)
    win_start = ref_time - timedelta(minutes=effective_lookback)
    win_end = ref_time + timedelta(minutes=lookahead_minutes)

    if win_end < db_min or win_start > db_max:
        bucket = "DATE_OUT_OF_RANGE"
        for shift in (-5, -4, 4, 5):
            shifted = ref_time + timedelta(hours=shift)
            if db_min <= shifted <= db_max:
                bucket = "TIMEZONE_OFFSET_SUSPECTED"
                notes.append(f"Messages exist around {shift:+d}h offset from trade timestamp.")
                break
        return _PreparedTradeMatch(
            immediate_outcome=MatchOutcome(
                trade.trade_id, "NONE", "UNMATCHED", bucket,
                None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
            )
        )

    # Resolve counterparty
    if use_two_tier_parent:
        cpty_res = resolver.resolve_trade_counterparty(
            lei=trade.counterparty_lei,
            client_ref_id=trade.counterparty_client_ref_id,
            legal_name=trade.counterparty_name,
            context=f"trade:{trade.trade_id}",
        )
        if not cpty_res.matched or not cpty_res.firm_group_id:
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade.trade_id, "NONE", "UNMATCHED", "UNMAPPED_ENTITY",
                    None, None, None, None, 0.0, 0, (), None, None,
                    tuple(notes + [cpty_res.note]),
                )
            )
        target_group_id = cpty_res.firm_group_id
    else:
        target_group_id = normalize_token(trade.counterparty_name)

    candidate_rooms: Dict[str, List[ChatMessage]] = {}
    if idx is not None:
        if not idx.has_any_in_range(win_start, win_end):
            bucket = "WINDOW_MISS"
            for shift in (-5, -4, 4, 5):
                if idx.has_any_in_range(win_start + timedelta(hours=shift), win_end + timedelta(hours=shift)):
                    bucket = "TIMEZONE_OFFSET_SUSPECTED"
                    notes.append(f"Window empty; traffic appears at {shift:+d}h offset.")
                    break
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade.trade_id, "NONE", "UNMATCHED", bucket,
                    None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                )
            )

        if use_participant_query:
            sp_entry = idx.sp_events.get(trade.salesperson_id)
            if not sp_entry:
                return _PreparedTradeMatch(
                    immediate_outcome=MatchOutcome(
                        trade.trade_id, "NONE", "UNMATCHED", "SALESPERSON_MISSING",
                        None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                    )
                )
            sp_ts, sp_rids = sp_entry
            lo_sp = bisect_left(sp_ts, win_start)
            hi_sp = bisect_right(sp_ts, win_end)
            if lo_sp >= hi_sp:
                return _PreparedTradeMatch(
                    immediate_outcome=MatchOutcome(
                        trade.trade_id, "NONE", "UNMATCHED", "SALESPERSON_MISSING",
                        None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                    )
                )
            first_rank_by_rid: Dict[str, int] = {}
            room_slices_cache: Dict[str, List[ChatMessage]] = {}
            for k in range(lo_sp, hi_sp):
                rid = sp_rids[k]
                if rid not in first_rank_by_rid:
                    rtimes = idx.room_times[rid]
                    r_lo = bisect_left(rtimes, win_start)
                    r_hi = bisect_right(rtimes, win_end)
                    room_slices_cache[rid] = idx.room_msgs[rid][r_lo:r_hi]
                    first_rank_by_rid[rid] = min(idx.room_min_ranks[rid][r_lo:r_hi])
            for rid, _ in sorted(first_rank_by_rid.items(), key=lambda kv: kv[1]):
                msgs = room_slices_cache[rid]
                has_ext_match = False
                for m in msgs:
                    if m.sender_is_internal:
                        continue
                    if use_two_tier_parent:
                        fres = idx.resolve_firm_cached(resolver, m, rid)
                        if fres.matched and fres.firm_group_id == target_group_id:
                            has_ext_match = True
                            break
                    else:
                        if normalize_token(m.sender_firm or "") == target_group_id:
                            has_ext_match = True
                            break
                if has_ext_match:
                    candidate_rooms[rid] = msgs
        else:
            lo_w = bisect_left(idx.sorted_times, win_start)
            hi_w = bisect_right(idx.sorted_times, win_end)
            needle = target_group_id
            if use_two_tier_parent and target_group_id in resolver.groups:
                needle = normalize_token(resolver.groups[target_group_id].canonical_name)
            first_rank_m1: Dict[str, int] = {}
            for pos_w in range(lo_w, hi_w):
                rid = idx.sorted_msgs[pos_w].room_id
                rk = idx.sorted_ranks[pos_w]
                if rid not in first_rank_m1 or rk < first_rank_m1[rid]:
                    first_rank_m1[rid] = rk
            for rid, _ in sorted(first_rank_m1.items(), key=lambda kv: kv[1]):
                if needle and needle in idx.room_name_norm[rid]:
                    candidate_rooms[rid] = idx.slice_room(rid, win_start, win_end)

        if not candidate_rooms:
            bucket = "NO_PARTICIPANT_OVERLAP" if use_participant_query else "ROOM_NAME_MISS"
            for shift in (-5, -4, 4, 5):
                if idx.has_sp_in_range(
                    trade.salesperson_id,
                    win_start + timedelta(hours=shift),
                    win_end + timedelta(hours=shift),
                ):
                    bucket = "TIMEZONE_OFFSET_SUSPECTED"
                    notes.append(f"Salesperson active at {shift:+d}h offset.")
                    break
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade.trade_id, "NONE", "UNMATCHED", bucket,
                    None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                )
            )
    else:
        raw_msgs: Sequence[ChatMessage] = all_messages  # type: ignore[assignment]
        in_window = [m for m in raw_msgs if win_start <= m.event_time_utc <= win_end]
        if not in_window:
            bucket = "WINDOW_MISS"
            for shift in (-5, -4, 4, 5):
                s_start = win_start + timedelta(hours=shift)
                s_end = win_end + timedelta(hours=shift)
                if any(s_start <= m.event_time_utc <= s_end for m in raw_msgs):
                    bucket = "TIMEZONE_OFFSET_SUSPECTED"
                    notes.append(f"Window empty; traffic appears at {shift:+d}h offset.")
                    break
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade.trade_id, "NONE", "UNMATCHED", bucket,
                    None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                )
            )

        rooms_in_window: Dict[str, List[ChatMessage]] = {}
        for m in in_window:
            rooms_in_window.setdefault(m.room_id, []).append(m)

        if use_participant_query:
            sp_rooms = [
                rid for rid, msgs in rooms_in_window.items()
                if any(m.sender_is_internal and m.sender_id == trade.salesperson_id for m in msgs)
            ]
            if not sp_rooms:
                return _PreparedTradeMatch(
                    immediate_outcome=MatchOutcome(
                        trade.trade_id, "NONE", "UNMATCHED", "SALESPERSON_MISSING",
                        None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                    )
                )
            for rid in sp_rooms:
                msgs = rooms_in_window[rid]
                has_ext_match = False
                for m in msgs:
                    if m.sender_is_internal:
                        continue
                    if use_two_tier_parent:
                        fres = resolver.resolve_bbg_firm(
                            bbg_firm_id=m.bbg_firm_id,
                            sender_firm=m.sender_firm,
                            sender_id=m.sender_id,
                            room_id=rid,
                            context=f"room:{rid}",
                        )
                        if fres.matched and fres.firm_group_id == target_group_id:
                            has_ext_match = True
                            break
                    else:
                        if normalize_token(m.sender_firm or "") == target_group_id:
                            has_ext_match = True
                            break
                if has_ext_match:
                    candidate_rooms[rid] = sorted(msgs, key=lambda x: x.event_time_utc)
        else:
            needle = target_group_id
            if use_two_tier_parent and target_group_id in resolver.groups:
                needle = normalize_token(resolver.groups[target_group_id].canonical_name)
            for rid, msgs in rooms_in_window.items():
                rname = normalize_token(msgs[0].room_name)
                if needle and needle in rname:
                    candidate_rooms[rid] = sorted(msgs, key=lambda x: x.event_time_utc)

        if not candidate_rooms:
            bucket = "NO_PARTICIPANT_OVERLAP" if use_participant_query else "ROOM_NAME_MISS"
            for shift in (-5, -4, 4, 5):
                s_msgs = [
                    m for m in raw_msgs
                    if (win_start + timedelta(hours=shift)) <= m.event_time_utc <= (win_end + timedelta(hours=shift))
                    and m.sender_is_internal and m.sender_id == trade.salesperson_id
                ]
                if s_msgs:
                    bucket = "TIMEZONE_OFFSET_SUSPECTED"
                    notes.append(f"Salesperson active at {shift:+d}h offset.")
                    break
            return _PreparedTradeMatch(
                immediate_outcome=MatchOutcome(
                    trade.trade_id, "NONE", "UNMATCHED", bucket,
                    None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
                )
            )

    # Score candidate resolution messages across shortlisted rooms
    feat_map = idx.features_by_msg_id if idx is not None else None
    all_scored: List[CandidateScore] = []
    for msgs in candidate_rooms.values():
        all_scored.extend(score_room_messages(trade, msgs, feature_map=feat_map))
    all_scored.sort(key=lambda c: (-c.score, abs(c.time_delta_seconds)))

    if not all_scored:
        return _PreparedTradeMatch(
            immediate_outcome=MatchOutcome(
                trade.trade_id, "NONE", "UNMATCHED", "NO_RESOLUTION_CUE",
                None, None, None, None, 0.0, 0, (), None, None, tuple(notes),
            )
        )

    top_pos = [c for c in all_scored if c.resolution_tag in ("POSITIVE", "MIXED")]
    top_neg = [c for c in all_scored if c.resolution_tag == "NEGATIVE"]
    top5 = tuple(all_scored[:5])

    neg_close_to_pos = (
        bool(top_neg)
        and bool(top_pos)
        and top_pos[0].score >= min_accept_score
        and abs(top_pos[0].score - top_neg[0].score) <= 0.15
    )

    # Comparative negative dominance (unless close to top_pos and reader is present to disambiguate)
    if top_neg and (
        not top_pos
        or top_pos[0].score < min_accept_score
        or (top_neg[0].score >= top_pos[0].score and not (has_reader and neg_close_to_pos))
    ):
        neg = top_neg[0]
        return _PreparedTradeMatch(
            immediate_outcome=MatchOutcome(
                trade.trade_id,
                "TIER_2_SCORED",
                "DECLINED_CONTROL",
                "DONE_AWAY_REJECTED",
                neg.room_id,
                neg.message.message_id,
                neg.message.event_time_utc,
                neg.message.body_text.strip()[:120],
                min(1.0, round(neg.score, 4)),
                0,
                top5,
                None,
                None,
                tuple(notes + ["Explicit decline / done-away rejected by code rule."]),
            )
        )

    best = top_pos[0]
    if best.score < min_accept_score:
        return _PreparedTradeMatch(
            immediate_outcome=MatchOutcome(
                trade.trade_id, "TIER_2_SCORED", "UNMATCHED", "BELOW_SCORE_THRESHOLD",
                best.room_id, None, None, None,
                min(1.0, max(0.0, round(best.score, 4))), 0,
                top5, None, None, tuple(notes),
            )
        )

    if reader_stats is not None:
        reader_stats["tier2_evaluated"] = reader_stats.get("tier2_evaluated", 0) + 1

    collisions = [
        c for c in top_pos[1:]
        if (best.score - c.score) <= collision_margin
        and (
            c.room_id != best.room_id
            or abs((c.message.event_time_utc - best.message.event_time_utc).total_seconds()) > 90
        )
    ]

    should_invoke_reader = False
    if has_reader:
        if not gate_reader_on_ambiguity:
            should_invoke_reader = True
        else:
            has_partial_cue = "partial_fill_positive_cue" in best.matched_fields
            if (
                collisions
                or best.score < reader_high_conf_threshold
                or neg_close_to_pos
                or has_partial_cue
            ):
                should_invoke_reader = True

    prep_base = _PreparedTradeMatch(
        immediate_outcome=None,
        best=best,
        collisions=tuple(collisions),
        all_scored_top5=top5,
        shortlist_msgs=(),
        notes=tuple(notes),
    )

    if not should_invoke_reader:
        return _PreparedTradeMatch(
            immediate_outcome=_finalize_reader_choice(
                trade,
                prep_base,
                None,
                deadline_seconds=deadline_seconds,
                collision_margin=collision_margin,
            )
        )

    if reader_stats is not None:
        reader_stats["reader_invoked"] = reader_stats.get("reader_invoked", 0) + 1

    room_msgs = candidate_rooms[best.room_id]
    if gate_reader_on_ambiguity:
        shortlist = build_turn_shortlist(room_msgs, [best] + collisions[:2] + top_neg[:1])
        if neg_close_to_pos and top_neg and top_neg[0].room_id != best.room_id:
            shortlist = shortlist + build_turn_shortlist(
                candidate_rooms[top_neg[0].room_id], [top_neg[0]]
            )
    else:
        shortlist = list(room_msgs)
        if neg_close_to_pos and top_neg and top_neg[0].room_id != best.room_id:
            shortlist = shortlist + list(candidate_rooms[top_neg[0].room_id])

    return _PreparedTradeMatch(
        immediate_outcome=None,
        best=best,
        collisions=tuple(collisions),
        all_scored_top5=top5,
        shortlist_msgs=tuple(shortlist),
        notes=tuple(notes),
    )


def match_trade(
    trade: TradeRecord,
    all_messages: Union[Sequence[ChatMessage], MessageCorpusIndex],
    resolver: CounterpartyResolver,
    *,
    lookback_minutes: int = 90,
    derived_update_lookback_minutes: int = 240,
    lookahead_minutes: int = 5,
    deadline_seconds: int = 900,  # 15 minutes
    collision_margin: float = 0.06,
    min_accept_score: float = 0.55,
    reader: Optional[Callable[[TradeRecord, Sequence[ChatMessage]], EvidenceChoice]] = None,
    gate_reader_on_ambiguity: bool = False,
    reader_high_conf_threshold: float = 0.85,
    use_participant_query: bool = True,
    use_two_tier_parent: bool = True,
    simulate_naive_tz_bug_hours: int = 0,
    reader_stats: Optional[Dict[str, int]] = None,
) -> MatchOutcome:
    """Match a single trade against captured chat messages (or a pre-built MessageCorpusIndex)."""
    prep = _prepare_trade_match(
        trade,
        all_messages,
        resolver,
        lookback_minutes=lookback_minutes,
        derived_update_lookback_minutes=derived_update_lookback_minutes,
        lookahead_minutes=lookahead_minutes,
        deadline_seconds=deadline_seconds,
        collision_margin=collision_margin,
        min_accept_score=min_accept_score,
        has_reader=(reader is not None),
        gate_reader_on_ambiguity=gate_reader_on_ambiguity,
        reader_high_conf_threshold=reader_high_conf_threshold,
        use_participant_query=use_participant_query,
        use_two_tier_parent=use_two_tier_parent,
        simulate_naive_tz_bug_hours=simulate_naive_tz_bug_hours,
        reader_stats=reader_stats,
    )
    if prep.immediate_outcome is not None:
        return prep.immediate_outcome
    assert reader is not None
    choice = reader(trade, prep.shortlist_msgs)
    return _finalize_reader_choice(
        trade,
        prep,
        choice,
        deadline_seconds=deadline_seconds,
        collision_margin=collision_margin,
    )


def match_trades_batch(
    trades: Sequence[TradeRecord],
    all_messages: Union[Sequence[ChatMessage], MessageCorpusIndex],
    resolver: CounterpartyResolver,
    *,
    lookback_minutes: int = 90,
    derived_update_lookback_minutes: int = 240,
    lookahead_minutes: int = 5,
    deadline_seconds: int = 900,
    collision_margin: float = 0.06,
    min_accept_score: float = 0.55,
    reader: Optional[Callable[[TradeRecord, Sequence[ChatMessage]], EvidenceChoice]] = None,
    gate_reader_on_ambiguity: bool = True,
    reader_high_conf_threshold: float = 0.85,
    max_reader_workers: int = 8,
    use_participant_query: bool = True,
    use_two_tier_parent: bool = True,
    simulate_naive_tz_bug_hours: int = 0,
    reader_stats: Optional[Dict[str, int]] = None,
) -> List[MatchOutcome]:
    """Match a batch of trades deterministically with bounded concurrent Tier-2 reader I/O.

    Phase 1 executes entity resolution, unmapped-queue capture, and causal turn scoring
    sequentially on the caller thread so `resolver.unmapped` is 100% race-free and ordered.
    Phase 2 dispatches surviving ambiguous/borderline `reader(trade, shortlist_msgs)` calls
    across a bounded `ThreadPoolExecutor` operating solely on immutable frozen inputs.
    Phase 3 verifies every returned quote verbatim and returns outcomes in exact input order.
    """
    if max_reader_workers < 1:
        raise ValueError("max_reader_workers must be >= 1.")
    if not trades:
        return []

    corpus = (
        all_messages
        if isinstance(all_messages, MessageCorpusIndex)
        else MessageCorpusIndex(all_messages)
    )

    prepared: List[_PreparedTradeMatch] = []
    pending_indices: List[int] = []
    for i, tr in enumerate(trades):
        prep = _prepare_trade_match(
            tr,
            corpus,
            resolver,
            lookback_minutes=lookback_minutes,
            derived_update_lookback_minutes=derived_update_lookback_minutes,
            lookahead_minutes=lookahead_minutes,
            deadline_seconds=deadline_seconds,
            collision_margin=collision_margin,
            min_accept_score=min_accept_score,
            has_reader=(reader is not None),
            gate_reader_on_ambiguity=gate_reader_on_ambiguity,
            reader_high_conf_threshold=reader_high_conf_threshold,
            use_participant_query=use_participant_query,
            use_two_tier_parent=use_two_tier_parent,
            simulate_naive_tz_bug_hours=simulate_naive_tz_bug_hours,
            reader_stats=reader_stats,
        )
        prepared.append(prep)
        if prep.immediate_outcome is None:
            pending_indices.append(i)

    choices_by_idx: Dict[int, EvidenceChoice] = {}
    if pending_indices and reader is not None:
        if max_reader_workers == 1 or len(pending_indices) == 1:
            for idx_t in pending_indices:
                choices_by_idx[idx_t] = reader(trades[idx_t], prepared[idx_t].shortlist_msgs)
        else:
            workers = min(max_reader_workers, len(pending_indices))

            def _invoke(idx_t: int) -> Tuple[int, EvidenceChoice]:
                return idx_t, reader(trades[idx_t], prepared[idx_t].shortlist_msgs)

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for idx_t, choice in pool.map(_invoke, pending_indices):
                    choices_by_idx[idx_t] = choice

    outcomes: List[MatchOutcome] = []
    for i, prep in enumerate(prepared):
        if prep.immediate_outcome is not None:
            outcomes.append(prep.immediate_outcome)
        else:
            outcomes.append(
                _finalize_reader_choice(
                    trades[i],
                    prep,
                    choices_by_idx[i],
                    deadline_seconds=deadline_seconds,
                    collision_margin=collision_margin,
                )
            )
    return outcomes
