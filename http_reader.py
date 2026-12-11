"""Standard-library HTTP evidence reader implementing SingleEvidenceReader.

Connects Mode 4 ambiguity-gated evidence reading to an OpenAI-compatible or JSON
model gateway using urllib.request only (zero third-party packages).

Security and reliability invariants:
  1. Enforces HTTPS for remote hosts (loopback HTTP allowed only when configured).
  2. Disables HTTP redirects so Bearer tokens and chat payloads never cross origins.
  3. Caps response byte size, enforces finite socket timeouts, and retries transient
     429/502/503/504 errors with bounded backoff.
  4. Validates strict JSON schema on responses and fails closed to NO_MATCH on
     malformed JSON or transport errors when fail_closed_on_error=True.
  5. Every returned quote is still verified word-for-word by participant_matcher.py.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from participant_matcher import ChatMessage, EvidenceChoice, TradeRecord

_VALID_VERDICTS = frozenset({"FILLED_WITH_US", "DECLINED_AWAY", "AMBIGUOUS", "NO_MATCH"})
_RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})
_CODE_FENCE_RE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL | re.IGNORECASE)
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ReaderTransportError(RuntimeError):
    """Raised on HTTP reader transport or parse failure when fail_closed_on_error=False."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP redirects so Authorization headers never follow cross-host hops."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            req.full_url, code, f"Redirects disabled for evidence reader ({code})", headers, fp
        )


def _assert_clean_header_token(name: str, value: str) -> None:
    if "\r" in name or "\n" in name or "\r" in value or "\n" in value:
        raise ValueError(f"Header contains forbidden CR/LF characters: {name!r}")


@dataclass(frozen=True, slots=True)
class HttpReaderConfig:
    """Configuration for the zero-dependency urllib.request evidence reader."""

    endpoint_url: str
    model: str = "gpt-4o-mini"
    api_key_env: str = "TOOLKIT_LLM_API_KEY"
    timeout_seconds: float = 10.0
    max_retries: int = 1
    retry_backoff_seconds: float = 0.20
    max_candidate_messages: int = 40
    max_chars_per_message: int = 400
    max_response_bytes: int = 65_536
    temperature: float = 0.0
    allow_insecure_local_http: bool = True
    fail_closed_on_error: bool = True
    extra_headers: Tuple[Tuple[str, str], ...] = ()

    def validate(self) -> None:
        parsed = urllib.parse.urlparse(self.endpoint_url or "")
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower()
        if scheme not in ("https", "http") or not host:
            raise ValueError(f"Invalid endpoint_url (expected https URL): {self.endpoint_url!r}")
        if scheme == "http":
            if not self.allow_insecure_local_http or host not in _LOCAL_HOSTS:
                raise ValueError(
                    f"Cleartext HTTP is restricted to loopback hosts {_LOCAL_HOSTS}; got {host!r}"
                )
        if not self.model or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and > 0.")
        if self.max_retries < 0 or self.max_retries > 5:
            raise ValueError("max_retries must be between 0 and 5.")
        if not math.isfinite(self.retry_backoff_seconds) or self.retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be finite and >= 0.")
        if not (1 <= self.max_candidate_messages <= 200):
            raise ValueError("max_candidate_messages must be between 1 and 200.")
        if not (32 <= self.max_chars_per_message <= 4096):
            raise ValueError("max_chars_per_message must be between 32 and 4096.")
        if not (512 <= self.max_response_bytes <= 1_048_576):
            raise ValueError("max_response_bytes must be between 512 and 1048576.")
        if not math.isfinite(self.temperature) or not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0.")
        for h_k, h_v in self.extra_headers:
            if not h_k or not h_k.strip():
                raise ValueError("Header name cannot be empty.")
            _assert_clean_header_token(h_k, h_v)


def build_evidence_prompt_messages(
    trade: TradeRecord,
    candidate_messages: Sequence[ChatMessage],
    *,
    max_candidate_messages: int = 40,
    max_chars_per_message: int = 400,
) -> List[Dict[str, str]]:
    """Build deterministic system and user messages for single-slot chat evidence reading."""
    sliced = list(candidate_messages)[-max_candidate_messages:]
    msg_rows = [
        {
            "message_id": m.message_id,
            "room_id": m.room_id,
            "event_time_utc": m.event_time_utc.isoformat(),
            "sender_role": "DEALER_INTERNAL" if m.sender_is_internal else "CLIENT_EXTERNAL",
            "body_text": (m.body_text or "")[:max_chars_per_message],
        }
        for m in sliced
    ]
    user_payload = {
        "trade": {
            "trade_id": trade.trade_id,
            "instrument": trade.instrument,
            "side": trade.side,
            "notional": trade.notional,
            "rate": trade.rate,
            "reported_exec_utc": trade.reported_exec_utc.isoformat(),
            "derivation_method": trade.derivation_method,
        },
        "candidate_messages": msg_rows,
    }
    system_prompt = (
        "You are a deterministic post-trade chat evidence reader. "
        "Return ONLY a JSON object with keys: "
        "verdict ('FILLED_WITH_US' | 'DECLINED_AWAY' | 'AMBIGUOUS' | 'NO_MATCH'), "
        "message_id (exact message_id from candidate_messages or null), "
        "verbatim_quote (exact contiguous substring copied from that message's body_text or null), "
        "confidence (number between 0.0 and 1.0), "
        "stated_time_text (optional string or null), "
        "and reason (brief string). "
        "Never invent or paraphrase verbatim_quote."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, separators=(",", ":"))},
    ]


def parse_evidence_choice_payload(raw_payload: Any) -> EvidenceChoice:
    """Parse and validate an EvidenceChoice from OpenAI chat-completions or direct JSON."""
    if isinstance(raw_payload, (bytes, bytearray)):
        obj = json.loads(raw_payload.decode("utf-8"))
    elif isinstance(raw_payload, str):
        obj = json.loads(raw_payload)
    elif isinstance(raw_payload, dict):
        obj = raw_payload
    else:
        raise ValueError("Unsupported response payload type.")

    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON response must be an object.")

    # Unwrap OpenAI-compatible choices[0].message.content envelope if present.
    if "choices" in obj and isinstance(obj["choices"], list):
        if not obj["choices"]:
            raise ValueError("Empty choices list in model response.")
        first = obj["choices"][0]
        if not isinstance(first, dict):
            raise ValueError("Malformed choice entry in model response.")
        message = first.get("message")
        content = message.get("content") if isinstance(message, dict) else first.get("text")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Missing message content string in model response.")
        stripped = content.strip()
        fence_m = _CODE_FENCE_RE.match(stripped)
        if fence_m:
            stripped = fence_m.group(1).strip()
        inner = json.loads(stripped)
        if not isinstance(inner, dict):
            raise ValueError("Model message content did not decode to a JSON object.")
        obj = inner

    verdict_raw = obj.get("verdict")
    verdict = verdict_raw.strip().upper() if isinstance(verdict_raw, str) else ""
    if verdict not in _VALID_VERDICTS:
        raise ValueError(f"Invalid verdict in reader response: {verdict_raw!r}")

    raw_conf = obj.get("confidence", 0.0)
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        raise ValueError(f"Invalid confidence type in reader response: {raw_conf!r}")
    conf_f = float(raw_conf)
    if not math.isfinite(conf_f):
        raise ValueError("Non-finite confidence in reader response.")
    confidence = min(1.0, max(0.0, round(conf_f, 4)))

    raw_mid = obj.get("message_id")
    message_id = str(raw_mid).strip() if isinstance(raw_mid, str) and raw_mid.strip() else None

    raw_quote = obj.get("verbatim_quote")
    verbatim_quote = str(raw_quote) if isinstance(raw_quote, str) and raw_quote.strip() else None

    raw_st = obj.get("stated_time_text")
    stated_time = str(raw_st).strip() if isinstance(raw_st, str) and raw_st.strip() else None

    raw_reason = obj.get("reason")
    reason = str(raw_reason).strip()[:240] if isinstance(raw_reason, str) else ""

    return EvidenceChoice(
        verdict=verdict,
        message_id=message_id,
        verbatim_quote=verbatim_quote,
        confidence=confidence,
        stated_time_text=stated_time,
        reason=reason,
    )


class HttpEvidenceReader:
    """Thread-safe SingleEvidenceReader adapter over standard-library urllib.request."""

    def __init__(
        self,
        config: HttpReaderConfig,
        *,
        ssl_context: Optional[ssl.SSLContext] = None,
    ) -> None:
        config.validate()
        self.config = config
        ctx = ssl_context if ssl_context is not None else ssl.create_default_context()
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPHandler(),
            urllib.request.HTTPSHandler(context=ctx),
            _NoRedirectHandler(),
        )

    def __call__(
        self,
        trade: TradeRecord,
        candidate_messages: Sequence[ChatMessage],
    ) -> EvidenceChoice:
        return self.select_evidence(trade, candidate_messages)

    def select_evidence(
        self,
        trade: TradeRecord,
        candidate_messages: Sequence[ChatMessage],
    ) -> EvidenceChoice:
        if not candidate_messages:
            return EvidenceChoice("NO_MATCH", None, None, 0.0, reason="empty_candidates")

        cfg = self.config
        request_obj = {
            "model": cfg.model,
            "temperature": cfg.temperature,
            "response_format": {"type": "json_object"},
            "messages": build_evidence_prompt_messages(
                trade,
                candidate_messages,
                max_candidate_messages=cfg.max_candidate_messages,
                max_chars_per_message=cfg.max_chars_per_message,
            ),
        }
        body_bytes = json.dumps(request_obj, separators=(",", ":")).encode("utf-8")

        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if cfg.api_key_env:
            token = os.environ.get(cfg.api_key_env, "").strip()
            if token:
                _assert_clean_header_token("Authorization", token)
                headers["Authorization"] = f"Bearer {token}"
        for h_k, h_v in cfg.extra_headers:
            headers[h_k] = h_v

        last_err: Optional[Exception] = None
        attempts = cfg.max_retries + 1
        for attempt in range(attempts):
            req = urllib.request.Request(
                cfg.endpoint_url,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with self._opener.open(req, timeout=cfg.timeout_seconds) as resp:
                    raw_bytes = resp.read(cfg.max_response_bytes + 1)
                if len(raw_bytes) > cfg.max_response_bytes:
                    raise ValueError(
                        f"Reader HTTP response exceeded {cfg.max_response_bytes} byte cap."
                    )
                return parse_evidence_choice_payload(raw_bytes)
            except urllib.error.HTTPError as exc:
                try:
                    exc.close()
                except Exception:
                    pass
                last_err = exc
                if exc.code in _RETRYABLE_HTTP_CODES and attempt + 1 < attempts:
                    time.sleep(cfg.retry_backoff_seconds * (2 ** attempt))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                last_err = exc
                if attempt + 1 < attempts:
                    time.sleep(cfg.retry_backoff_seconds * (2 ** attempt))
                    continue
                break
            except (ValueError, KeyError, TypeError) as exc:
                last_err = exc
                break

        err_msg = f"{type(last_err).__name__}: {last_err}" if last_err else "unknown_reader_error"
        if cfg.fail_closed_on_error:
            return EvidenceChoice(
                verdict="NO_MATCH",
                message_id=None,
                verbatim_quote=None,
                confidence=0.0,
                reason=f"reader_error ({err_msg[:180]})",
            )
        raise ReaderTransportError(err_msg) from last_err
