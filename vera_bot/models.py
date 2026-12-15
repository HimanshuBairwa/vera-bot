"""API schemas, time helpers, and defensive context normalizers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
VALID_CTAS = {
    "binary_yes_no",
    "binary_confirm_cancel",
    "open_ended",
    "multi_choice_slot",
    "none",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso_dt(value: str | None) -> datetime | None:
    """Parse ISO-8601 strings (with Z, offsets, or date-only) into UTC datetimes."""
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def normalize_category_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Harmonize category payload variations across briefs and datasets."""
    data = dict(payload)
    voice = dict(data.get("voice") or {})
    if "vocab_taboo" not in voice and "taboos" in voice:
        voice["vocab_taboo"] = voice["taboos"]
    elif "taboos" not in voice and "vocab_taboo" in voice:
        voice["taboos"] = voice["vocab_taboo"]
    voice.setdefault("vocab_taboo", [])
    voice.setdefault("vocab_allowed", [])
    voice.setdefault("tone_examples", [])
    voice.setdefault("salutation_examples", [])
    data["voice"] = voice
    data.setdefault("offer_catalog", [])
    data.setdefault("peer_stats", {})
    data.setdefault("digest", [])
    data.setdefault("patient_content_library", [])
    data.setdefault("seasonal_beats", [])
    data.setdefault("trend_signals", [])
    return data


def normalize_trigger_payload(payload: dict[str, Any], context_id: str | None = None) -> dict[str, Any]:
    """Harmonize trigger payload variations (top-level vs nested merchant_id/customer_id)."""
    data = dict(payload)
    inner = data.get("payload")
    if not isinstance(inner, dict):
        inner = {}
    data["payload"] = inner

    if "id" not in data and context_id:
        data["id"] = context_id
    if not data.get("merchant_id") and inner.get("merchant_id"):
        data["merchant_id"] = inner["merchant_id"]
    if data.get("customer_id") is None and inner.get("customer_id"):
        data["customer_id"] = inner["customer_id"]
    if not data.get("scope"):
        data["scope"] = "customer" if data.get("customer_id") else "merchant"
    data.setdefault("urgency", 2)
    data.setdefault("suppression_key", f"{data.get('kind', 'trigger')}:{data.get('merchant_id', 'unknown')}:{data.get('id', '')}")
    return data


class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str | None = None


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class TickAction(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: str | None = None
    send_as: Literal["vera", "merchant_on_behalf"]
    trigger_id: str
    template_name: str
    template_params: list[str]
    body: str
    cta: str
    suppression_key: str
    rationale: str


class TickResponse(BaseModel):
    actions: list[TickAction] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str = "merchant"
    message: str
    received_at: str | None = None
    turn_number: int = 1


class ReplyResponse(BaseModel):
    action: Literal["send", "wait", "end"]
    body: str | None = None
    cta: str | None = None
    wait_seconds: int | None = None
    rationale: str
