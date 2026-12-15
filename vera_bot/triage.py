"""Trigger gating, consent compliance, simulated-time filtering, and prioritization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .facts_synthesizer import resolve_customer_recipient
from .models import parse_iso_dt
from .store import StateStore


@dataclass
class CandidateTrigger:
    trigger_id: str
    trigger: dict[str, Any]
    merchant: dict[str, Any]
    category: dict[str, Any]
    customer: dict[str, Any] | None
    priority_score: float


def _count_trailing_no_replies(merchant: dict[str, Any]) -> int:
    history = merchant.get("conversation_history") or []
    streak = 0
    for item in reversed(history):
        if item.get("from") == "vera" and item.get("engagement") == "merchant_no_reply":
            streak += 1
        elif item.get("from") == "merchant":
            break
    return streak


def triage_triggers(
    store: StateStore,
    available_triggers: list[str],
    now_iso: str,
    max_actions: int = 20,
) -> tuple[list[CandidateTrigger], list[tuple[str, str]]]:
    """Filter and prioritize eligible triggers for /v1/tick.

    Returns (selected_candidates, skipped_log[(trigger_id, reason)]).
    """
    now_dt = parse_iso_dt(now_iso) or datetime(2026, 4, 26, 10, 30, tzinfo=timezone.utc)
    candidates: list[CandidateTrigger] = []
    skipped: list[tuple[str, str]] = []
    seen_trigger_ids: set[str] = set()

    for tid in available_triggers:
        if tid in seen_trigger_ids:
            continue
        seen_trigger_ids.add(tid)

        trg_rec = store.get_context_record("trigger", tid)
        trg = trg_rec.payload if trg_rec else None
        if not trg:
            skipped.append((tid, "trigger_not_found"))
            continue

        if str(trg.get("status") or "").lower() in ("cancelled", "canceled", "expired", "suppressed", "done", "completed") or trg.get("disabled") is True:
            skipped.append((tid, "trigger_inactive_or_cancelled"))
            continue

        # Simulated-time expiry check (ignore pre-delivery historical fixture dates stamped with wall-clock utcnow)
        exp_dt = parse_iso_dt(trg.get("expires_at"))
        deliv_dt = parse_iso_dt(trg_rec.delivered_at if trg_rec else None)
        if exp_dt and exp_dt <= now_dt and not (deliv_dt and exp_dt < deliv_dt):
            skipped.append((tid, "trigger_expired"))
            continue

        # Trigger-level suppression dedup
        supp_key = str(trg.get("suppression_key") or "")
        if supp_key and store.is_suppression_active(supp_key, now_dt=now_dt):
            skipped.append((tid, "suppression_key_already_fired"))
            continue

        merchant_id = str(trg.get("merchant_id") or "")
        if not merchant_id:
            skipped.append((tid, "missing_merchant_id"))
            continue

        merchant = store.get_context("merchant", merchant_id)
        if not merchant:
            skipped.append((tid, "merchant_not_found"))
            continue

        cat_slug = str(merchant.get("category_slug") or "")
        category = store.get_context("category", cat_slug)
        if not category:
            skipped.append((tid, "category_not_found"))
            continue

        # Merchant opt-out / hostility suppression check
        ms = store.get_or_create_merchant_state(merchant_id)
        if ms.suppressed_until:
            supp_until = parse_iso_dt(ms.suppressed_until)
            if supp_until and supp_until > now_dt:
                skipped.append((tid, "merchant_opted_out"))
                continue

        # Customer scope resolution + consent / reachability gating
        customer_id = trg.get("customer_id")
        is_customer_scope = trg.get("scope") == "customer" or customer_id is not None
        customer: dict[str, Any] | None = None
        if is_customer_scope:
            if not customer_id:
                skipped.append((tid, "missing_customer_id"))
                continue
            customer = store.get_context("customer", str(customer_id))
            if not customer:
                skipped.append((tid, "customer_not_found"))
                continue
            rec_info = resolve_customer_recipient(customer)
            if not rec_info["contactable"]:
                skipped.append((tid, "customer_not_opted_in_or_no_channel"))
                continue

        # Check existing conversation for this trigger
        existing_conv = store.find_active_conversation_for_trigger(merchant_id, tid, customer_id)
        if existing_conv:
            if existing_conv.status in ("active", "ended"):
                skipped.append((tid, f"conversation_already_{existing_conv.status}"))
                continue
            if existing_conv.status == "waiting" and existing_conv.wait_until:
                wait_dt = parse_iso_dt(existing_conv.wait_until)
                if wait_dt and wait_dt > now_dt:
                    skipped.append((tid, "conversation_in_wait_backoff"))
                    continue

        # Restraint guard for heavily non-responsive merchants on low-urgency non-winback nudges
        urgency = int(trg.get("urgency") or 2)
        kind = str(trg.get("kind") or "")
        no_reply_streak = _count_trailing_no_replies(merchant)
        if (
            not is_customer_scope
            and no_reply_streak >= 3
            and urgency <= 1
            and kind not in ("curious_ask_due", "winback_eligible", "active_planning_intent")
        ):
            skipped.append((tid, "restraint_merchant_no_reply_fatigue"))
            continue

        # Priority score for tick ranking (capped at max_actions)
        priority = urgency * 10.0
        if kind in ("supply_alert", "regulation_change", "active_planning_intent"):
            priority += 15.0
        if is_customer_scope:
            priority += 3.0
        if trg.get("source") == "external":
            priority += 1.5
        # Slight boost if category has fresh Phase 3 digest updates or merchant has perf shift
        cat_rec = store.get_context_record("category", cat_slug)
        if cat_rec and cat_rec.new_digest_ids:
            priority += 4.0

        candidates.append(
            CandidateTrigger(
                trigger_id=tid,
                trigger=trg,
                merchant=merchant,
                category=category,
                customer=customer,
                priority_score=priority,
            )
        )

    # Sort descending by priority, deterministically breaking ties by trigger_id
    candidates.sort(key=lambda c: (-c.priority_score, c.trigger_id))

    # Enforce at most 1 action per (merchant_id, customer_id, trigger_id) and cap at max_actions
    selected: list[CandidateTrigger] = []
    seen_targets: set[tuple[str, str | None, str]] = set()
    for cand in candidates:
        target_key = (cand.merchant["merchant_id"], cand.trigger.get("customer_id"), cand.trigger_id)
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        selected.append(cand)
        if len(selected) >= max_actions:
            break

    return selected, skipped
