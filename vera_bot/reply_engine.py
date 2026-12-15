"""Stateful Multi-Turn Reply Engine — Auto-reply, Opt-out, Intent Transition, Curveball & Context Adaptation."""

from __future__ import annotations

import difflib
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from .composer import _format_salutation, compose_deterministic
from .facts_synthesizer import VerifiedFactsLedger, build_facts_ledger
from .guardrails import (
    QUALIFYING_PHRASES,
    audit_message,
    sanitize_body,
    _is_similar_body,
)
from .llm_client import AsyncLLMClient
from .models import ReplyRequest, ReplyResponse, parse_iso_dt, utc_now_iso
from .strategies import select_strategy
from .store import ConversationState, MerchantState, StateStore

AUTO_REPLY_PHRASES = [
    "thank you for contacting",
    "thanks for contacting",
    "thanks for reaching out",
    "thank you for reaching out",
    "our team will respond",
    "will respond shortly",
    "will get back to you",
    "automated assistant",
    "automated reply",
    "auto-reply",
    "auto reply",
    "away right now",
    "out of office",
    "currently unavailable",
    "aapki jaankari ke liye",
    "hamari team tak",
    "main ek automated",
    "we will revert shortly",
    "representative will connect",
]

HARD_OPT_OUT_PHRASES = [
    "stop messaging",
    "stop sending",
    "stop texting",
    "stop whatsapp",
    "unsubscribe",
    "opt out",
    "opt-out",
    "remove me",
    "remove my number",
    "take me off",
    "delete my number",
    "don't message",
    "dont message",
    "do not message",
    "don't contact",
    "do not contact",
    "don't whatsapp",
    "do not whatsapp",
    "leave me alone",
    "useless spam",
    "this is spam",
    "stop this spam",
    "band karo",
    "mat bhejo",
    "bakwas",
    "wrong number",
    "galat number",
    "no thanks, stop",
]

SOFT_DECLINE_PHRASES = [
    "not interested",
    "no thanks",
    "nahi chahiye",
    "pass on this",
    "skip this",
]

PIVOT_CUE_PATTERNS = [
    r"\?",
    r"\b(maybe|instead|rather|what about|how about|interested in|focus on|prefer|try )\b",
]

HOSTILE_INSULT_PHRASES = [
    "useless",
    "bothering me",
    "waste of time",
    "annoying",
    "irritating",
    "scam",
    "fraud",
]

COMMITMENT_PATTERNS = [
    r"\blet'?s do it\b",
    r"\blets do it\b",
    r"\bwhat'?s next\b",
    r"\bwhats next\b",
    r"\bgo ahead\b",
    r"\byes please\b",
    r"\byes send\b",
    r"\byes draft\b",
    r"\bok please\b",
    r"\bi want to join\b",
    r"\bmujhe.*jud",
    r"\bconfirm\b",
    r"\bkar do\b",
    r"\bbhejo\b",
    r"\bhaan\b",
    r"\bsounds good\b",
    r"\bproceed\b",
    r"\bsign me up\b",
    r"\bstart it\b",
    r"^yes[!.]*$",
    r"^ok[!.]*$",
    r"^1$",
    r"^2$",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\b",
    r"\bincome tax\b",
    r"\btax filing\b",
    r"\bitr\b",
    r"\baccounting\b",
    r"\bpersonal loan\b",
    r"\bmutual fund\b",
    r"\bstock market\b",
    r"\bcricket score\b",
    r"\bflight ticket\b",
    r"\bweather forecast\b",
    r"\bfile my\b",
]

WAIT_PATTERNS = [
    r"\b(?:i'?m|am|currently|a bit)\s+busy\b",
    r"\bbusy\s+(?:right\s+now|at\s+the\s+moment|now|today)\b",
    r"\bin\s+(?:a\s+)?(?:surgery|ot|opd|session|class|meeting|consult|consultation)\b",
    r"\bwith\s+(?:a\s+)?(?:patient|patients|client|clients|customer|customers)\b",
    r"\b(?:call|ping|text|msg|message|reach\s+out|connect|catch\s+up)\s+(?:me\s+)?(?:later|after|in\s+the\s+evening|evening|tonight|tomorrow|next\s+week)\b",
    r"\b(?:not\s+right\s+now|abhi\s+busy|abhi\s+nahi|baad\s+mein|shaam\s+ko)\b",
    r"\btomorrow\b",
    r"\bnext week\b",
]

HINDI_CUES = {
    "hai", "hain", "haan", "nahi", "karo", "bhejo", "theek", "chalega",
    "aap", "apke", "mujhe", "chahiye", "kyun", "kya", "shukriya", "baad",
    "abhi", "kar", "do", "ji", "bhai", "band", "mat", "judna", "batao",
}

REPLY_SYSTEM_PROMPT = """You are Vera 2.0 (or writing AS the merchant when send_as="merchant_on_behalf") in an active WhatsApp conversation.

RULES:
1. ZERO URLs (no http/https/www).
2. ZERO INTERNAL JARGON (no snake_case signals like ctr_below_peer_median, lapsed_soft).
3. ZERO FABRICATION: use only facts from Verified Facts Ledger & Conversation History.
4. MATCH THE LATEST USER MESSAGE LANGUAGE: if they wrote in Hindi/Hinglish, reply naturally in hi-en mix.
5. NO REPETITION: never repeat any body already in `avoid_bodies`.
6. INTENT-TRANSITION MODE: If `commitment_detected=true`, DO NOT ask qualifying questions or ask permission to draft (NEVER use "would you", "do you", "can you tell", "what if", "how about", "should I draft"). Immediately deliver the concrete next-step execution AND a ready-to-use draft inline, ending with a crisp CONFIRM CTA.
7. OUT-OF-SCOPE MODE: If `off_topic_detected=true`, decline the unrelated topic politely in 1 sentence ("I'll leave that to your CA / specialist...") and bridge smoothly back to their business growth.
8. CONCISE: 180-480 chars, 1 clear CTA in the final sentence.

Respond ONLY in valid JSON:
{
  "action": "send",
  "body": "<reply text>",
  "cta": "<binary_yes_no | binary_confirm_cancel | open_ended | multi_choice_slot | none>",
  "rationale": "<1 concise sentence explaining conversational move and grounding>"
}"""


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def _detect_auto_reply(message: str, conv: ConversationState, ms: MerchantState) -> bool:
    low = message.lower()
    norm = _normalize(message)
    if any(phrase in low for phrase in AUTO_REPLY_PHRASES):
        return True

    # Only match exact/fuzzy repeats for long canned multi-word messages (never short human "Yes"/"Ok"/"1")
    if len(norm) < 18:
        return False

    prior_merchant_msgs = [t["body"] for t in conv.turns if t.get("from") not in ("vera", "merchant_on_behalf", "bot")]
    for old in prior_merchant_msgs:
        old_norm = _normalize(old)
        if len(old_norm) >= 18 and (old_norm == norm or difflib.SequenceMatcher(None, old_norm, norm).ratio() >= 0.90):
            return True

    if ms.last_auto_reply_norm and len(ms.last_auto_reply_norm) >= 18 and (
        ms.last_auto_reply_norm == norm
        or difflib.SequenceMatcher(None, ms.last_auto_reply_norm, norm).ratio() >= 0.90
    ):
        return True

    return False


def _detect_opt_out(message: str) -> bool:
    low = message.lower()
    return any(p in low for p in HARD_OPT_OUT_PHRASES)


def _detect_soft_decline_without_pivot(message: str) -> bool:
    low = message.lower()
    if not any(p in low for p in SOFT_DECLINE_PHRASES):
        return False
    return not any(re.search(p, low) for p in PIVOT_CUE_PATTERNS)


def _detect_mild_frustration(message: str) -> bool:
    low = message.lower()
    return any(h in low for h in HOSTILE_INSULT_PHRASES) and not _detect_opt_out(message)


def _detect_off_topic(message: str) -> bool:
    low = message.lower()
    return any(re.search(p, low) for p in OFF_TOPIC_PATTERNS)


def _detect_commitment(message: str) -> bool:
    low = message.lower().strip()
    return any(re.search(p, low) for p in COMMITMENT_PATTERNS)


def _detect_wait_request(message: str) -> int | None:
    low = message.lower()
    if not any(re.search(p, low) for p in WAIT_PATTERNS):
        return None
    if "tomorrow" in low or "next week" in low or "kal" in low:
        return 86400
    if "evening" in low or "tonight" in low or "shaam" in low or "after " in low:
        return 14400
    return 7200


def _detect_turn_language(message: str, fallback_lang: str) -> str:
    tokens = set(re.findall(r"[a-z]+", message.lower()))
    if len(tokens & HINDI_CUES) >= 2 or re.search(r"[\u0900-\u097F]", message):
        return "hi-en mix"
    return fallback_lang


def _resolve_contexts_for_reply(
    store: StateStore, req: ReplyRequest, conv: ConversationState | None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None, list[str], dict[str, Any] | None]:
    merchant_id = req.merchant_id or (conv.merchant_id if conv else "")
    customer_id = req.customer_id if req.customer_id is not None else (conv.customer_id if conv else None)

    merchant = store.get_context("merchant", merchant_id) if merchant_id else None
    if not merchant:
        merchant = {
            "merchant_id": merchant_id or "unknown_merchant",
            "category_slug": "restaurants",
            "identity": {"name": "your business", "city": "", "locality": "", "languages": ["en"], "verified": True},
            "subscription": {"status": "active", "plan": "Pro"},
            "performance": {},
            "offers": [],
            "customer_aggregate": {},
            "signals": [],
        }

    cat_slug = str(merchant.get("category_slug") or "restaurants")
    cat_rec = store.get_context_record("category", cat_slug)
    category = cat_rec.payload if cat_rec else {
        "slug": cat_slug,
        "display_name": cat_slug.title(),
        "voice": {"tone": "warm_practical", "vocab_allowed": [], "vocab_taboo": []},
        "offer_catalog": [],
        "peer_stats": {},
        "digest": [],
        "seasonal_beats": [],
        "trend_signals": [],
    }
    new_digest_ids = cat_rec.new_digest_ids if cat_rec else []

    m_rec = store.get_context_record("merchant", merchant_id) if merchant_id else None
    prev_perf = m_rec.previous_performance if m_rec else None

    trigger_id = conv.trigger_id if conv else None
    trigger = store.get_context("trigger", trigger_id) if trigger_id else None
    if not trigger:
        trigger = {
            "id": trigger_id or f"reply_{req.conversation_id}",
            "scope": "customer" if (customer_id or req.from_role == "customer") else "merchant",
            "kind": (conv.trigger_kind if conv and conv.trigger_kind else "active_planning_intent"),
            "source": "internal",
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "payload": {"placeholder": True},
            "urgency": 3,
        }

    customer = store.get_context("customer", customer_id) if customer_id else None
    return category, merchant, trigger, customer, new_digest_ids, prev_perf


def _build_execution_reply(
    ledger: VerifiedFactsLedger,
    conv: ConversationState,
    user_msg: str,
    turn_lang: str,
) -> tuple[str, str, str]:
    """Deterministic action-mode response (ZERO qualifying phrases, concrete artifact)."""
    sal = _format_salutation(ledger)
    biz = ledger.business_name
    loc = ledger.locality or ledger.city
    active_offer = ledger.active_offers[0] if ledger.active_offers else None
    suggested = ledger.suggested_catalog_offers[0] if ledger.suggested_catalog_offers else None
    digest = ledger.matched_digest_item
    is_hi = turn_lang.lower().startswith("hi")

    if ledger.send_as == "merchant_on_behalf":
        cust_name = ledger.recipient_info.get("address_name") or "there"
        msg_trim = user_msg.strip()
        if msg_trim in ("1", "2") and ledger.trigger_payload.get("available_slots"):
            idx = int(msg_trim) - 1
            slots = ledger.trigger_payload["available_slots"]
            chosen = slots[idx]["label"] if idx < len(slots) else "your chosen slot"
            body = (
                f"Done {cust_name}! Reserved {chosen} at {biz}"
                + (f" ({loc})" if loc else "")
                + (f" with {active_offer}" if active_offer else "")
                + ". We'll send a reminder the morning of your visit."
            )
            return body, "none", f"Confirmed slot choice ({chosen}) immediately for {cust_name}."

        body = (
            f"Confirmed, {cust_name}! Your request with {biz}"
            + (f" ({loc})" if loc else "")
            + " is locked in. We're proceeding with the next step and will message you right before your schedule."
        )
        return body, "none", "Confirmed customer booking/dispatch request in merchant voice."

    # Merchant-facing execution mode
    low_msg = user_msg.lower().strip()
    if conv.last_cta == "binary_confirm_cancel" and re.search(r"\b(confirm|confirmed|looks good|publish|done|send it)\b", low_msg):
        body = (
            f"Done {sal} — confirmed and queued for {biz}! "
            + ("Sending the WhatsApp draft and scheduling the Google update now." if not is_hi else "Draft schedule ho gaya hai, live hone par update bhej dungi.")
        )
        conv.status = "ended"
        return body, "none", "Finalized execution cleanly after explicit merchant CONFIRM without looping."

    if "abstract" in low_msg or ("digest" in (conv.trigger_kind or "") and digest):
        d_title = digest.get("title", "the clinical update") if digest else "the update"
        d_src = digest.get("source", "") if digest else ""
        d_sum = digest.get("summary", "") if digest else ""
        p_content = ledger.matched_patient_content
        draft_note = (
            p_content["body"][:180]
            if p_content
            else f"{biz}: Routine preventive care helps catch issues early — message us to reserve your check-up slot this week."
        )
        body = (
            f"Sending the summary now ({d_src}): {d_title}. {d_sum}\n\n"
            f"Here is your ready 2-line patient WhatsApp draft:\n\"{draft_note}\"\n\n"
            f"Reply CONFIRM to schedule this as a Google post for {biz} tomorrow 10am."
        )
        return body, "binary_confirm_cancel", "Delivered abstract + matched patient-ed draft immediately upon commitment; single CONFIRM next step."

    if "join" in low_msg or "jud" in low_msg:
        offer_line = active_offer or suggested or "your signature entry service offer"
        body = (
            f"Great — let's get {biz} live on magicpin right away! "
            f"Here is your onboarding step 1 ready to go: we'll activate your listing in {loc} "
            f"and feature \"{offer_line}\" to drive local calls.\n\n"
            f"Reply CONFIRM to lock in your profile setup and go live."
        )
        return body, "binary_confirm_cancel", "Detected explicit join intent; switched immediately from pitch to onboarding action."

    # General commitment on cold-start or active thread
    offer_line = active_offer or suggested or "a targeted local offer"
    if digest and ledger.category_slug == "dentists":
        draft_text = f"\"{digest.get('title')} ({digest.get('source')}) — book a quick preventive check at {biz}, {loc}.\""
    elif active_offer:
        draft_text = f"\"{biz} ({loc}): {active_offer} — book your slot directly on WhatsApp or visit us this week.\""
    else:
        draft_text = f"\"{biz} ({loc}): Now featuring {offer_line} — drop by or message us to book.\""

    if is_hi:
        body = (
            f"Done {sal}! {biz} ke liye draft ready hai:\n{draft_text}\n\n"
            f"Next step: publish karne ke liye CONFIRM reply karein ya koi edit batayein."
        )
    else:
        body = (
            f"Done {sal} — here is your ready draft for {biz} ({loc}):\n{draft_text}\n\n"
            f"Next step: reply CONFIRM to publish this on your Google profile and customer broadcast, or tell me any edit."
        )
    return body, "binary_confirm_cancel", "Merchant committed; immediately produced concrete grounded draft in execution mode with zero qualifying questions."


def _build_off_topic_reply(ledger: VerifiedFactsLedger, conv: ConversationState, user_msg: str, turn_lang: str) -> tuple[str, str, str]:
    sal = _format_salutation(ledger)
    biz = ledger.business_name
    low = user_msg.lower()
    topic = "GST or tax filing" if ("gst" in low or "tax" in low or "itr" in low) else "that outside request"
    active_offer = ledger.active_offers[0] if ledger.active_offers else (ledger.suggested_catalog_offers[0] if ledger.suggested_catalog_offers else "your Google profile")
    digest = ledger.matched_digest_item
    is_hi = turn_lang.lower().startswith("hi")

    if conv.trigger_kind == "research_digest" and digest:
        bridge = f"Coming back to the {digest.get('source', 'digest')} item — want the short summary or the patient WhatsApp draft first?"
    else:
        bridge = f"Focusing back on {biz} — want me to draft a fresh Google post around \"{active_offer}\" today?"

    if is_hi:
        body = f"{sal}, {topic} main handle nahi kar paungi — woh aapke CA ke liye best rahega. {bridge}"
    else:
        body = f"{sal}, I'll have to leave {topic} to your CA or specialist — I only help with {biz}'s Google profile, campaigns, and customer follow-ups. {bridge}"
    return body, "open_ended", "Politely set honest scope boundary on out-of-scope curveball and redirected back to business growth."


def _build_deterministic_general_reply(
    ledger: VerifiedFactsLedger, conv: ConversationState, user_msg: str, turn_lang: str
) -> tuple[str, str, str]:
    sal = _format_salutation(ledger)
    biz = ledger.business_name
    loc = ledger.locality or ledger.city
    perf = ledger.performance
    is_hi = turn_lang.lower().startswith("hi")
    low = user_msg.lower()

    if ledger.send_as == "merchant_on_behalf":
        cust_name = ledger.recipient_info.get("address_name") or "there"
        if re.search(r"\b(am|pm|morning|evening|afternoon|saturday|sunday|mon|tue|wed|thu|fri|tomorrow)\b", low):
            body = (
                f"Got it {cust_name}! We've noted your requested timing ({user_msg.strip()[:40]}) at {biz}"
                + (f" ({loc})" if loc else "")
                + ". Reply CONFIRM to lock it in, or let us know if you need another window."
            )
            return body, "binary_confirm_cancel", "Acknowledged customer's requested appointment timing as merchant."

    # Edit / customize / shorten / language tweak requests
    if re.search(r"\b(shorter|short|make it|tweak|change|hindi|hinglish|english|modify)\b", low):
        active_offer = ledger.active_offers[0] if ledger.active_offers else (ledger.suggested_catalog_offers[0] if ledger.suggested_catalog_offers else "routine check-in")
        if "hindi" in low or "hinglish" in low or is_hi:
            body = (
                f"Updated short Hinglish draft for {biz} ({loc}):\n"
                f"\"{biz} par {active_offer} ab available hai — slot book karne ke liye YES reply karein.\"\n\n"
                f"Publish karne ke liye CONFIRM reply karein."
            )
        else:
            body = (
                f"Tightened 1-line version for {biz} ({loc}):\n"
                f"\"{biz}: {active_offer} — book your slot right here on WhatsApp.\"\n\n"
                f"Reply CONFIRM to publish, or tell me any further edit."
            )
        return body, "binary_confirm_cancel", "Adapted previous draft immediately per merchant's length/language edit request."

    # Topic pivot ("not interested in X, maybe Y?")
    if any(p in low for p in SOFT_DECLINE_PHRASES) and any(re.search(p, low) for p in PIVOT_CUE_PATTERNS):
        matched_cat_offer = next((o for o in ledger.active_offers + ledger.suggested_catalog_offers if any(tok in low for tok in re.findall(r"[a-z]{4,}", o.lower()))), None)
        pivot_focus = matched_cat_offer or (ledger.suggested_catalog_offers[0] if ledger.suggested_catalog_offers else "your focused service offer")
        body = (
            f"Fair enough, {sal} — dropping that angle right away. For {biz} ({loc}), let's pivot straight to "
            f"\"{pivot_focus}\" instead. Reply CONFIRM if you want me to draft the GBP + customer post around it."
        )
        return body, "binary_confirm_cancel", "Honored topic decline and immediately pivoted to merchant's requested alternative."

    # Skepticism / time / cost objection
    if any(w in low for w in ("no time", "too busy", "expensive", "costly", "don't read", "doesnt work", "doesn't work", "already")):
        cmp_bit = ledger.peer_comparisons[0] if ledger.peer_comparisons else f"{perf.get('views', 0)} monthly views"
        body = (
            f"Completely fair, {sal} — zero homework needed on your side. With {biz} at {cmp_bit}, "
            f"even a 2-line post takes 30 seconds on your end (I draft everything). Want to try just 1 test post this week?"
        )
        return body, "binary_yes_no", "Handled merchant objection empathetically with zero-effort framing and grounded stat."

    # Check if merchant asked for numbers / why / how
    if any(w in low for w in ("price", "cost", "how much", "kitna", "fee", "charge")):
        sub = ledger.subscription
        plan = sub.get("plan", "Pro")
        offers_txt = ledger.active_offers[0] if ledger.active_offers else (ledger.suggested_catalog_offers[0] if ledger.suggested_catalog_offers else "service-at-price offers")
        body = (
            f"{sal}, your {biz} account is on the {plan} plan. For customer-facing promotions, "
            f"\"{offers_txt}\" works best without heavy margin discounting. Want me to put together a quick post draft?"
        )
        return body, "binary_yes_no", "Answered pricing/offer query directly from subscription and catalog context."

    if any(w in low for w in ("why", "stat", "number", "data", "views", "calls", "kyun")):
        cmp_txt = "; ".join(ledger.peer_comparisons[:2]) or f"{perf.get('views', 0)} views and {perf.get('calls', 0)} calls in 30 days"
        body = (
            f"{sal}, here are the exact numbers for {biz} ({loc}): {cmp_txt}. "
            f"That's why tightening your next Google post and offer hook can lift calls quickly. Want me to draft it now?"
        )
        return body, "binary_yes_no", "Shared verifiable merchant vs peer numbers directly."

    # Incorporate newly updated Phase 3 context if present
    if ledger.newly_injected_digest_items:
        new_d = ledger.newly_injected_digest_items[0]
        body = (
            f"{sal}, also flagging a fresh update ({new_d.get('source', 'digest')}): {new_d.get('title')}. "
            f"{new_d.get('actionable', '')} Want me to include this in {biz}'s next checklist?"
        )
        return body, "binary_yes_no", "Incorporated freshly injected Phase 3 digest update seamlessly mid-conversation."

    if is_hi:
        body = f"Samajh gayi {sal} — {biz} ke liye main aapka Google post aur customer follow-up draft ready kar deti hoon. Confirm karne ke liye YES reply karein."
    else:
        body = f"Got it, {sal} — I can prepare {biz}'s next Google Business update and customer note right away. Want me to send the draft?"
    return body, "binary_yes_no", "Acknowledged merchant reply in matching language and proposed concrete next step."


async def handle_reply(
    store: StateStore,
    req: ReplyRequest,
    llm: AsyncLLMClient | None = None,
) -> ReplyResponse:
    """Process an inbound reply across Phase 2 & Phase 4 adversarial flows."""
    now_str = req.received_at or utc_now_iso()
    now_dt = parse_iso_dt(now_str) or datetime.now(timezone.utc)

    conv = store.get_conversation(req.conversation_id)
    if conv is None:
        conv = ConversationState(
            conversation_id=req.conversation_id,
            merchant_id=req.merchant_id or "unknown_merchant",
            customer_id=req.customer_id,
            trigger_id=None,
            trigger_kind=None,
            send_as="merchant_on_behalf" if req.from_role == "customer" or req.customer_id else "vera",
        )

    merchant_id = req.merchant_id or conv.merchant_id
    ms = store.get_or_create_merchant_state(merchant_id)

    # Run auto-reply check BEFORE appending current turn so message never self-matches
    is_auto_reply = _detect_auto_reply(req.message, conv, ms)

    # Record incoming turn
    conv.turns.append(
        {
            "from": req.from_role,
            "body": req.message,
            "ts": now_str,
            "turn_number": req.turn_number,
        }
    )

    category, merchant, trigger, customer, new_digest_ids, prev_perf = _resolve_contexts_for_reply(store, req, conv)
    ledger = build_facts_ledger(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        now_iso=now_str,
        new_digest_ids=new_digest_ids,
        previous_performance=prev_perf,
    )
    playbook = select_strategy(ledger)
    turn_lang = _detect_turn_language(req.message, ledger.language_target)
    ledger.language_target = turn_lang

    # 1. Auto-Reply Detection (both conversation-scoped and merchant-scoped)
    if is_auto_reply:
        norm_msg = _normalize(req.message)
        streak = max(conv.auto_reply_streak, ms.auto_reply_streak) + 1
        conv.auto_reply_streak = streak
        ms.auto_reply_streak = streak
        ms.last_auto_reply_norm = norm_msg
        ms.last_auto_reply_at = now_str
        store.save_merchant_state(ms)

        if streak >= 3:
            conv.status = "ended"
            store.save_conversation(conv)
            return ReplyResponse(
                action="end",
                rationale=f"Detected repeated canned auto-reply ({streak}x) with no human reply; closing gracefully to prevent bot-loop spam.",
            )
        if streak == 2 or req.turn_number >= 3:
            wait_sec = 14400 if streak == 2 else 86400
            conv.status = "waiting"
            conv.wait_until = (now_dt + timedelta(seconds=wait_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
            store.save_conversation(conv)
            return ReplyResponse(
                action="wait",
                wait_seconds=wait_sec,
                rationale="Detected repeated canned auto-reply; backing off so owner sees thread later.",
            )
        # First auto-reply encounter: 1 polite owner-flagging nudge
        sal = _format_salutation(ledger)
        if turn_lang.lower().startswith("hi"):
            body = f"Lagta hai yeh automated reply hai — jab owner yeh dekhein, {ledger.business_name} ke next update ke liye bas YES reply kar dein."
        else:
            body = f"Looks like an automated reply — when {sal} or the owner sees this, just reply YES to proceed with {ledger.business_name}'s update."
        body = sanitize_body(body)
        conv.turns.append({"from": conv.send_as, "body": body, "ts": now_str, "turn_number": req.turn_number})
        store.save_conversation(conv)
        return ReplyResponse(
            action="send",
            body=body,
            cta="binary_yes_no",
            rationale="Detected first WhatsApp Business auto-reply; sent one brief owner-flagging prompt.",
        )

    # Genuine human message arrived -> reset auto-reply streak
    if conv.auto_reply_streak or ms.auto_reply_streak:
        conv.auto_reply_streak = 0
        ms.auto_reply_streak = 0
        ms.last_auto_reply_norm = None
        store.save_merchant_state(ms)

    # 2. Hard Hostility / Opt-Out Check (or 2nd mild frustration)
    if _detect_opt_out(req.message):
        conv.status = "ended"
        ms.suppressed_until = (now_dt + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ms.suppression_reason = "merchant_opt_out_or_hostile"
        store.save_merchant_state(ms)
        store.save_conversation(conv)
        return ReplyResponse(
            action="end",
            rationale="Merchant explicitly opted out / asked to stop; closing conversation and suppressing outreach for 30 days.",
        )

    if _detect_soft_decline_without_pivot(req.message):
        conv.status = "ended"
        store.save_conversation(conv)
        return ReplyResponse(
            action="end",
            rationale="Merchant politely declined this specific topic without pivoting; ending this thread cleanly while keeping critical account alerts eligible.",
        )

    if _detect_mild_frustration(req.message) and not _detect_off_topic(req.message):
        prior_apologies = sum(1 for b in conv.bot_bodies() if "apolog" in b.lower())
        if prior_apologies >= 1:
            conv.status = "ended"
            ms.suppressed_until = (now_dt + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
            ms.suppression_reason = "repeated_frustration"
            store.save_merchant_state(ms)
            store.save_conversation(conv)
            return ReplyResponse(
                action="end",
                rationale="Merchant expressed repeated frustration; ending gracefully and suppressing outreach.",
            )
        sal = _format_salutation(ledger)
        apology_body = (
            f"Apologies for the interruption, {sal} — I only message on high-signal updates for {ledger.business_name}. "
            f"Reply STOP anytime if you prefer no messages, or let me know if I can help."
        )
        conv.turns.append({"from": conv.send_as, "body": apology_body, "ts": now_str, "turn_number": req.turn_number})
        store.save_conversation(conv)
        return ReplyResponse(
            action="send",
            body=apology_body,
            cta="none",
            rationale="First mild frustration without explicit opt-out: offered brief sincere apology and clear opt-out relief.",
        )

    # 3. Busy / Wait Request Check
    wait_req_sec = _detect_wait_request(req.message)
    if wait_req_sec:
        conv.status = "waiting"
        conv.wait_until = (now_dt + timedelta(seconds=wait_req_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
        store.save_conversation(conv)
        return ReplyResponse(
            action="wait",
            wait_seconds=wait_req_sec,
            rationale=f"Merchant asked to connect later; backing off {wait_req_sec}s.",
        )

    # 4. Classify Intent Transition vs Curveball vs General Turn
    commitment = _detect_commitment(req.message)
    off_topic = _detect_off_topic(req.message)
    avoid_bodies = conv.bot_bodies()

    chosen_body = ""
    chosen_cta = "open_ended"
    chosen_rationale = ""

    # Try LLM first if configured (strictly guarded by intent & anti-slop rules)
    if llm and llm.settings.llm_enabled and not llm.is_circuit_open():
        prompt_ctx = {
            "latest_inbound": {
                "from_role": req.from_role,
                "message": req.message,
                "turn_number": req.turn_number,
                "detected_language": turn_lang,
                "commitment_detected": commitment,
                "off_topic_detected": off_topic,
            },
            "conversation_turns": conv.turns[-8:],
            "avoid_bodies": avoid_bodies[-5:],
            "verified_facts_ledger": ledger.to_prompt_dict(),
        }
        llm_out = await llm.complete_json(
            REPLY_SYSTEM_PROMPT,
            "Generate the next WhatsApp reply:\n" + json.dumps(prompt_ctx, ensure_ascii=False, indent=2),
            timeout=min(10.0, llm.settings.reply_deadline_seconds),
        )
        if llm_out and llm_out.get("action") == "send" and isinstance(llm_out.get("body"), str):
            cand = sanitize_body(llm_out["body"])
            violations = audit_message(
                cand,
                ledger,
                avoid_bodies=avoid_bodies,
                forbid_qualifying=commitment,
                check_numbers=True,
            )
            # Also enforce zero qualifying regex when commitment is active
            if commitment and any(q in cand.lower() for q in QUALIFYING_PHRASES):
                violations.append("qualifying_phrase_in_commitment")
            if not violations and not _is_similar_body(cand, avoid_bodies):
                chosen_body = cand
                chosen_cta = llm_out.get("cta") or ("binary_confirm_cancel" if commitment else "open_ended")
                chosen_rationale = str(llm_out.get("rationale") or "Grounded multi-turn LLM response.")

    # Deterministic ultra-craft path (when LLM off, timed out, or flagged by guardrail)
    if not chosen_body:
        if off_topic:
            chosen_body, chosen_cta, chosen_rationale = _build_off_topic_reply(ledger, conv, req.message, turn_lang)
        elif commitment:
            chosen_body, chosen_cta, chosen_rationale = _build_execution_reply(ledger, conv, req.message, turn_lang)
        else:
            chosen_body, chosen_cta, chosen_rationale = _build_deterministic_general_reply(ledger, conv, req.message, turn_lang)

        chosen_body = sanitize_body(chosen_body)
        if _is_similar_body(chosen_body, avoid_bodies):
            chosen_body += f" (Next step ready for {ledger.business_name}.)"

    conv.status = "active"
    conv.last_cta = chosen_cta
    conv.turns.append({"from": conv.send_as, "body": chosen_body, "ts": now_str, "turn_number": req.turn_number})
    ms.sent_bodies.append(chosen_body)
    store.save_merchant_state(ms)
    store.save_conversation(conv)

    return ReplyResponse(
        action="send",
        body=chosen_body,
        cta=chosen_cta,
        rationale=chosen_rationale,
    )
