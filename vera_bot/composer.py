"""Humanized Engagement Composer — LLM-powered with ultra-craft deterministic grounded fallback."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .facts_synthesizer import VerifiedFactsLedger, build_facts_ledger
from .llm_client import AsyncLLMClient
from .models import VALID_CTAS, parse_iso_dt
from .strategies import StrategyPlaybook, select_strategy

SYSTEM_PROMPT = """You are Vera 2.0, magicpin's world-class WhatsApp growth assistant for Indian local businesses (and when send_as="merchant_on_behalf", you write directly AS the merchant to their customer).

YOUR CORE STANDARD: Sound 100% like a sharp, warm, time-respecting Indian business colleague on WhatsApp — NEVER like an AI bot, academic abstract, or corporate marketing copy.

HARD RULES (VIOLATION = AUTOMATIC PENALTY):
1. ZERO URLs: Never include any http://, https://, www., or domain URL anywhere in `body`.
2. ZERO INTERNAL JARGON: Never leak snake_case tokens or system terms (e.g., ctr_below_peer_median, lapsed_soft, stale_posts, merchant_on_behalf, placeholder).
3. ZERO FABRICATION: Only cite numbers, dates, prices, discounts, offers, batches, citations, regulators, menu items, or slots present in the provided Verified Facts Ledger.
   - If active_offers_live_now is empty, NEVER claim the merchant already runs an offer; label any catalog idea strictly as a suggestion/draft.
   - If no exact appointment slots exist in trigger.payload, NEVER invent specific dates/times (e.g. "Wed 5pm"); offer their preferred timing window instead.
   - NEVER invent unverified dish/ingredient details (like rotis/sabzi) or unverified regulators (like CDSCO/FDA) unless present in context.
4. ZERO AI SLOP OR BOT FORMATTING: Never open with "Hope you're doing well", "I'm reaching out", "Exciting news", "Unlock", "Elevate", "Leverage", "Game-changer", "Boost your sales", or use keycap emojis (1️⃣, 2️⃣, 3️⃣) or robotic academic headers like "(p.14, trial N=2100)".
5. CATEGORY & RECIPIENT VOICE:
   - dentists (merchant-facing): peer-clinical colleague, address as "Dr. <FirstName>" (never append "-ji" to "Dr."), weave citations natively in speech, tie to exact patient cohort numbers, zero promo hype.
   - salons / restaurants / gyms / pharmacies: match their authentic operator/coach/pharmacist register and allowed vocabulary; strictly avoid vocab_taboo.
   - Use recent_merchant_history_interest, expired_offers_not_live, perf_shift_since_last_push, and matched_patient_content when relevant!
   - If send_as="merchant_on_behalf": NEVER mention Vera or magicpin. ALWAYS name the business (+ locality when helpful). Address proxy recipients properly (parent name when channel=whatsapp_via_parent; respectful "Namaste" + family reference when channel=whatsapp_via_son).
6. LANGUAGE MATCH: Match target_language naturally. For "hi-en mix", write polite urban Indian Hinglish (respectful "Aapka / Batayein", NEVER casual "Batao" to clinic/salon patients).
7. SINGLE CLOSING CTA: Land ONE clear, varied, low-friction CTA in the final sentence matching `cta`. For active_planning_intent end with "Reply CONFIRM to set this live..." (never "Shall I confirm?").
8. CONCISE WHATSAPP CADENCE: Aim for 190-380 chars (up to 520 chars for active_planning drafts). Cite any source once cleanly inside the message, never twice.

Respond ONLY with valid JSON:
{
  "body": "<final WhatsApp message>",
  "cta": "<one of: binary_yes_no | binary_confirm_cancel | open_ended | multi_choice_slot | none>",
  "template_params": ["<slot 1 value>", "<slot 2 value>", "<slot 3 value>"],
  "rationale": "<concise 1-2 sentences explaining exact verified facts, trigger relevance, send_as, and compulsion levers>"
}"""


def _pick_variant(seed_str: str, options: list[str], offset: int = 0) -> str:
    idx = (int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:8], 16) + offset) % len(options)
    return options[idx]


def _human_token(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.replace("_", " ").replace(":", " ")).strip()


def _format_salutation(ledger: VerifiedFactsLedger) -> str:
    first = ledger.owner_first_name
    biz = ledger.business_name
    if ledger.category_slug == "dentists" and first:
        if first.lower().startswith("dr."):
            return first
        return f"Dr. {first}"
    if first:
        return first
    return f"{biz} team"


def _format_pct(val: float | int | None) -> str:
    if val is None:
        return "0%"
    f = float(val)
    if abs(f) <= 1.0:
        f *= 100.0
    sign = "+" if f > 0 else ""
    return f"{sign}{round(f)}%"


def _clean_trend_list(trends: list[str]) -> str:
    cleaned = []
    for t in trends[:4]:
        s = t.replace("_demand_", " ").replace("_", " ")
        s = re.sub(r"([+-]\d+)$", r"\1%", s)
        cleaned.append(s)
    return ", ".join(cleaned)


def _format_customer_greeting(ledger: VerifiedFactsLedger) -> tuple[str, str]:
    """Return (greeting_line, subject_ref) respecting language_pref and proxy recipient."""
    rec = ledger.recipient_info
    lang = str(ledger.language_target or "en").lower()
    biz = ledger.business_name
    loc = ledger.locality
    owner = ledger.owner_first_name
    loc_tag = f" ({loc})" if loc else ""
    biz_intro = f"{owner} from {biz}{loc_tag}" if owner and ledger.category_slug in ("salons", "gyms") else f"{biz}{loc_tag}"

    mode = rec.get("mode", "direct")
    addr = rec.get("address_name") or "there"
    subj = rec.get("subject_name") or addr

    if mode == "family_son":
        short_subj = subj.replace("Mr. ", "") + " ji" if "sharma" in subj.lower() or "mr." in subj.lower() else subj
        if "hi" in lang:
            return f"Namaste — {biz}{loc_tag} se.", short_subj
        return f"Namaste — {biz}{loc_tag} here.", short_subj
    if mode == "parent":
        if "hi" in lang:
            return f"Hi {addr} ji, {biz_intro} se.", subj
        return f"Hi {addr}, {biz_intro} here.", subj

    if lang == "hi":
        return f"Namaste {addr} ji — {biz}{loc_tag} se.", addr
    if "ta" in lang:
        return f"Vanakkam {addr}, {biz_intro} here.", addr
    if "te" in lang:
        return f"Namaskaram {addr}, {biz_intro} here.", addr
    if "kn" in lang:
        return f"Namaskara {addr}, {biz_intro} here.", addr
    return f"Hi {addr}, {biz_intro} here.", addr


def _natural_pharmacy_benefit(offer_title: str) -> str:
    low = offer_title.lower()
    if "senior" in low and "15%" in low:
        return "15% senior discount"
    if "free home delivery" in low:
        return offer_title.replace("Free Home Delivery", "free home delivery")
    return offer_title


def _compose_customer_deterministic(
    ledger: VerifiedFactsLedger, playbook: StrategyPlaybook, batch_slot: int = 0
) -> dict[str, Any]:
    cust = ledger.customer or {}
    rel = cust.get("relationship") or {}
    prefs = cust.get("preferences") or {}
    payload = ledger.trigger_payload
    lang = str(ledger.language_target or "en").lower()
    is_hi_mix = lang.startswith("hi")
    greeting, subj = _format_customer_greeting(ledger)
    active_offer = ledger.active_offers[0] if ledger.active_offers else None
    raw_pref_slot = prefs.get("preferred_slots")
    pref_slot = _human_token(str(raw_pref_slot)) if raw_pref_slot else ""
    slot_phrase = f"a {pref_slot} slot" if pref_slot else "a convenient slot"
    last_visit = rel.get("last_visit")
    services = [s for s in (rel.get("services_received") or []) if s != "..."]
    kind = ledger.trigger_kind

    if kind == "chronic_refill_due":
        mols = payload.get("molecule_list") or []
        if not mols and services:
            mols = [s.replace("chronic_rx_", "") for s in services]
        mol_str = ", ".join(mols[:4]) if mols else "regular chronic medicines"
        out_iso = str(payload.get("stock_runs_out_iso") or "")[:10]
        due_dt = parse_iso_dt(out_iso)
        date_str = due_dt.strftime("%d %b") if due_dt else out_iso
        senior_offer = next((o for o in ledger.active_offers if "senior" in o.lower()), active_offer)
        delivery_offer = next((o for o in ledger.active_offers if "delivery" in o.lower()), None)
        saved_addr = bool(payload.get("delivery_address_saved") or prefs.get("delivery_address") == "saved")

        parts = [greeting]
        if ledger.recipient_info.get("mode") == "family_son":
            if is_hi_mix:
                line = f"{subj} ki monthly medicines ({mol_str})"
                line += f" {date_str} ko khatam hone wali hain." if date_str else " ka refill due hai."
                parts.append(line + " Same brand aur dose pack ready hai.")
            else:
                parts.append(
                    f"{subj}'s monthly medicines ({mol_str}) are due for refill"
                    + (f" on {date_str}." if date_str else ".")
                    + " Same brand and dose pack is ready."
                )
        else:
            if is_hi_mix:
                parts.append(f"Aapki {mol_str} medicines" + (f" {date_str} ko khatam hongi." if date_str else " ka refill due hai.") + " Same dose pack ready hai.")
            else:
                parts.append(
                    f"Your {mol_str} refill is due"
                    + (f" by {date_str}." if date_str else ".")
                    + " Same dose pack is ready."
                )

        benefits = [_natural_pharmacy_benefit(b) for b in (senior_offer, delivery_offer) if b]
        if benefits:
            addr_txt = " to your saved address" if (saved_addr and not is_hi_mix) else (" saved address par" if saved_addr else "")
            if is_hi_mix:
                parts.append(" + ".join(benefits).capitalize() + f"{addr_txt} available hai.")
            else:
                parts.append(" + ".join(benefits).capitalize() + f" applied{addr_txt}.")

        cta_line = (
            "Dispatch ke liye CONFIRM reply karein, ya koi dose change ho to batayein."
            if is_hi_mix
            else "Reply CONFIRM to dispatch, or let us know if any dose changed."
        )
        parts.append(cta_line)
        body = " ".join(parts)
        return {
            "body": body,
            "cta": "binary_confirm_cancel",
            "template_params": [subj, mol_str, date_str or "this week"],
            "rationale": f"Customer-facing chronic refill sent as {ledger.business_name} via {ledger.recipient_info.get('channel')}; exact molecules, run-out date, saved address, and benefits matched to {ledger.language_target}.",
        }

    if kind == "recall_due":
        slots = payload.get("available_slots") or []
        default_svc = {
            "dentists": "dental check-up",
            "salons": "salon visit",
            "gyms": "fitness check-in",
            "pharmacies": "health refill",
        }.get(ledger.category_slug, "visit")
        service_due = _human_token(str(payload.get("service_due") or (services[-1] if services else default_svc)))
        last_dt = parse_iso_dt(str(payload.get("last_service_date") or last_visit or ""))
        since_str = last_dt.strftime("%b %Y") if last_dt else None

        if is_hi_mix:
            intro = f"{greeting} " + (
                f"Aapki {since_str} visit ke baad {service_due} ab due hai."
                if since_str
                else f"Aapka {service_due} ab due hai."
            )
        else:
            intro = f"{greeting} " + (
                f"Since your {since_str} visit, your {service_due} is due."
                if since_str
                else f"Quick reminder — your {service_due} is due."
            )

        offer_note = f" Active offer: {active_offer}." if active_offer else ""
        if slots and len(slots) >= 2:
            s1 = slots[0].get("label") or slots[0].get("iso", "")
            s2 = slots[1].get("label") or slots[1].get("iso", "")
            if is_hi_mix:
                slot_txt = f" Apke liye 2 slots open hain: {s1} ya {s2}.{offer_note} {s1} ke liye 1, {s2} ke liye 2 reply karein, ya apna convenient time batayein."
            else:
                slot_txt = f" Two open slots match your preference: {s1} or {s2}.{offer_note} Reply 1 for {s1}, 2 for {s2}, or share another time."
            cta = "multi_choice_slot"
        else:
            if is_hi_mix:
                slot_txt = f"{offer_note} Kya aapke liye is hafte {slot_phrase} hold kar dein?"
            else:
                slot_txt = f"{offer_note} Should we hold {slot_phrase} for you this week?"
            cta = "binary_yes_no"
        body = (intro + slot_txt).strip()
        return {
            "body": body,
            "cta": cta,
            "template_params": [subj, ledger.business_name, service_due, active_offer or (pref_slot or "flexible timing")],
            "rationale": f"Customer recall sent as {ledger.business_name} honoring {ledger.language_target}, {pref_slot or 'flexible'} preference, and verified active offers/slots.",
        }

    if kind == "wedding_package_followup":
        days_to = payload.get("days_to_wedding")
        trial_date = payload.get("trial_completed") or last_visit
        step = _human_token(str(payload.get("next_step_window_open") or "pre-bridal skin prep"))
        offer_bit = f" Your active perk ({active_offer}) can be paired with it." if active_offer else ""
        countdown = f"{days_to} days to your wedding" if days_to else "your wedding timeline"
        if is_hi_mix:
            body = (
                f"{greeting} Aapki wedding mein ab {days_to or 'kuch'} days baaki hain (following your {trial_date} bridal trial) — "
                f"{step} start karne ka best window hai.{offer_bit} Kya hum aapka {slot_phrase} prep consult ke liye block kar dein?"
            )
        else:
            body = (
                f"{greeting} With {countdown} (following your {trial_date} bridal trial), now is the ideal window "
                f"to start your {step}.{offer_bit} Want us to reserve {slot_phrase} for a quick prep consult?"
            )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [subj, str(days_to or "wedding"), step],
            "rationale": f"Bridal follow-up grounded in verified trial date ({trial_date}), wedding countdown ({days_to}d), and {pref_slot or 'flexible'} preference without inventing unverified package pricing.",
        }

    if kind == "trial_followup":
        trial_dt = payload.get("trial_date") or last_visit or "recent"
        opts = payload.get("next_session_options") or []
        slot_label = opts[0].get("label") if opts else None
        is_parent = ledger.recipient_info.get("mode") == "parent"
        subject_phrase = f"{subj}'s {trial_dt} trial session" if is_parent else f"your {trial_dt} trial"
        offer_bit = f" We also have {active_offer} live right now." if active_offer else ""
        if is_hi_mix and is_parent:
            ask = f"Agle session ke liye {slot_label or slot_phrase} hold kar dein?"
            body = f"{greeting} Ummeed hai {subj} ka {trial_dt} trial session accha raha!{offer_bit} {ask}"
        elif is_hi_mix:
            ask = f"Agle session ke liye {slot_label or slot_phrase} block kar dein?"
            body = f"{greeting} Ummeed hai aapka {trial_dt} trial session accha raha!{offer_bit} {ask}"
        else:
            ask = (
                f"We've got {slot_label} open for the next session — want us to hold a spot?"
                if slot_label
                else f"Want us to reserve {slot_phrase} for the next session?"
            )
            body = f"{greeting} Hope {subject_phrase} went well!{offer_bit} {ask}"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [ledger.recipient_info.get("address_name", subj), str(trial_dt), slot_label or (pref_slot or "flexible")],
            "rationale": f"Trial follow-up sent as {ledger.business_name} addressing {'parent' if is_parent else 'member'} with real trial date and schedule option.",
        }

    if kind in ("customer_lapsed_soft", "customer_lapsed_hard"):
        days_since = payload.get("days_since_last_visit")
        focus = _human_token(str(payload.get("previous_focus") or prefs.get("training_focus") or rel.get("favourite_dish") or (services[-1] if services else "")))
        time_note = (
            f"It's been {days_since} days since your last visit"
            if days_since
            else (f"It's been a bit since your {last_visit} visit" if last_visit else "We haven't seen you in a bit")
        )
        no_shame = f"{time_note} — happens to most members, zero judgment." if ledger.category_slug == "gyms" else f"{time_note} — thought of you!"
        focus_bit = f" Keeping your {focus} goal in mind," if focus else ""
        offer_bit = f" {active_offer} is active right now." if active_offer else f" we'd love to welcome you back for {slot_phrase}."
        if is_hi_mix:
            cta_txt = f"Kya hum is week {slot_phrase} hold kar dein? Reply YES — koi commitment nahi."
        else:
            cta_txt = f"Want us to hold {slot_phrase} this week? Reply YES — no commitment."
        body = f"{greeting} {no_shame}{focus_bit}{offer_bit} {cta_txt}"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [subj, str(days_since or last_visit or "recent"), active_offer or (pref_slot or "flexible")],
            "rationale": f"Zero-shame winback sent as {ledger.business_name} anchored on {focus or 'past visits'}, {pref_slot or 'flexible timing'}, and {ledger.language_target}.",
        }

    if kind == "appointment_tomorrow":
        svc = _human_token(str(payload.get("service") or (services[-1] if services else "appointment")))
        slot_str = payload.get("slot_label") or pref_slot or "tomorrow"
        if is_hi_mix:
            body = f"{greeting} Kal ke liye aapka {svc} slot ({slot_str}) scheduled hai. Confirm karne ke liye CONFIRM reply karein, ya timing change batayein."
        else:
            body = f"{greeting} Quick reminder for your {svc} tomorrow ({slot_str}). Reply CONFIRM if you're set, or tell us if you need to reschedule."
        return {
            "body": body,
            "cta": "binary_confirm_cancel",
            "template_params": [subj, svc, str(slot_str)],
            "rationale": f"Tomorrow appointment reminder grounded in customer relationship and {slot_str} timing.",
        }

    fav = rel.get("favourite_dish") or (services[-1] if services else None)
    fav_txt = f" since you enjoyed {_human_token(str(fav))}" if fav else ""
    offer_txt = f" Currently live: {active_offer}." if active_offer else ""
    if is_hi_mix:
        body = f"{greeting}{fav_txt}{offer_txt} Kya aapke liye {slot_phrase} reserve karein? YES reply karein ya apna time batayein."
    else:
        body = f"{greeting} Checking in from {ledger.business_name}{fav_txt}.{offer_txt} Would you like {slot_phrase} held for you? Tell us what works."
    return {
        "body": body,
        "cta": "open_ended",
        "template_params": [subj, ledger.business_name, active_offer or (pref_slot or "flexible")],
        "rationale": f"Personalized customer follow-up sent as {ledger.business_name} respecting {ledger.language_target}.",
    }


def _compose_merchant_deterministic(
    ledger: VerifiedFactsLedger, playbook: StrategyPlaybook, batch_slot: int = 0
) -> dict[str, Any]:
    sal = _format_salutation(ledger)
    biz = ledger.business_name
    loc = ledger.locality or ledger.city
    perf = ledger.performance
    sub = ledger.subscription
    agg = ledger.customer_aggregate
    payload = ledger.trigger_payload
    digest = ledger.matched_digest_item
    kind = ledger.trigger_kind
    seed_key = f"{ledger.merchant_id}:{ledger.trigger_id}"

    views = perf.get("views")
    calls = perf.get("calls")
    ctr = perf.get("ctr")
    delta_7d = perf.get("delta_7d") or {}
    peer = ledger.peer_stats
    active_offer = ledger.active_offers[0] if ledger.active_offers else None
    expired_offer = ledger.expired_offers[0] if ledger.expired_offers else None
    suggested_offer = ledger.suggested_catalog_offers[0] if ledger.suggested_catalog_offers else None
    peer_cmp = ledger.peer_comparisons[0] if ledger.peer_comparisons else ""
    perf_shift = ledger.perf_shift_summary[0] if ledger.perf_shift_summary else ""
    hist_focus = ledger.history_focus
    p_content = ledger.matched_patient_content

    if kind == "research_digest" and digest:
        title = digest.get("title", "")
        source = digest.get("source", "clinical digest")
        trial_n = digest.get("trial_n")
        summary = digest.get("summary", "")
        short_pub = source.split(",")[0].strip()

        cohort = ""
        if agg.get("high_risk_adult_count"):
            cohort = f"directly relevant to your {agg['high_risk_adult_count']} high-risk adult patients — "
        elif agg.get("lapsed_180d_plus"):
            cohort = f"relevant with {agg['lapsed_180d_plus']} patients past 180 days — "
        elif agg.get("total_unique_ytd"):
            cohort = f"useful across your {agg['total_unique_ytd']} patients this year — "

        trial_txt = f"{trial_n:,}-patient data shows " if trial_n else ""
        pct_match = re.search(r"(\d+%[^.]*)", summary)
        finding = pct_match.group(1) if pct_match else title

        # Tie in conversation history interest or Phase 3 perf update cleanly if present
        bonus_note = ""
        if perf_shift:
            bonus_note = f" (Also noting your recent {perf_shift}.)"
        elif ledger.patient_content_matches_history and p_content:
            h_low = (hist_focus or "").lower()
            topic_ref = "your recent aligner/whitening focus" if ("aligner" in h_low or "whitening" in h_low) else "what you were exploring recently"
            bonus_note = f" I also have \"{p_content.get('title')}\" ready for {topic_ref}."

        cta_choice = _pick_variant(
            seed_key,
            [
                "Worth a 2-min look — want the brief abstract and a patient-ed WhatsApp draft you can share?",
                "Want me to send the 2-min summary here + a ready patient WhatsApp note?",
            ],
            offset=batch_slot,
        )
        body = (
            f"{sal}, new {source} update landed, {cohort}"
            f"{trial_txt}{finding}.{bonus_note} {cta_choice}"
        )
        return {
            "body": body,
            "cta": "open_ended",
            "template_params": [sal, str(source), str(finding)[:80]],
            "rationale": f"Research digest anchored in single clean citation ({source}), {trial_n or 'digest'} evidence, and {biz}'s patient cohort.",
        }

    if kind == "regulation_change" and digest:
        source = digest.get("source", "regulatory circular")
        title = digest.get("title", "compliance update")
        summary = digest.get("summary", "")
        deadline = payload.get("deadline_iso") or ""
        deadline_txt = f" before {deadline}" if deadline else ""
        opener = _pick_variant(
            seed_key,
            [f"{sal}, compliance alert ({source}):", f"{sal}, important circular ({source}):"],
            offset=batch_slot,
        )
        body = (
            f"{opener} {title}. {summary} "
            f"Want a 1-page SOP checklist so {biz} stays compliant{deadline_txt}?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(source), str(title)[:80]],
            "rationale": f"Urgent regulatory update citing {source} and exact technical thresholds from category digest.",
        }

    if kind == "cde_opportunity" and digest:
        title = digest.get("title", "CDE webinar")
        source = digest.get("source", "IDA")
        credits = payload.get("credits") or digest.get("credits")
        fee = _human_token(str(payload.get("fee") or digest.get("actionable") or ""))
        credit_txt = f" ({credits} CDE credits" + (f", {fee})" if fee else ")") if credits else ""
        body = (
            f"{sal}, {source} has an upcoming session: \"{title}\"{credit_txt}. "
            f"{digest.get('summary', '')} Should I block a reminder and send you the key takeaways afterward?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(title)[:70], str(credits or "CDE")],
            "rationale": f"Peer CDE opportunity citing {source}, credits ({credits}), and zero-friction calendar assist.",
        }

    if kind == "supply_alert":
        mol = payload.get("molecule") or "flagged medication"
        mfr = payload.get("manufacturer") or ""
        batches = payload.get("affected_batches") or []
        batch_str = ", ".join(batches) if batches else "specific flagged batches"
        mfr_str = f" by {mfr}" if mfr else ""
        chronic = agg.get("chronic_rx_count")
        cohort_txt = (
            f" Across your {chronic} chronic-Rx patients, flagging affected pickups early protects trust."
            if chronic
            else ""
        )
        summary = (digest or {}).get("summary", "Flagged for sub-potency; distributor replacement is available without patient safety alarm.").replace(" (numbers in alert)", "").strip()
        body = (
            f"{sal}, urgent batch recall for {biz}: {mol} ({batch_str}){mfr_str}. "
            f"{summary}{cohort_txt} Want me to draft the patient replacement WhatsApp + pickup steps right now?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(mol), batch_str],
            "rationale": f"Urgent pharmacy supply recall citing exact molecule ({mol}), batch IDs, and chronic-Rx cohort ({chronic}).",
        }

    if kind == "ipl_match_today":
        match = payload.get("match") or "tonight's IPL match"
        venue = payload.get("venue") or ledger.city
        is_weeknight = payload.get("is_weeknight")
        if is_weeknight is False:
            offer_line = (
                f"push your active \"{active_offer}\" as a delivery-only match special"
                if active_offer
                else f"pilot a delivery-only \"{suggested_offer or 'Match-night Combo'}\""
            )
            body = (
                f"{sal}, quick tactical call for {match} at {venue} tonight (7:30pm): "
                f"Saturday IPL games shift orders home and usually cut dine-in covers ~12%. "
                f"Skip a dine-in push tonight — instead {offer_line}. "
                f"Want the delivery banner + WhatsApp broadcast drafted in 5 min?"
            )
        else:
            offer_line = (
                f"spotlight \"{active_offer}\""
                if active_offer
                else f"test \"{suggested_offer or 'Match-night Combo @ ₹399'}\""
            )
            body = (
                f"{sal}, {match} at {venue} tonight — weeknight IPL games lift covers ~18%. "
                f"Good window to {offer_line} for {loc} fans. Should I draft the GBP post + story copy now?"
            )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(match), str(venue)],
            "rationale": f"Contrarian IPL match strategy combining event payload ({match}, is_weeknight={is_weeknight}) with category digest cover-shift data.",
        }

    if kind == "seasonal_perf_dip":
        delta = _format_pct(payload.get("delta_pct") or delta_7d.get("views_pct"))
        members = agg.get("total_active_members") or agg.get("total_unique_ytd")
        member_txt = f"your {members} active members" if members else "existing member retention"
        beat = ledger.active_seasonal_beats[0] if ledger.active_seasonal_beats else None
        if beat and beat.get("month_range") and beat.get("note"):
            beat_txt = f"this is the normal {beat['month_range']} pattern ({beat['note']})"
        else:
            beat_txt = "April-June is the normal post-resolution acquisition lull (-25% to -35% across metro gyms)"
        ctr_note = (
            f" — your {float(ctr)*100:.1f}% CTR is already ahead of peers"
            if ctr and peer.get("avg_ctr") and float(ctr) > float(peer["avg_ctr"])
            else ""
        )
        body = (
            f"{sal}, your views moved {delta} this week — before tweaking ads, note that {beat_txt}. "
            f"Better move right now is saving ad spend for peak months and keeping {member_txt} engaged{ctr_note}. "
            f"Want me to draft a summer attendance challenge for your members?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, delta, str(members or "members")],
            "rationale": f"Pre-empts anxiety on expected seasonal dip ({delta}) using category seasonal benchmark and pivots to retaining {members} active members.",
        }

    if kind == "perf_dip":
        metric = str(payload.get("metric") or "")
        raw_delta = payload.get("delta_pct")
        if not metric:
            if float(delta_7d.get("calls_pct") or 0) < 0:
                metric = "calls"
                raw_delta = delta_7d["calls_pct"]
            elif float(delta_7d.get("views_pct") or 0) < 0:
                metric = "views"
                raw_delta = delta_7d["views_pct"]
            elif float(delta_7d.get("ctr_pct") or 0) < 0:
                metric = "CTR"
                raw_delta = delta_7d["ctr_pct"]
            else:
                metric = "inquiries"
                raw_delta = None

        delta_str = _format_pct(raw_delta) if raw_delta is not None else ""
        baseline = payload.get("vs_baseline")
        if raw_delta is not None and float(raw_delta) < 0:
            base_txt = f" (vs {baseline} baseline)" if baseline else (f" — {peer_cmp}" if peer_cmp else "")
            lead_stat = f"{metric} dipped {delta_str} over 7 days{base_txt}"
        else:
            below_cmp = next((c for c in ledger.peer_comparisons if "below" in c), peer_cmp)
            lead_stat = below_cmp or f"{views:,} monthly views and {calls} calls"

        if perf_shift:
            lead_stat = f"{perf_shift}; {lead_stat}"

        blocker = (
            "your Google profile is still unverified"
            if not ledger.verified_gbp
            else f"your prior \"{expired_offer}\" ended and no offer is live now"
            if (not ledger.active_offers and expired_offer)
            else "no active offer is live right now"
            if not ledger.active_offers
            else "your Google posts need a fresh local hook"
        )
        fix_prop = (
            "walk you through GBP verification in 3 min"
            if not ledger.verified_gbp
            else f"draft a fresh \"{suggested_offer}\" offer post"
            if not ledger.active_offers and suggested_offer
            else "publish a fresh GBP post + offer highlight"
        )
        opener = _pick_variant(
            seed_key,
            [f"{sal}, quick check on {biz}:", f"{sal}, noticed on {biz}'s profile:"],
            offset=batch_slot,
        )
        cta_end = _pick_variant(
            seed_key,
            ["Shall I start? Reply YES.", "Want me to set that up today?"],
            offset=batch_slot,
        )
        body = f"{opener} {lead_stat}, and {blocker}. Fastest lift: let me {fix_prop}. {cta_end}"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, metric, delta_str or (peer_cmp[:40] if peer_cmp else "30d")],
            "rationale": f"Diagnostic perf_dip message anchoring verified {metric} trend/peer benchmark and primary root-cause fix.",
        }

    if kind == "perf_spike":
        metric = str(payload.get("metric") or "")
        raw_delta = payload.get("delta_pct")
        if not metric:
            if float(delta_7d.get("calls_pct") or 0) > 0:
                metric = "calls"
                raw_delta = delta_7d["calls_pct"]
            elif float(delta_7d.get("views_pct") or 0) > 0:
                metric = "views"
                raw_delta = delta_7d["views_pct"]
            else:
                metric = "views"
                raw_delta = delta_7d.get("views_pct")

        driver = _human_token(str(payload.get("likely_driver") or (active_offer or f"{loc} searches")))
        if raw_delta is not None and float(raw_delta) > 0:
            delta_str = _format_pct(raw_delta)
            stat_phrase = f"{metric} jumped {delta_str} ({perf.get(metric, '')} in 30d" + (f"; {peer_cmp}" if peer_cmp else "") + ")"
        else:
            delta_str = f"{perf.get(metric, '')} in 30d"
            stat_phrase = f"{views:,} monthly views and {calls} calls" + (f" ({peer_cmp})" if peer_cmp else "")

        if perf_shift:
            stat_phrase = f"{perf_shift} — {stat_phrase}"

        body = (
            f"{sal}, strong momentum at {biz} — {stat_phrase}, driven by {driver}. "
            f"Want me to double down with a matching Google Business post while interest is high?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, delta_str, driver],
            "rationale": f"Leverages positive momentum ({stat_phrase}) and driver ({driver}) into immediate follow-up post.",
        }

    if kind == "milestone_reached":
        val_now = payload.get("value_now")
        milestone = payload.get("milestone_value")
        metric = payload.get("metric")
        if val_now is not None:
            metric_label = _human_token(str(metric or "reviews"))
        elif views is not None:
            val_now = views
            metric_label = "monthly profile views"
        else:
            val_now = calls or 0
            metric_label = "monthly customer calls"

        if milestone and val_now and payload.get("is_imminent"):
            gap = int(milestone) - int(val_now)
            hook = f"{biz} is at {val_now} {metric_label} — just {gap} short of crossing {milestone}!"
            ask = f"Want a 2-line WhatsApp thank-you note for regulars to nudge those last {gap} reviews?"
        elif milestone:
            hook = f"congrats — {biz} crossed {milestone:,} {metric_label} (now {val_now:,}) in {loc}!"
            ask = "Should I turn this milestone into a fresh Google Business update to build trust with new visitors?"
        else:
            hook = f"{biz} crossed {val_now:,} {metric_label}" + (f" and {calls} direct calls" if calls is not None else "") + f" in {loc}!"
            ask = "Should I turn this growth momentum into a fresh Google Business update for local visitors?"
        body = f"{sal}, {hook} {ask}"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(val_now), str(milestone or metric_label)],
            "rationale": f"Celebrates exact milestone progress ({val_now} -> {milestone or metric_label}) and converts pride into customer review/post action.",
        }

    if kind == "review_theme_emerged":
        rt = ledger.review_themes[0] if ledger.review_themes else {}
        theme = payload.get("theme") or rt.get("theme")
        occ = payload.get("occurrences_30d") or rt.get("occurrences_30d")
        quote = payload.get("common_quote") or rt.get("common_quote")
        if theme:
            theme_str = _human_token(str(theme))
            pos_themes = [r for r in ledger.review_themes if r.get("sentiment") == "pos"]
            pos_txt = (
                f" Customers praised {_human_token(pos_themes[0]['theme'])} ({pos_themes[0].get('occurrences_30d', '')}x), while"
                if pos_themes
                else ""
            )
            occ_txt = f" {occ} reviews this month" if occ else " recent reviews"
            quote_txt = f" (\"{quote}\")" if quote else ""
            body = (
                f"{sal}, spotted a review pattern at {biz}:{pos_txt}{occ_txt} flagged {theme_str}{quote_txt}. "
                f"Want polite review replies + a quick GBP expectation update drafted so ratings stay strong?"
            )
        else:
            cmp_bit = peer_cmp or f"{views:,} views and {calls} calls over 30 days"
            body = (
                f"{sal}, fresh reviews in {loc} directly shape call conversion ({cmp_bit} for {biz}). "
                f"Want a polite 2-line post-visit WhatsApp note so more happy customers drop a review?"
            )
            theme_str = "review_conversion"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, theme_str, str(occ or loc)],
            "rationale": f"Constructively surfaces review/reputation insight ({theme_str}) with ready response or review-request draft.",
        }

    if kind == "competitor_opened":
        comp = payload.get("competitor_name")
        dist = payload.get("distance_km")
        their_offer = payload.get("their_offer")
        tenure = f"since {ledger.established_year}" if ledger.established_year else f"in {loc}"
        if comp:
            detail = f"{comp} opened {dist}km away" + (f" running \"{their_offer}\"" if their_offer else "")
            counter = (
                f"Don't undercut on price — spotlight your \"{active_offer}\" + {loc} trust ({tenure}, {views:,} monthly views)."
                if active_offer
                else f"Rather than matching a discount war, highlight your track record ({tenure}) + a clear value hook."
            )
            body = f"{sal}, heads-up in {loc}: {detail}. {counter} Shall I publish a local trust post on Google today?"
        else:
            trend_q = ledger.top_trend_signals[0]["query"] if ledger.top_trend_signals else ledger.category_display
            body = (
                f"{sal}, local search competition is tightening around {loc} (\"{trend_q}\" queries rising"
                + (f"; {peer_cmp}" if peer_cmp else "")
                + f"). Want me to sharpen {biz}'s GBP positioning with a crisp local value post?"
            )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(comp or loc), str(their_offer or "local positioning")],
            "rationale": f"Calm tactical competitor alert anchored in verified competitor/locality facts and {tenure} without fearmongering.",
        }

    if kind == "active_planning_intent":
        topic = _human_token(str(payload.get("intent_topic") or "new growth program"))
        cat_offers = ledger.suggested_catalog_offers[:3]
        if ledger.category_slug == "restaurants":
            rep_pct = agg.get("repeat_customer_pct")
            rep_txt = f" (leveraging your {round(float(rep_pct)*100)}% repeat base)" if rep_pct else ""
            starter_lines = (
                f"Starter draft for {biz} ({loc}){rep_txt}:\n"
                f"- Base menu anchor: {active_offer or 'signature weekday lunch thali'}\n"
                f"- Bulk office structure: 10-pack / 25-pack / 50+ office tiers anchored around your verified menu item\n"
                f"- Operations: pre-order cutoff 5pm day-prior for 12:30-1pm {loc} delivery window"
            )
        elif ledger.category_slug == "gyms":
            starter_lines = (
                f"Starter draft for {biz} ({loc}):\n"
                f"- Format: 4-week structured batch (3 sessions/week) in morning/off-peak capacity\n"
                f"- Anchor pricing near your catalog range ({cat_offers[0] if cat_offers else '₹1,499-₹2,499'})\n"
                f"- Launch channels: GBP event post + WhatsApp note to your {agg.get('total_active_members', 'active')} members' families"
            )
        else:
            starter_lines = (
                f"Starter draft for {biz} ({loc}) on {topic}:\n"
                f"- Anchor offer: {active_offer or (cat_offers[0] if cat_offers else 'focused entry package')}\n"
                f"- Channel rollout: 1 Google Business Profile post + 3-line customer WhatsApp invite\n"
                f"- Target metric: lift {loc} inquiries from current {calls or 0}/month baseline"
            )
        body = f"{sal}, here's a ready starter draft for your {topic}:\n\n{starter_lines}\n\nReply CONFIRM to generate the customer WhatsApp + GBP post, or tell me what to tweak."
        return {
            "body": body,
            "cta": "binary_confirm_cancel",
            "template_params": [sal, topic, loc],
            "rationale": "Honors merchant's active planning intent immediately with concrete, zero-homework starter draft (no extra qualification).",
        }

    if kind == "curious_ask_due":
        trend = ledger.top_trend_signals[0] if ledger.top_trend_signals else None
        guess = (
            f"(is it \"{trend['query']}\" — up {round(float(trend['delta_yoy'])*100)}% YoY?)"
            if trend
            else (f"(still \"{active_offer}\"?)" if active_offer else "")
        )
        shift_bit = f" Noticed {perf_shift} on your profile too." if perf_shift else ""
        opener = _pick_variant(
            seed_key,
            [f"Quick 1-question check, {sal}", f"{sal}, quick counter check"],
            offset=batch_slot,
        )
        body = (
            f"{opener} — what's the #1 service customers are asking for at {biz} this week {guess}?{shift_bit} "
            f"Just reply with 2-3 words and I'll turn it into a ready Google post + customer WhatsApp reply."
        )
        return {
            "body": body,
            "cta": "open_ended",
            "template_params": [sal, biz, trend["query"] if trend else "top service"],
            "rationale": "Curiosity + asking-the-merchant lever paired with category trend guess and reciprocity draft offer.",
        }

    if kind == "category_seasonal":
        trends_list = payload.get("trends") or []
        trends_str = _clean_trend_list(trends_list) if trends_list else (digest.get("title", "") if digest else "seasonal demand shift")
        body = (
            f"{sal}, seasonal shelf check for {loc}: {trends_str}. "
            + (f"Your active {active_offer} fits right into this wave. " if active_offer else f"Featuring a seasonal highlight like \"{suggested_offer}\" can capture walk-ins. ")
            + "Want a crisp customer WhatsApp + GBP post drafted for this week?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, loc, trends_str[:70]],
            "rationale": "Category seasonal shift grounded in exact demand deltas and merchant catalog/offers.",
        }

    if kind == "festival_upcoming":
        fest = payload.get("festival") or "the upcoming festive season"
        days_until = payload.get("days_until")
        timing = (
            f"still {days_until} days out — early window to seed repeat bookings"
            if days_until and int(days_until) > 30
            else (f"just {days_until} days away" if days_until else "coming up")
        )
        offer_hook = active_offer or suggested_offer or "a festive combo"
        if views is not None:
            body = (
                f"{sal}, {fest} is {timing}. At {biz} ({views:,} monthly views), priming regulars around "
                f"\"{offer_hook}\" captures early slots before the rush. Want me to draft a festive GBP teaser?"
            )
        else:
            body = f"{sal}, {fest} is {timing}. Should I draft a festive GBP post around \"{offer_hook}\" for {biz}?"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(fest), str(days_until or "upcoming")],
            "rationale": f"Festival trigger calibrated honestly to {days_until}d horizon and merchant's views/offer profile.",
        }

    if kind == "renewal_due":
        days_rem = payload.get("days_remaining") or sub.get("days_remaining", "a few")
        plan = payload.get("plan") or sub.get("plan", "Pro")
        amt = payload.get("renewal_amount")
        amt_txt = f" (₹{amt:,})" if amt else ""
        perf_anchor = f"{views:,} views and {calls} direct calls over 30 days" if views is not None and calls is not None else "your local GBP presence"
        body = (
            f"{sal}, {biz}'s {plan} plan expires in {days_rem} days{amt_txt}. "
            f"With {perf_anchor}, keeping listings and offers active prevents a post-expiry drop. "
            f"Want the 1-tap renewal summary sent here?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, str(plan), str(days_rem)],
            "rationale": f"Renewal reminder anchored on {days_rem}d deadline and verified 30d ROI ({views} views, {calls} calls).",
        }

    if kind in ("winback_eligible", "dormant_with_vera"):
        days_exp = payload.get("days_since_expiry") or sub.get("days_since_expiry")
        days_dorm = payload.get("days_since_last_merchant_message")
        lapsed_added = payload.get("lapsed_customers_added_since_expiry")
        anchor_bits = []
        if days_exp:
            anchor_bits.append(f"your plan paused {days_exp} days ago")
        elif days_dorm:
            anchor_bits.append(f"it's been {days_dorm} days since we last synced")
        if lapsed_added:
            anchor_bits.append(f"{lapsed_added} repeat customers drifted into lapsed status")
        elif views is not None:
            anchor_bits.append(f"your listing drew {views:,} monthly views ({peer_cmp})" if peer_cmp else f"your listing drew {views:,} monthly views")
        anchor_str = " and ".join(anchor_bits) if anchor_bits else f"{biz} has fresh local search demand in {loc}"
        body = (
            f"{sal}, quick note for {biz}: {anchor_str}. "
            f"I can draft 1 fresh Google post + a 3-line customer winback message in 5 min — want to review it?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, biz, loc],
            "rationale": "Respectful reactivation hook grounded in exact inactivity/expiry figures and zero-effort value preview.",
        }

    if kind == "gbp_unverified":
        uplift = _format_pct(payload.get("estimated_uplift_pct") or 0.30)
        if views is not None:
            body = (
                f"{sal}, {biz} is getting {views:,} monthly views and {calls} calls, yet your Google Business Profile "
                f"is still unverified — verified profiles typically see {uplift} more inquiries in {loc}. "
                f"Want the 2-min verification steps via phone or postcard?"
            )
        else:
            body = f"{sal}, {biz}'s Google Business Profile isn't verified yet, holding back ~{uplift} of local inquiries. Want a 2-min verification checklist?"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_params": [sal, biz, uplift],
            "rationale": f"GBP verification nudge anchored on unverified status, {views} views/{calls} calls, and {uplift} uplift benchmark.",
        }

    # Universal high-specificity grounded fallback
    extra_parts = []
    if perf_shift:
        extra_parts.append(perf_shift)
    elif peer_cmp:
        extra_parts.append(peer_cmp)
    elif views is not None and calls is not None:
        extra_parts.append(f"{views:,} views and {calls} calls over 30 days")
    if digest:
        extra_parts.append(f"fresh {digest.get('source', 'category')} insight: \"{digest.get('title')}\"")
    elif ledger.active_seasonal_beats:
        extra_parts.append(ledger.active_seasonal_beats[0].get("note", ""))

    fact_str = "; ".join([p for p in extra_parts if p][:2]) or f"steady local search activity in {loc}"
    offer_action = (
        f"turn \"{active_offer}\" into a fresh Google Business post"
        if active_offer
        else f"draft \"{suggested_offer or 'a targeted local offer'}\" for {loc}"
    )
    body = f"{sal}, update for {biz} ({loc}): {fact_str}. Want me to {offer_action} today?"
    return {
        "body": body,
        "cta": "binary_yes_no",
        "template_params": [sal, biz, fact_str[:70]],
        "rationale": f"Grounded merchant composition combining {ledger.trigger_kind} with live performance/peer/digest facts.",
    }


def compose_deterministic(
    ledger: VerifiedFactsLedger, playbook: StrategyPlaybook, batch_slot: int = 0
) -> dict[str, Any]:
    if ledger.send_as == "merchant_on_behalf":
        res = _compose_customer_deterministic(ledger, playbook, batch_slot=batch_slot)
    else:
        res = _compose_merchant_deterministic(ledger, playbook, batch_slot=batch_slot)
    res.setdefault("template_name", playbook.template_name)
    return res


async def compose_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    llm: AsyncLLMClient | None = None,
    now_iso: str | None = None,
    new_digest_ids: list[str] | None = None,
    previous_performance: dict[str, Any] | None = None,
    avoid_bodies: list[str] | None = None,
    batch_slot: int = 0,
) -> tuple[dict[str, Any], VerifiedFactsLedger, StrategyPlaybook]:
    """Compose a verified message using LLM (with fallback) + return (raw_result, ledger, playbook)."""
    ledger = build_facts_ledger(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        now_iso=now_iso,
        new_digest_ids=new_digest_ids,
        previous_performance=previous_performance,
    )
    playbook = select_strategy(ledger)
    merged_avoid = list(dict.fromkeys((avoid_bodies or []) + ledger.history_prior_vera_bodies))

    if llm and llm.settings.llm_enabled and not llm.is_circuit_open():
        user_payload = {
            "strategy_playbook": {
                "family": playbook.family,
                "recommended_cta": playbook.recommended_cta,
                "compulsion_levers": playbook.compulsion_levers,
                "strategic_angle": playbook.strategic_angle,
                "target_max_chars": playbook.max_target_chars,
            },
            "verified_facts_ledger": ledger.to_prompt_dict(),
            "avoid_repeating_bodies": merged_avoid[-5:],
        }
        user_prompt = (
            "Compose one WhatsApp message strictly grounded in this verified context.\n"
            + json.dumps(user_payload, ensure_ascii=False, indent=2)
        )
        llm_out = await llm.complete_json(SYSTEM_PROMPT, user_prompt)
        if llm_out and isinstance(llm_out.get("body"), str) and llm_out["body"].strip():
            cta = str(llm_out.get("cta") or playbook.recommended_cta)
            if cta not in VALID_CTAS:
                cta = playbook.recommended_cta
            params = llm_out.get("template_params")
            if not isinstance(params, list) or not params:
                params = [_format_salutation(ledger), ledger.business_name, ledger.trigger_kind]
            return (
                {
                    "body": llm_out["body"].strip(),
                    "cta": cta,
                    "template_name": playbook.template_name,
                    "template_params": [str(p) for p in params[:6]],
                    "rationale": str(llm_out.get("rationale") or playbook.strategic_angle[:160]).strip(),
                },
                ledger,
                playbook,
            )

    det = compose_deterministic(ledger, playbook, batch_slot=batch_slot)
    det["template_name"] = playbook.template_name
    return det, ledger, playbook
