"""Verified Facts Ledger & Derived Insights Synthesizer (zero-hallucination grounding)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .models import parse_iso_dt

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# Maps internal signal prefixes/tokens to human-readable phrasing (and hides raw tokens from output)
SIGNAL_HUMANIZERS = {
    "ctr_below_peer_median": "Listing click-through rate is trailing nearby peer averages",
    "above_peer_ctr": "Click-through rate is outperforming local category peers",
    "above_peer_calls": "Call volume is outperforming local peers",
    "above_peer_median_calls": "Call volume is above the local category median",
    "high_risk_adult_cohort": "Clinic has a high-risk adult patient cohort",
    "unverified_gbp": "Google Business Profile is not yet verified",
    "no_active_offers": "No live promotional offer is currently running on the profile",
    "no_recent_post": "No recent Google Business Profile post published",
    "no_recent_conversation": "No recent conversation thread with Vera",
    "engaged_in_last_24h": "Owner engaged in conversation within the last 24 hours",
    "engaged_in_last_48h": "Owner engaged in conversation within the last 48 hours",
    "perf_dip_severe": "Weekly visibility and call inquiries have dropped sharply",
    "perf_dip_post_expiry": "Visibility dipped following plan expiry",
    "winback_eligible": "Subscription expired recently and account is eligible for reactivation",
    "seasonal_dip_apr_may": "Experiencing the expected April-June seasonal acquisition dip",
    "high_engagement": "Strong ongoing merchant engagement",
    "high_retention": "High member retention rate",
    "high_repeat_rate": "Strong repeat-customer share",
    "high_volume": "High monthly footfall and discovery volume",
    "stable_growth": "Steady week-over-week growth",
    "growing_views_7d": "Profile views grew over the last 7 days",
    "trial_ending_soon": "Trial period is nearing expiry",
    "new_merchant": "Recently onboarded merchant",
    "ipl_eligible_locality": "Located in an IPL match-night delivery/dine-in catchment",
    "compliance_aware": "Pharmacy actively tracks regulatory and batch recalls",
    "delivery_not_set_up": "Home delivery offer is not yet highlighted on profile",
    "active_planning": "Owner recently asked to plan a new program/offer",
    "boutique_segment": "Boutique studio focused on small-group retention",
}


def _month_in_range(month: int, month_range: str) -> bool:
    if not month_range:
        return False
    low = month_range.lower().strip()
    tokens = re.findall(r"[a-z]+", low)
    nums = [MONTH_MAP[t] for t in tokens if t in MONTH_MAP]
    if not nums:
        return False
    if len(nums) == 1:
        return month == nums[0]
    start, end = nums[0], nums[1]
    if start <= end:
        return start <= month <= end
    return month >= start or month <= end


def humanize_signal(raw: str) -> str:
    if raw in SIGNAL_HUMANIZERS:
        return SIGNAL_HUMANIZERS[raw]
    if raw.startswith("stale_posts:"):
        days = raw.split(":", 1)[1]
        return f"Last Google Business Profile post was {days} ago"
    if raw.startswith("renewal_due_soon:"):
        days = raw.split(":", 1)[1]
        return f"Subscription renewal is due in {days}"
    if raw.startswith("dormant_with_vera_"):
        days = raw.replace("dormant_with_vera_", "")
        return f"No merchant reply to Vera in {days}"
    return raw.replace("_", " ").replace(":", " ")


def resolve_customer_recipient(customer: dict[str, Any] | None) -> dict[str, Any]:
    """Parse direct vs proxy (parent/son) recipient addressing safely."""
    if not customer:
        return {"mode": "none", "address_name": "", "subject_name": "", "contactable": False}

    ident = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}

    raw_name = str(ident.get("name") or "").strip()
    channel = str(prefs.get("channel") or "whatsapp").strip()
    phone = ident.get("phone_redacted")
    opt_in = prefs.get("reminder_opt_in", True)
    opted_in_at = consent.get("opted_in_at")

    contactable = (
        phone is not None
        and channel != "none_recorded"
        and opt_in is not False
        and consent.get("opted_in") is not False
        and prefs.get("whatsapp_opt_in") is not False
        and opted_in_at is not None
        and not raw_name.startswith("(")
    )

    mode = "direct"
    address_name = raw_name
    subject_name = raw_name

    parent_match = re.match(r"^(.+?)\s*\(parent:\s*([^)]+)\)", raw_name, re.IGNORECASE)
    if channel == "whatsapp_via_parent" or parent_match:
        mode = "parent"
        if parent_match:
            subject_name = parent_match.group(1).strip()
            address_name = parent_match.group(2).strip()
    elif channel == "whatsapp_via_son":
        mode = "family_son"
        address_name = "family"
        subject_name = raw_name

    return {
        "mode": mode,
        "address_name": address_name,
        "subject_name": subject_name,
        "raw_name": raw_name,
        "channel": channel,
        "language_pref": ident.get("language_pref", "en"),
        "age_band": ident.get("age_band"),
        "senior_citizen": bool(ident.get("senior_citizen", False)),
        "contactable": contactable,
    }


def _select_best_digest_item(
    digest: list[dict[str, Any]],
    trigger: dict[str, Any],
    merchant: dict[str, Any],
    new_digest_ids: list[str],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Resolve explicit digest item from trigger OR match best relevant digest item deterministically."""
    if not digest:
        return None, []

    payload = trigger.get("payload") or {}
    if isinstance(payload.get("top_item"), dict):
        return payload["top_item"], [d for d in digest if d.get("id") in new_digest_ids]

    ref_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("alert_id")
    )
    if ref_id:
        for item in digest:
            if item.get("id") == ref_id:
                return item, [d for d in digest if d.get("id") in new_digest_ids]

    # Match newly added Phase 3 digest items first if aligned with kind or fresh injection
    kind = trigger.get("kind", "")
    kind_pref = {
        "research_digest": ("research", "compliance", "trend"),
        "regulation_change": ("compliance", "research"),
        "cde_opportunity": ("cde",),
        "supply_alert": ("alert", "supply", "compliance"),
        "ipl_match_today": ("seasonal", "trend"),
        "seasonal_perf_dip": ("seasonal",),
        "category_seasonal": ("seasonal", "trend"),
        "competitor_opened": ("compete", "trend"),
        "category_trend_movement": ("trend", "tech"),
    }.get(kind, ("research", "trend", "seasonal", "compliance", "tech"))

    new_items = [d for d in digest if d.get("id") in new_digest_ids]
    pool = new_items if new_items else digest

    signals_text = " ".join(merchant.get("signals") or []).lower()
    # Prefer items matching merchant signals or preferred kind
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, item in enumerate(digest):
        score = 0
        if item.get("id") in new_digest_ids:
            score += 50
        item_kind = item.get("kind", "")
        if item_kind in kind_pref:
            score += 20 - kind_pref.index(item_kind) * 4
        if kind == "ipl_match_today" and "ipl" in (item.get("title", "") + item.get("id", "")).lower():
            score += 40
        seg = str(item.get("patient_segment", "")).lower()
        if seg and seg in signals_text:
            score += 15
        scored.append((score, -idx, item))

    scored.sort(reverse=True)
    return scored[0][2], new_items


@dataclass
class VerifiedFactsLedger:
    """Self-contained verified grounding manifest passed to Composer and Guardrails."""

    category_slug: str
    category_display: str
    voice: dict[str, Any]
    merchant_id: str
    business_name: str
    owner_first_name: str
    city: str
    locality: str
    verified_gbp: bool
    established_year: int | None
    merchant_languages: list[str]
    subscription: dict[str, Any]
    performance: dict[str, Any]
    peer_stats: dict[str, Any]
    peer_comparisons: list[str]
    active_offers: list[str]
    expired_offers: list[str]
    suggested_catalog_offers: list[str]
    customer_aggregate: dict[str, Any]
    review_themes: list[dict[str, Any]]
    humanized_signals: list[str]
    history_focus: str | None
    history_prior_vera_bodies: list[str]
    forbidden_jargon: list[str]
    trigger_id: str
    trigger_kind: str
    trigger_scope: str
    trigger_source: str
    trigger_urgency: int
    trigger_payload: dict[str, Any]
    is_placeholder_trigger: bool
    matched_digest_item: dict[str, Any] | None
    newly_injected_digest_items: list[dict[str, Any]]
    active_seasonal_beats: list[dict[str, Any]]
    top_trend_signals: list[dict[str, Any]]
    patient_content_library: list[dict[str, Any]]
    matched_patient_content: dict[str, Any] | None
    patient_content_matches_history: bool
    previous_performance: dict[str, Any] | None
    perf_shift_summary: list[str]
    customer: dict[str, Any] | None
    recipient_info: dict[str, Any]
    now_iso: str
    now_day_of_week: str
    send_as: str
    language_target: str
    missing_facts_rules: list[str]
    allowed_numbers: set[str] = field(default_factory=set)

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "now_iso": self.now_iso,
            "day_of_week": self.now_day_of_week,
            "send_as": self.send_as,
            "target_language": self.language_target,
            "category": {
                "slug": self.category_slug,
                "display_name": self.category_display,
                "tone": self.voice.get("tone"),
                "register": self.voice.get("register"),
                "vocab_allowed": self.voice.get("vocab_allowed", []),
                "vocab_taboo": self.voice.get("vocab_taboo", []),
                "salutation_examples": self.voice.get("salutation_examples", []),
            },
            "merchant": {
                "business_name": self.business_name,
                "owner_first_name": self.owner_first_name,
                "city": self.city,
                "locality": self.locality,
                "verified_gbp": self.verified_gbp,
                "established_year": self.established_year,
                "languages": self.merchant_languages,
                "subscription": self.subscription,
                "performance": self.performance,
                "peer_comparisons": self.peer_comparisons,
                "perf_shift_since_last_push": self.perf_shift_summary,
                "active_offers_live_now": self.active_offers,
                "expired_offers_not_live": self.expired_offers,
                "suggested_category_offers_not_live_yet": self.suggested_catalog_offers,
                "customer_aggregate": self.customer_aggregate,
                "review_themes": self.review_themes,
                "context_observations": self.humanized_signals,
                "recent_merchant_history_interest": self.history_focus,
            },
            "trigger": {
                "id": self.trigger_id,
                "kind": self.trigger_kind,
                "scope": self.trigger_scope,
                "source": self.trigger_source,
                "urgency": self.trigger_urgency,
                "payload": self.trigger_payload,
                "is_placeholder_payload": self.is_placeholder_trigger,
            },
            "relevant_knowledge": {
                "matched_digest_item": self.matched_digest_item,
                "newly_injected_digest_items": self.newly_injected_digest_items,
                "seasonal_beats_now": self.active_seasonal_beats,
                "trend_signals": self.top_trend_signals,
                "matched_patient_content": self.matched_patient_content,
                "patient_content_available": [
                    {"id": p.get("id"), "title": p.get("title"), "length_seconds": p.get("length_seconds")}
                    for p in self.patient_content_library[:3]
                ],
            },
            "customer": (
                {
                    "recipient": self.recipient_info,
                    "relationship": self.customer.get("relationship", {}),
                    "state": self.customer.get("state"),
                    "preferences": self.customer.get("preferences", {}),
                }
                if self.customer
                else None
            ),
            "strict_grounding_rules": self.missing_facts_rules,
        }


def _match_patient_content(
    library: list[dict[str, Any]],
    history_focus: str | None,
    digest: dict[str, Any] | None,
    trigger: dict[str, Any],
) -> tuple[dict[str, Any] | None, bool]:
    """Return (best_content_item, matches_history_focus)."""
    if not library:
        return None, False

    def _stem_words(text: str) -> set[str]:
        return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in {"about", "patient", "patients", "month", "months", "their", "which", "would"}}

    hist_stems = _stem_words(str(history_focus or ""))
    query_stems = hist_stems | _stem_words(
        " ".join(
            [
                str((digest or {}).get("title") or ""),
                str((digest or {}).get("summary") or ""),
                str(trigger.get("kind") or ""),
                str(trigger.get("payload") or ""),
            ]
        )
    )
    best_item = None
    best_hits = 0
    matched_hist = False
    for item in library:
        text_stems = _stem_words(f"{item.get('title', '')} {item.get('body', '')}")
        hist_hits = len(text_stems & hist_stems)
        total_hits = len(text_stems & query_stems) + hist_hits * 3
        if total_hits > best_hits:
            best_hits = total_hits
            best_item = item
            matched_hist = hist_hits >= 1
    if best_hits >= 1:
        return best_item, matched_hist
    return library[0], False


def build_facts_ledger(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    now_iso: str | None = None,
    new_digest_ids: list[str] | None = None,
    previous_performance: dict[str, Any] | None = None,
) -> VerifiedFactsLedger:
    """Compile all verifiable facts, peer comparisons, and grounding prohibitions."""
    now_dt = parse_iso_dt(now_iso) or datetime(2026, 4, 26, 10, 30, tzinfo=timezone.utc)
    now_str = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    day_of_week = now_dt.strftime("%A")

    ident = merchant.get("identity") or {}
    sub = merchant.get("subscription") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    voice = category.get("voice") or {}

    owner_first = str(ident.get("owner_first_name") or "").strip()
    biz_name = str(ident.get("name") or "your business").strip()
    city = str(ident.get("city") or "").strip()
    locality = str(ident.get("locality") or "").strip()
    established_year = ident.get("established_year")
    cat_slug = str(category.get("slug") or merchant.get("category_slug") or "general").strip()

    # Peer comparisons (computed exclusively from existing numeric fields, natural human wording)
    peer_comparisons: list[str] = []
    if perf.get("ctr") is not None and peer.get("avg_ctr"):
        m_ctr = float(perf["ctr"])
        p_ctr = float(peer["avg_ctr"])
        rel = round(((m_ctr - p_ctr) / p_ctr) * 100)
        if rel == 0:
            peer_comparisons.append(f"{m_ctr*100:.1f}% CTR, matching the peer median")
        else:
            peer_comparisons.append(
                f"{m_ctr*100:.1f}% CTR vs {p_ctr*100:.1f}% peer median, {abs(rel)}% {'above' if rel > 0 else 'below'} peers"
            )
    if perf.get("calls") is not None and peer.get("avg_calls_30d"):
        m_calls = int(perf["calls"])
        p_calls = int(peer["avg_calls_30d"])
        rel = round(((m_calls - p_calls) / p_calls) * 100)
        if rel == 0:
            peer_comparisons.append(f"{m_calls} monthly calls, matching the peer avg")
        else:
            peer_comparisons.append(
                f"{m_calls} monthly calls vs {p_calls} peer avg, {abs(rel)}% {'above' if rel > 0 else 'below'}"
            )
    if perf.get("views") is not None and peer.get("avg_views_30d"):
        m_views = int(perf["views"])
        p_views = int(peer["avg_views_30d"])
        rel = round(((m_views - p_views) / p_views) * 100)
        if rel == 0:
            peer_comparisons.append(f"{m_views:,} monthly views, matching the peer avg")
        else:
            peer_comparisons.append(
                f"{m_views:,} monthly views vs {p_views:,} peer avg, {abs(rel)}% {'above' if rel > 0 else 'below'}"
            )

    # Perf shift summary (Phase 3 adaptation)
    perf_shift_summary: list[str] = []
    if previous_performance:
        for key in ("views", "calls", "directions", "ctr", "leads"):
            old_v = previous_performance.get(key)
            new_v = perf.get(key)
            if old_v is not None and new_v is not None and old_v != new_v:
                if key == "ctr":
                    perf_shift_summary.append(f"CTR shifted {float(old_v)*100:.1f}% -> {float(new_v)*100:.1f}%")
                else:
                    perf_shift_summary.append(f"{key} shifted {old_v} -> {new_v}")

    # Merchant conversation history insights (topics/intent + anti-repeat pool)
    history = merchant.get("conversation_history") or []
    history_focus: str | None = None
    history_prior_vera_bodies: list[str] = []
    for h in history:
        if h.get("from") == "vera" and h.get("body"):
            history_prior_vera_bodies.append(str(h["body"]))
        if h.get("from") == "merchant" and h.get("body"):
            history_focus = str(h["body"]).strip()

    # Offers split cleanly into live vs expired vs catalog suggestions
    offers = merchant.get("offers") or []
    active_offers = [o["title"] for o in offers if o.get("status") == "active" and o.get("title")]
    expired_offers = [
        f"{o['title']} (ended {o['ended']})" if o.get("ended") else o["title"]
        for o in offers
        if o.get("status") != "active" and o.get("title")
    ]
    active_set = {t.lower() for t in active_offers}
    suggested_catalog = [
        o["title"]
        for o in (category.get("offer_catalog") or [])
        if o.get("title") and o["title"].lower() not in active_set
    ][:4]

    raw_signals = [str(s) for s in (merchant.get("signals") or [])]
    humanized_signals = [humanize_signal(s) for s in raw_signals]

    # Forbidden internal jargon tokens that must NEVER appear verbatim in outbound text
    forbidden_jargon = list(
        set(
            raw_signals
            + [
                "merchant_on_behalf",
                "suppression_key",
                "trigger_id",
                "category_slug",
                "lapsed_soft",
                "lapsed_hard",
                "customer_aggregate",
                "peer_stats",
                "delta_7d",
                "views_pct",
                "calls_pct",
                "ctr_pct",
                "high_risk_adult_cohort",
                "ctr_below_peer_median",
                "placeholder",
            ]
        )
    )

    digest = category.get("digest") or []
    raw_matched_digest, new_digest_items = _select_best_digest_item(
        digest, trigger, merchant, new_digest_ids or []
    )
    matched_digest = None
    if raw_matched_digest:
        matched_digest = dict(raw_matched_digest)
        if isinstance(matched_digest.get("summary"), str):
            matched_digest["summary"] = matched_digest["summary"].replace(" (numbers in alert)", "").strip()
    p_lib = category.get("patient_content_library") or []
    matched_p_content, p_matches_hist = _match_patient_content(p_lib, history_focus, matched_digest, trigger)

    seasonal_beats = category.get("seasonal_beats") or []
    active_seasonal = [b for b in seasonal_beats if _month_in_range(now_dt.month, str(b.get("month_range", "")))]
    if not active_seasonal and seasonal_beats:
        active_seasonal = seasonal_beats[:1]

    trends = sorted(
        category.get("trend_signals") or [],
        key=lambda t: float(t.get("delta_yoy", 0)),
        reverse=True,
    )[:3]

    payload = trigger.get("payload") or {}
    is_placeholder = bool(payload.get("placeholder"))

    recipient_info = resolve_customer_recipient(customer)
    is_customer_scope = customer is not None or trigger.get("scope") == "customer"
    send_as = "merchant_on_behalf" if is_customer_scope else "vera"

    # Determine language target cleanly
    m_langs = [str(x) for x in (ident.get("languages") or ["en"])]
    if is_customer_scope and customer:
        lang_pref = str(recipient_info.get("language_pref") or "en")
        language_target = lang_pref
    else:
        hist_text = " ".join(str(h.get("body", "")) for h in history if h.get("from") == "merchant").lower()
        hindi_cues = any(
            w in hist_text
            for w in ("hai", "hain", "mujhe", "karo", "chahiye", "apke", "aap", "nahi", "haan", "theek")
        )
        if hindi_cues:
            language_target = "hi-en mix"
        else:
            language_target = "en"

    # Build strict grounding rules
    missing_rules: list[str] = [
        "NEVER include any URL (http://, https://, www.) in the body.",
        "NEVER expose internal identifiers or snake_case tokens (like ctr_below_peer_median, lapsed_soft, stale_posts).",
        "NEVER fabricate numbers, percentages, trial sizes, dates, competitor names, or active offers not present in the contexts.",
    ]
    if not active_offers:
        missing_rules.append(
            "Merchant has NO active live offers right now. Do NOT claim they are currently running an offer; "
            "if suggesting one from suggested_category_offers, explicitly frame it as a proposal/draft."
        )
    if is_customer_scope:
        if not payload.get("available_slots") and not payload.get("next_session_options"):
            missing_rules.append(
                "NO exact appointment date/time slots are in the trigger payload. "
                "Do NOT invent specific dates or times (like 'Wed 5 Nov 6pm'); instead reference their preferred slot window "
                f"({(customer or {}).get('preferences', {}).get('preferred_slots', 'preferred timing')}) and ask what time works."
            )
    if is_placeholder:
        missing_rules.append(
            "Trigger payload is minimal (placeholder=True). Anchor specificity on REAL facts from merchant.performance, "
            "peer_comparisons, active/suggested offers, matched_digest_item, seasonal_beats_now, or customer.relationship."
        )

    allowed_numbers = _extract_allowed_numbers(
        category, merchant, trigger, customer, matched_digest, new_digest_items, active_seasonal, trends, peer_comparisons, perf_shift_summary
    )

    return VerifiedFactsLedger(
        category_slug=cat_slug,
        category_display=str(category.get("display_name") or cat_slug),
        voice=voice,
        merchant_id=str(merchant.get("merchant_id") or trigger.get("merchant_id") or ""),
        business_name=biz_name,
        owner_first_name=owner_first,
        city=city,
        locality=locality,
        verified_gbp=bool(ident.get("verified", True)),
        established_year=int(established_year) if established_year else None,
        merchant_languages=m_langs,
        subscription=sub,
        performance=perf,
        peer_stats=peer,
        peer_comparisons=peer_comparisons,
        active_offers=active_offers,
        expired_offers=expired_offers,
        suggested_catalog_offers=suggested_catalog,
        customer_aggregate=merchant.get("customer_aggregate") or {},
        review_themes=merchant.get("review_themes") or [],
        humanized_signals=humanized_signals,
        history_focus=history_focus,
        history_prior_vera_bodies=history_prior_vera_bodies,
        forbidden_jargon=forbidden_jargon,
        trigger_id=str(trigger.get("id") or ""),
        trigger_kind=str(trigger.get("kind") or "general"),
        trigger_scope=str(trigger.get("scope") or ("customer" if is_customer_scope else "merchant")),
        trigger_source=str(trigger.get("source") or "internal"),
        trigger_urgency=int(trigger.get("urgency") or 2),
        trigger_payload=payload,
        is_placeholder_trigger=is_placeholder,
        matched_digest_item=matched_digest,
        newly_injected_digest_items=new_digest_items,
        active_seasonal_beats=active_seasonal,
        top_trend_signals=trends,
        patient_content_library=p_lib,
        matched_patient_content=matched_p_content,
        patient_content_matches_history=p_matches_hist,
        previous_performance=previous_performance,
        perf_shift_summary=perf_shift_summary,
        customer=customer,
        recipient_info=recipient_info,
        now_iso=now_str,
        now_day_of_week=day_of_week,
        send_as=send_as,
        language_target=language_target,
        missing_facts_rules=missing_rules,
        allowed_numbers=allowed_numbers,
    )


def _extract_allowed_numbers(*objs: Any) -> set[str]:
    """Collect every numeric token present across the verified inputs + computed comparisons."""
    blob = repr(objs)
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", blob))
    # Also add integer/rounded forms for computed percentages (e.g., 0.021 -> 2.1, 0.30 -> 30)
    extra: set[str] = set()
    for n in nums:
        clean = n.replace(",", "")
        extra.add(clean)
        try:
            f = float(clean)
            if 0 < abs(f) < 1:
                extra.add(f"{f * 100:.0f}")
                extra.add(f"{f * 100:.1f}")
            extra.add(f"{f:.0f}")
        except ValueError:
            pass
    # Also permit derived differences from verified payload/perf/peer metrics (e.g., milestone gap)
    try:
        cat, merch, trig = objs[0], objs[1], objs[2]
        t_pay = (trig or {}).get("payload") or {}
        if t_pay.get("milestone_value") is not None and t_pay.get("value_now") is not None:
            extra.add(str(abs(int(t_pay["milestone_value"]) - int(t_pay["value_now"]))))
        perf = (merch or {}).get("performance") or {}
        peer = (cat or {}).get("peer_stats") or {}
        if perf.get("calls") is not None and peer.get("avg_calls_30d") is not None:
            extra.add(str(abs(int(perf["calls"]) - int(peer["avg_calls_30d"]))))
        if perf.get("views") is not None and peer.get("avg_views_30d") is not None:
            extra.add(str(abs(int(perf["views"]) - int(peer["avg_views_30d"]))))
    except Exception:
        pass
    # Benign conversational micro-effort / choice numbers always allowed ("1", "2", "3", "5", "10", "24", "48", "90")
    extra.update({"1", "2", "3", "4", "5", "7", "10", "15", "24", "30", "48", "60", "90"})
    return nums | extra
