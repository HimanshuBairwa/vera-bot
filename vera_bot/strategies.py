"""Trigger Strategy Router — maps every trigger kind to domain playbooks & levers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .facts_synthesizer import VerifiedFactsLedger


@dataclass(frozen=True)
class StrategyPlaybook:
    family: str
    template_name: str
    recommended_cta: str
    compulsion_levers: list[str]
    strategic_angle: str
    max_target_chars: int = 380


def select_strategy(ledger: VerifiedFactsLedger) -> StrategyPlaybook:
    """Choose the highest-leverage strategy playbook based on trigger kind + context nuance."""
    kind = ledger.trigger_kind
    payload = ledger.trigger_payload
    is_cust = ledger.send_as == "merchant_on_behalf"

    # Customer-facing strategies
    if is_cust:
        if kind == "recall_due":
            has_slots = bool(payload.get("available_slots"))
            return StrategyPlaybook(
                family="customer_recall",
                template_name="merchant_recall_reminder_v1",
                recommended_cta="multi_choice_slot" if has_slots else "open_ended",
                compulsion_levers=["relationship_continuity", "active_offer_anchor", "low_friction_slot_choice"],
                strategic_angle=(
                    "Speak strictly AS the clinic/business (never mention Vera). Reference their last visit/service "
                    "and recall window. Use the merchant's REAL active offer if available; if exact slots exist in "
                    "trigger payload, offer Reply 1 / Reply 2 / other time; if no exact slots exist, offer their "
                    "preferred slot window without inventing dates."
                ),
            )
        if kind == "chronic_refill_due":
            return StrategyPlaybook(
                family="customer_refill",
                template_name="merchant_chronic_refill_v1",
                recommended_cta="binary_confirm_cancel",
                compulsion_levers=["exact_molecule_precision", "stockout_loss_aversion", "zero_friction_confirm"],
                strategic_angle=(
                    "Trustworthy, respectful pharmacy refill check. If recipient mode is family_son, greet with "
                    "'Namaste' and refer respectfully to the patient (e.g. 'Sharma ji'). List exact molecules and "
                    "run-out date from context, apply any active senior/delivery offer, and give a crisp Reply CONFIRM CTA."
                ),
            )
        if kind == "wedding_package_followup":
            return StrategyPlaybook(
                family="customer_bridal",
                template_name="merchant_bridal_followup_v1",
                recommended_cta="binary_yes_no",
                compulsion_levers=["countdown_specificity", "trial_continuity", "preferred_slot_match"],
                strategic_angle=(
                    "Warm, celebratory yet grounded salon follow-up referencing their bridal trial date and exact "
                    "days-to-wedding countdown. Mention ONLY verified active offers or propose the skin-prep next step "
                    "without fabricating package prices not in context. End with a single binary booking question."
                ),
            )
        if kind in ("customer_lapsed_soft", "customer_lapsed_hard"):
            return StrategyPlaybook(
                family="customer_winback",
                template_name="merchant_winback_v1",
                recommended_cta="binary_yes_no",
                compulsion_levers=["zero_shame_empathy", "past_goal_personalization", "no_commitment_trial"],
                strategic_angle=(
                    "Warm, zero-guilt re-engagement. Acknowledge time since last visit without shaming, connect directly "
                    "to their past focus/favourite dish/services_received and a REAL active merchant offer, and end "
                    "with a low-pressure binary invite ('no commitment')."
                ),
            )
        if kind == "trial_followup":
            return StrategyPlaybook(
                family="customer_trial_followup",
                template_name="merchant_trial_followup_v1",
                recommended_cta="binary_yes_no",
                compulsion_levers=["parent_or_member_warmth", "next_session_anchor", "low_friction_reply"],
                strategic_angle=(
                    "If recipient mode is parent, address the parent by name and refer to their child warmly. Reference "
                    "the trial date and real next_session_options (if provided) or preferred timing, plus any active offer."
                ),
            )
        if kind == "appointment_tomorrow":
            return StrategyPlaybook(
                family="customer_appointment",
                template_name="merchant_appt_reminder_v1",
                recommended_cta="binary_confirm_cancel",
                compulsion_levers=["schedule_clarity", "no_surprise_prep", "binary_confirm"],
                strategic_angle=(
                    "Crisp, friendly reminder for tomorrow's appointment matching their preferred channel/language and "
                    "business locality. Ask for simple CONFIRM or reschedule."
                ),
            )
        return StrategyPlaybook(
            family="customer_general",
            template_name="merchant_customer_update_v1",
            recommended_cta="open_ended",
            compulsion_levers=["relationship_memory", "active_offer_relevance", "low_friction_ask"],
            strategic_angle=(
                "Speak strictly as the merchant, honor customer language_pref and relationship history, "
                "and offer one clear, helpful next step."
            ),
        )

    # Merchant-facing strategies (send_as = "vera")
    if kind in ("research_digest", "regulation_change", "cde_opportunity"):
        return StrategyPlaybook(
            family=kind,
            template_name=f"vera_{kind}_v1",
            recommended_cta="binary_yes_no" if kind != "research_digest" else "open_ended",
            compulsion_levers=["exact_source_citation", "merchant_cohort_fit", "effort_externalization"],
            strategic_angle=(
                "Cite the source, circular, trial sample size, or deadline conversationally in natural WhatsApp prose "
                "(NEVER write robotic parenthetical paper headers like '(p.14, trial N=2100)'). Always include exact "
                "merchant cohort counts (e.g. '124 high-risk adult patients') if present and matched_patient_content "
                "for their recent history focus, offering a ready patient/SOP draft."
            ),
        )

    if kind == "supply_alert":
        return StrategyPlaybook(
            family="supply_alert",
            template_name="vera_supply_alert_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["batch_urgency", "bounded_risk_clarity", "derived_patient_count"],
            strategic_angle=(
                "Calm, trustworthy pharmacist-to-partner alert naming their business_name, exact molecule, manufacturer, "
                "and affected batch codes from context. Strictly preserve the clinical framing in matched_digest_item "
                "(e.g., if it states sub-potency with 'no safety risk beyond suboptimal LDL control', NEVER call it a "
                "critical 'safety alert' or invent regulator names like CDSCO/FDA unless present in context). Tie to "
                "chronic_rx_count and offer to draft patient replacement steps."
            ),
        )

    if kind == "ipl_match_today":
        is_weeknight = payload.get("is_weeknight")
        return StrategyPlaybook(
            family="contrarian_event",
            template_name="vera_ipl_match_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["contrarian_data_insight", "loss_aversion", "active_offer_leverage"],
            strategic_angle=(
                "Interpret the match day using category digest intelligence! Never invent source labels like 'magicpin data'. "
                + (
                    "This is a WEEKEND/Saturday match (is_weeknight=false): Saturday IPL shifts orders to "
                    "home-watch parties and cuts dine-in restaurant covers ~12%! Advise SKIPPING a dine-in push tonight "
                    "and explicitly name their active_offers_live_now item (if present) or top catalog offer adapted as a delivery special."
                    if is_weeknight is False
                    else "Check whether it is a weeknight (+18% covers opportunity) or weekend (-12% dine-in shift) "
                    "against the category digest and pair with their specific active offer + quick creative draft."
                )
            ),
        )

    if kind in ("festival_upcoming", "category_seasonal", "weather_heatwave", "local_news_event", "category_trend_movement"):
        return StrategyPlaybook(
            family="seasonal_trend_intel",
            template_name=f"vera_{kind}_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["timely_demand_data", "merchant_offer_tie_in", "ready_to_launch_execution"],
            strategic_angle=(
                "Anchor on exact seasonal demand shifts, percentages, or event timing from trigger + category digest/"
                "seasonal_beats. Connect to the merchant's existing live offers (or propose one from offer_catalog "
                "explicitly as a new draft if none are live) and offer a 1-step launch."
            ),
        )

    if kind == "seasonal_perf_dip":
        return StrategyPlaybook(
            family="seasonal_reframe",
            template_name="vera_seasonal_dip_reframe_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["anxiety_preemption", "peer_benchmark_reframe", "retention_pivot"],
            strategic_angle=(
                "Reassure the owner first! Cite their exact 7d dip alongside the category digest/seasonal beat proving "
                "this April-June lull is normal across metro peers, advise saving ad spend for peak season, and pivot "
                "to retaining their exact active member count."
            ),
        )

    if kind == "perf_dip":
        return StrategyPlaybook(
            family="perf_diagnostic",
            template_name="vera_perf_dip_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["loss_aversion", "peer_gap_specificity", "effort_externalization"],
            strategic_angle=(
                "Lead with the exact metric drop (7d delta + baseline + peer comparison) without sounding alarming. "
                "Pinpoint the clearest root cause in their signals (e.g. unverified GBP, stale posts, zero active offers) "
                "and offer one concrete fix Vera can execute immediately."
            ),
        )

    if kind in ("perf_spike", "milestone_reached"):
        return StrategyPlaybook(
            family="momentum_leverage",
            template_name=f"vera_{kind}_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["social_proof_pride", "momentum_capture", "low_friction_next_step"],
            strategic_angle=(
                "Celebrate the specific verified milestone or growth spike with exact numbers and driver, then channel "
                "that momentum into one high-ROI action (e.g. review push to cross the milestone or doubling down on the winning post)."
            ),
        )

    if kind == "review_theme_emerged":
        return StrategyPlaybook(
            family="reputation_insight",
            template_name="vera_review_theme_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["customer_quote_specificity", "operational_empathy", "ready_response_draft"],
            strategic_angle=(
                "Surface the exact review count and theme (quoting common_quote if present) constructively like a partner, "
                "balanced with any positive review strength if available, and offer a practical fix (e.g. wait-time expectation post or reply template)."
            ),
        )

    if kind == "competitor_opened":
        return StrategyPlaybook(
            family="competitor_intel",
            template_name="vera_competitor_opened_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["voyeur_curiosity", "local_positioning", "defensive_differentiation"],
            strategic_angle=(
                "Share the concrete competitor detail from trigger payload calmly (name, distance, offer if provided; "
                "never invent if absent) and contrast with the merchant's own locality strength/active offers/rating. "
                "Suggest a smart positioning angle rather than a race-to-the-bottom price war."
            ),
        )

    if kind == "active_planning_intent":
        return StrategyPlaybook(
            family="active_planning",
            template_name="vera_active_planning_v1",
            recommended_cta="binary_confirm_cancel",
            compulsion_levers=["complete_drafted_artifact", "zero_homework", "immediate_execution"],
            strategic_angle=(
                "The merchant ALREADY expressed intent to plan! Do NOT ask qualifying questions or ask 'Shall I confirm?'. "
                "Immediately deliver a concrete, structured starter draft tailored strictly to their business, locality, "
                "and VERIFIED active_offers_live_now / suggested_category_offers (NEVER invent unverified dishes, food items, "
                "or discounted prices). End with 'Reply CONFIRM to set this live, or tell me any edit.'"
            ),
            max_target_chars=520,
        )

    if kind == "curious_ask_due":
        return StrategyPlaybook(
            family="curious_ask",
            template_name="vera_curious_ask_v1",
            recommended_cta="open_ended",
            compulsion_levers=["asking_the_merchant", "educated_category_guess", "reciprocity_draft"],
            strategic_angle=(
                "Warm peer check-in! Ask what single service/dish/treatment customers are asking for most this week, "
                "anchor with a smart guess from their category trend_signals or active offers, and promise to turn "
                "their 1-line reply into a ready Google Post + customer WhatsApp reply."
            ),
        )

    if kind in ("renewal_due", "winback_eligible", "dormant_with_vera", "gbp_unverified"):
        return StrategyPlaybook(
            family=kind,
            template_name=f"vera_{kind}_v1",
            recommended_cta="binary_yes_no",
            compulsion_levers=["loss_aversion", "value_proof_numbers", "frictionless_next_step"],
            strategic_angle=(
                "Never guilt-trip or sound like an automated billing robot. Lead with specific missed opportunity or "
                "account performance numbers (views, lapsed customers, estimated uplift for GBP verification), honor "
                "plan/days status truthfully, and offer one 2-minute step Vera handles for them."
            ),
        )

    return StrategyPlaybook(
        family="general_merchant",
        template_name="vera_general_nudge_v1",
        recommended_cta="open_ended",
        compulsion_levers=["verified_metric_anchor", "peer_comparison", "single_low_friction_cta"],
        strategic_angle=(
            "Lead with the single sharpest verified insight from merchant performance vs peers + current seasonal/digest "
            "context, and close with one clear low-friction ask."
        ),
    )
