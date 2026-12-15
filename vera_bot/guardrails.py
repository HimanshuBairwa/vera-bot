"""Post-composition deterministic guardrails (Zero URLs, Zero Slop, Grounding, Anti-Repetition)."""

from __future__ import annotations

import difflib
import json
import re
from typing import Any

from .composer import SYSTEM_PROMPT, compose_deterministic
from .facts_synthesizer import VerifiedFactsLedger
from .llm_client import AsyncLLMClient
from .models import VALID_CTAS
from .strategies import StrategyPlaybook

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|in|org|net|io|co\.in|ly|me)(?:/\S*)?)",
    re.IGNORECASE,
)

KEYCAP_EMOJI_RE = re.compile(r"([0-9#*])\ufe0f?\u20e3")

AI_SLOP_PHRASES = [
    "hope this message finds you well",
    "hope you are doing well",
    "hope you're doing well",
    "i'm reaching out",
    "i am reaching out",
    "reaching out today",
    "exciting news",
    "unlock your",
    "elevate your",
    "game-changer",
    "game changer",
    "seamlessly",
    "synergy",
    "boost your sales",
    "skyrocket",
    "delve into",
    "amazing opportunity",
    "leverage our",
]

QUALIFYING_PHRASES = [
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
    "could you tell",
    "could you share",
    "what kind of",
    "which one would you",
    "should i draft",
    "want me to draft",
]

SAFE_GENERIC_NUMBERS = {
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "15", "20", "24", "30", "48", "60", "90"
}


def _norm_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def _clean_taboo(taboo: str) -> str:
    return re.sub(r"\s*\([^)]*\)$", "", taboo).strip().lower()


def _is_similar_body(candidate: str, prior_bodies: list[str]) -> bool:
    cand_norm = _norm_text(candidate)
    if not cand_norm:
        return False
    for old in prior_bodies:
        old_norm = _norm_text(old)
        if not old_norm:
            continue
        if cand_norm == old_norm:
            return True
        if difflib.SequenceMatcher(None, cand_norm, old_norm).ratio() >= 0.88:
            return True
    return False


def audit_message(
    body: str,
    ledger: VerifiedFactsLedger,
    avoid_bodies: list[str] | None = None,
    forbid_qualifying: bool = False,
    check_numbers: bool = True,
) -> list[str]:
    """Return list of guardrail violation descriptions (empty = clean pass)."""
    violations: list[str] = []
    text = body.strip()
    if not text:
        return ["empty_body"]

    low = text.lower()

    if URL_RE.search(text):
        violations.append("url_present: Meta/judge penalizes URLs (-3)")

    for slop in AI_SLOP_PHRASES:
        if slop in low:
            violations.append(f"ai_slop:{slop}")

    for raw_taboo in ledger.voice.get("vocab_taboo") or []:
        t = _clean_taboo(str(raw_taboo))
        if t and re.search(rf"\b{re.escape(t)}\b", low):
            violations.append(f"category_taboo:{t}")

    for jarg in ledger.forbidden_jargon:
        if jarg and re.search(rf"\b{re.escape(jarg.lower())}\b", low):
            violations.append(f"internal_jargon:{jarg}")

    # Catch stray multi-underscore internal identifiers
    for snake in re.findall(r"\b[a-z]+_[a-z]+_[a-z0-9_]+\b", low):
        violations.append(f"snake_case_jargon:{snake}")

    if ledger.send_as == "merchant_on_behalf":
        if re.search(r"\bvera\b", low) or re.search(r"\bmagicpin\b", low):
            violations.append("customer_leak: mentioned Vera/magicpin in merchant_on_behalf message")
        biz_tokens = [
            w for w in re.findall(r"[a-z0-9]+", ledger.business_name.lower())
            if len(w) >= 4 and w not in {"clinic", "salon", "dental", "studio", "fitness", "pharmacy", "cafe", "restaurant"}
        ]
        if biz_tokens and not any(tok in low for tok in biz_tokens):
            violations.append("customer_missing_business_identity")
    elif ledger.category_slug == "dentists" and ledger.owner_first_name:
        if "dr." not in low and "dr " not in low:
            violations.append("missing_dr_prefix_for_dentist")

    if ledger.trigger_kind == "supply_alert":
        ctx_blob = json.dumps({"digest": ledger.matched_digest_item, "payload": ledger.trigger_payload}).lower()
        for reg in ("cdsco", "fda"):
            if re.search(rf"\b{reg}\b", low) and reg not in ctx_blob:
                violations.append(f"unverified_regulator:{reg}")
        if "no safety risk" in ctx_blob and "safety alert" in low:
            violations.append("clinical_overstatement:safety_alert_contradicts_no_safety_risk")

    if ledger.trigger_kind in ("research_digest", "regulation_change", "cde_opportunity") and ledger.matched_digest_item:
        src = str(ledger.matched_digest_item.get("source") or "").split(",")[0].strip().lower()
        if src:
            first_word = src.split()[0]
            stop_words = {"of", "in", "by", "on", "to", "the", "and", "for", "at"}
            acronym = "".join(w[0] for w in src.split() if len(w) > 2 and w not in stop_words)
            if first_word not in low and (len(acronym) < 2 or acronym not in low):
                violations.append(f"missing_source_citation:{src}")

    if forbid_qualifying:
        for q in QUALIFYING_PHRASES:
            if q in low:
                violations.append(f"qualifying_after_commitment:{q}")

    if check_numbers:
        # Check numbers attached to %, ₹, Rs, or >= 3 digits / decimals against verified ledger
        for match in re.finditer(r"(?:₹\s*|rs\.?\s*)?(\d+(?:[.,]\d+)?)\s*%?", low):
            token = match.group(1).replace(",", "")
            if token in SAFE_GENERIC_NUMBERS or token in ledger.allowed_numbers:
                continue
            # Also allow time formats like 7:30 or 6:30 or single day numbers 1-31
            try:
                num_val = float(token)
                if num_val <= 31 and float(int(num_val)) == num_val:
                    continue
            except ValueError:
                pass
            violations.append(f"ungrounded_number:{match.group(0).strip()}")

    if avoid_bodies and _is_similar_body(text, avoid_bodies):
        violations.append("repetition: too similar or identical to a prior message")

    return violations


def sanitize_body(body: str) -> str:
    """Apply safe cosmetic cleanup without altering factual content."""
    cleaned = URL_RE.sub("", body)
    cleaned = KEYCAP_EMOJI_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace(" (numbers in alert)", "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def sanitize_template_params(params: list[Any], fallback_values: list[str]) -> list[str]:
    clean = [str(p).strip() for p in (params or []) if str(p).strip() and str(p).strip() != "..."]
    if not clean:
        clean = [v for v in fallback_values if v]
    return clean[:6]


async def validate_and_repair(
    draft: dict[str, Any],
    ledger: VerifiedFactsLedger,
    playbook: StrategyPlaybook,
    llm: AsyncLLMClient | None = None,
    avoid_bodies: list[str] | None = None,
    allow_repair_llm: bool = True,
    batch_slot: int = 0,
) -> dict[str, Any]:
    """Enforce zero penalties on composed outbound messages; repair or fall back deterministically."""
    body = sanitize_body(str(draft.get("body") or ""))
    cta = str(draft.get("cta") or playbook.recommended_cta)
    if cta not in VALID_CTAS:
        cta = playbook.recommended_cta

    violations = audit_message(body, ledger, avoid_bodies=avoid_bodies, check_numbers=True)

    # Try 1 focused LLM repair pass if enabled and budget allows
    if violations and allow_repair_llm and llm and llm.settings.llm_enabled and not llm.is_circuit_open():
        repair_prompt = (
            "Your previous draft failed strict validation checks:\n"
            + "\n".join(f"- {v}" for v in violations)
            + "\n\nRewrite the WhatsApp message fixing ALL issues above while staying strictly grounded "
            "in the Verified Facts Ledger. Keep it warm, natural, and concise.\n"
            + json.dumps(
                {
                    "previous_body": body,
                    "verified_facts_ledger": ledger.to_prompt_dict(),
                    "recommended_cta": playbook.recommended_cta,
                },
                ensure_ascii=False,
            )
        )
        repaired = await llm.complete_json(SYSTEM_PROMPT, repair_prompt, timeout=6.0)
        if repaired and isinstance(repaired.get("body"), str):
            cand_body = sanitize_body(repaired["body"])
            cand_violations = audit_message(cand_body, ledger, avoid_bodies=avoid_bodies, check_numbers=True)
            if not cand_violations:
                body = cand_body
                if repaired.get("cta") in VALID_CTAS:
                    cta = repaired["cta"]
                draft["template_params"] = repaired.get("template_params") or draft.get("template_params")
                draft["rationale"] = repaired.get("rationale") or draft.get("rationale")
                violations = []

    # Deterministic fallback if LLM draft still has violations
    if violations:
        det = compose_deterministic(ledger, playbook, batch_slot=batch_slot)
        det_body = sanitize_body(det["body"])
        # If even deterministic matched avoid_bodies (e.g., re-tick), append non-repetitive angle
        if avoid_bodies and _is_similar_body(det_body, avoid_bodies):
            det_body = _vary_body_deterministically(det_body, ledger, len(avoid_bodies))
        body = det_body
        cta = det["cta"]
        draft["template_params"] = det.get("template_params")
        draft["rationale"] = det.get("rationale")

    # Final hard strip guarantees
    body = sanitize_body(body)
    fallback_params = [
        ledger.owner_first_name or ledger.business_name,
        ledger.business_name,
        ledger.trigger_kind.replace("_", " "),
    ]
    params = sanitize_template_params(draft.get("template_params") or [], fallback_params)
    rationale = str(draft.get("rationale") or f"Grounded {ledger.trigger_kind} composition for {ledger.business_name}.").strip()

    return {
        "body": body,
        "cta": cta,
        "template_name": playbook.template_name,
        "template_params": params,
        "rationale": rationale,
    }


def _vary_body_deterministically(body: str, ledger: VerifiedFactsLedger, attempt: int) -> str:
    """Ensure no verbatim repeat if same conversation somehow receives a second composition."""
    suffixes = [
        " Let me know if you want me to handle this today.",
        " Happy to send the ready draft whenever you give the nod.",
        f" Just say YES to proceed for {ledger.business_name}.",
    ]
    return body.rstrip() + suffixes[attempt % len(suffixes)]
