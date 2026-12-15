"""Challenge entrypoint supporting both `uvicorn bot:app` and `compose(...)`."""

from __future__ import annotations

import asyncio
from typing import Any

from vera_bot.composer import compose_message
from vera_bot.config import get_settings
from vera_bot.guardrails import validate_and_repair
from vera_bot.llm_client import AsyncLLMClient
from vera_bot.main import create_app
from vera_bot.models import normalize_category_payload, normalize_trigger_payload

app = create_app()


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic composition interface matching challenge-brief.md §7.1."""
    cat_norm = normalize_category_payload(category)
    trg_norm = normalize_trigger_payload(trigger)

    async def _run() -> dict[str, Any]:
        cfg = get_settings()
        llm = AsyncLLMClient(cfg) if cfg.llm_enabled else None
        try:
            raw, ledger, playbook = await compose_message(
                category=cat_norm,
                merchant=merchant,
                trigger=trg_norm,
                customer=customer,
                llm=llm,
            )
            final = await validate_and_repair(raw, ledger, playbook, llm=llm)
            return {
                "body": final["body"],
                "cta": final["cta"],
                "send_as": ledger.send_as,
                "suppression_key": str(trg_norm.get("suppression_key") or ""),
                "rationale": final["rationale"],
                "template_name": final["template_name"],
                "template_params": final["template_params"],
            }
        finally:
            if llm:
                await llm.close()

    return asyncio.run(_run())
