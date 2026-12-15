"""Optional multi-turn handler interface matching challenge-brief.md §7.4."""

from __future__ import annotations

import asyncio
from typing import Any

from vera_bot.config import get_settings
from vera_bot.llm_client import AsyncLLMClient
from vera_bot.models import ReplyRequest
from vera_bot.reply_engine import handle_reply
from vera_bot.store import ConversationState, StateStore


def respond(state: dict[str, Any], merchant_message: str) -> dict[str, Any]:
    """Respond to an inbound merchant/customer message given conversation state dicts."""

    async def _run() -> dict[str, Any]:
        cfg = get_settings()
        store = StateStore(db_path=":memory:")
        llm = AsyncLLMClient(cfg) if cfg.llm_enabled else None
        try:
            if state.get("category"):
                slug = state["category"].get("slug", "general")
                store.push_context("category", slug, 1, state["category"])
            if state.get("merchant"):
                mid = state["merchant"].get("merchant_id", "m_unknown")
                store.push_context("merchant", mid, 1, state["merchant"])
            if state.get("customer"):
                cid = state["customer"].get("customer_id", "c_unknown")
                store.push_context("customer", cid, 1, state["customer"])
            if state.get("trigger"):
                tid = state["trigger"].get("id", "trg_unknown")
                store.push_context("trigger", tid, 1, state["trigger"])

            conv_id = str(state.get("conversation_id") or "conv_local")
            mid = state.get("merchant_id") or (state.get("merchant") or {}).get("merchant_id") or "m_unknown"
            cid = state.get("customer_id") or (state.get("customer") or {}).get("customer_id")
            if state.get("trigger") or state.get("turns"):
                store.save_conversation(
                    ConversationState(
                        conversation_id=conv_id,
                        merchant_id=mid,
                        customer_id=cid,
                        trigger_id=(state.get("trigger") or {}).get("id"),
                        trigger_kind=(state.get("trigger") or {}).get("kind"),
                        send_as="merchant_on_behalf" if cid else "vera",
                        turns=list(state.get("turns") or []),
                    )
                )

            req = ReplyRequest(
                conversation_id=conv_id,
                merchant_id=mid,
                customer_id=cid,
                from_role=str(state.get("from_role") or "merchant"),
                message=merchant_message,
                received_at=state.get("received_at"),
                turn_number=int(state.get("turn_number") or 2),
            )
            res = await handle_reply(store=store, req=req, llm=llm)
            return res.model_dump(exclude_none=True)
        finally:
            if llm:
                await llm.close()
            store.close()

    return asyncio.run(_run())
