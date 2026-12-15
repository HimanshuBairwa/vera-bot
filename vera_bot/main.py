"""FastAPI HTTP server implementing all 5 magicpin AI Challenge endpoints + /v1/teardown."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .composer import compose_deterministic, compose_message
from .config import Settings, get_settings
from .facts_synthesizer import build_facts_ledger
from .guardrails import sanitize_body, validate_and_repair
from .llm_client import AsyncLLMClient
from .models import (
    VALID_SCOPES,
    ContextPushRequest,
    ReplyRequest,
    ReplyResponse,
    TickAction,
    TickRequest,
    TickResponse,
    utc_now_iso,
)
from .reply_engine import handle_reply
from .store import ConversationState, StateStore
from .strategies import select_strategy
from .triage import CandidateTrigger, triage_triggers


def _make_conversation_id(cand: CandidateTrigger) -> str:
    cid_part = f"_{cand.customer['customer_id']}" if cand.customer else ""
    return f"conv_{cand.merchant['merchant_id']}_{cand.trigger_id}{cid_part}"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    store = StateStore(db_path=cfg.db_path, reset_on_start=cfg.reset_on_start)
    llm = AsyncLLMClient(cfg)
    start_time = time.monotonic()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await llm.close()
        store.close()

    app = FastAPI(
        title="Vera 2.0 — magicpin AI Challenge Bot",
        version=cfg.version,
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.llm = llm
    app.state.settings = cfg

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        if request.url.path.rstrip("/") == "/v1/context":
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "malformed_request",
                    "details": str(exc.errors()[:3]),
                },
            )
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.api_route("/", methods=["GET", "HEAD"])
    async def root():
        return {"status": "ok", "service": "vera-bot", "version": cfg.version}

    @app.api_route("/v1/healthz", methods=["GET", "HEAD"])
    async def healthz():
        return {
            "status": "ok",
            "uptime_seconds": int(time.monotonic() - start_time),
            "contexts_loaded": store.counts(),
        }

    @app.get("/v1/metadata")
    async def metadata():
        return {
            "team_name": cfg.team_name,
            "team_members": cfg.team_members,
            "model": cfg.active_model_label,
            "approach": cfg.approach,
            "contact_email": cfg.contact_email,
            "version": cfg.version,
            "submitted_at": cfg.submitted_at,
        }

    @app.post("/v1/context")
    async def push_context(req: ContextPushRequest):
        if req.scope not in VALID_SCOPES:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_scope",
                    "details": f"scope must be one of {sorted(VALID_SCOPES)}, got '{req.scope}'",
                },
            )
        if not req.context_id.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_context_id",
                    "details": "context_id must be non-empty",
                },
            )
        if req.version < 1:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_version",
                    "details": "version must be >= 1",
                },
            )

        accepted, ver_now, stored_at = store.push_context(
            scope=req.scope,
            context_id=req.context_id,
            version=req.version,
            payload=req.payload,
            delivered_at=req.delivered_at,
        )
        if not accepted:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": ver_now,
                },
            )

        return {
            "accepted": True,
            "ack_id": f"ack_{req.context_id}_v{ver_now}",
            "stored_at": stored_at,
        }

    @app.post("/v1/tick", response_model=TickResponse)
    async def tick(req: TickRequest):
        candidates, _skipped = triage_triggers(
            store=store,
            available_triggers=req.available_triggers,
            now_iso=req.now,
            max_actions=cfg.max_actions_per_tick,
        )
        if not candidates:
            return TickResponse(actions=[])

        tick_start = time.monotonic()
        sem = asyncio.Semaphore(cfg.max_llm_concurrency)
        merchant_batch_idx: dict[str, int] = {}
        assigned_slots: list[tuple[CandidateTrigger, int]] = []
        for c in candidates:
            mid = c.merchant["merchant_id"]
            slot = merchant_batch_idx.get(mid, 0)
            merchant_batch_idx[mid] = slot + 1
            assigned_slots.append((c, slot))

        async def _compose_one(cand: CandidateTrigger, batch_slot: int) -> TickAction | None:
            mid = cand.merchant["merchant_id"]
            cat_slug = cand.merchant.get("category_slug", "")
            cat_rec = store.get_context_record("category", cat_slug)
            m_rec = store.get_context_record("merchant", mid)
            ms = store.get_or_create_merchant_state(mid)
            new_digest_ids = cat_rec.new_digest_ids if cat_rec else []
            prev_perf = m_rec.previous_performance if m_rec else None

            conv_id = _make_conversation_id(cand)
            suffix = 2
            while store.conversation_exists(conv_id):
                conv_id = f"{_make_conversation_id(cand)}_{suffix}"
                suffix += 1

            async with sem:
                elapsed = time.monotonic() - tick_start
                remaining = cfg.tick_deadline_seconds - elapsed
                use_llm = llm if (cfg.llm_enabled and not llm.is_circuit_open() and remaining > 5.0) else None

                raw_draft, ledger, playbook = await compose_message(
                    category=cand.category,
                    merchant=cand.merchant,
                    trigger=cand.trigger,
                    customer=cand.customer,
                    llm=use_llm,
                    now_iso=req.now,
                    new_digest_ids=new_digest_ids,
                    previous_performance=prev_perf,
                    avoid_bodies=ms.sent_bodies[-10:],
                    batch_slot=batch_slot,
                )
                allow_repair = bool(use_llm and not llm.is_circuit_open() and (cfg.tick_deadline_seconds - (time.monotonic() - tick_start)) > 5.0)
                final = await validate_and_repair(
                    draft=raw_draft,
                    ledger=ledger,
                    playbook=playbook,
                    llm=use_llm,
                    avoid_bodies=ms.sent_bodies[-10:],
                    allow_repair_llm=allow_repair,
                    batch_slot=batch_slot,
                )

            if not final["body"]:
                return None

            supp_key = str(cand.trigger.get("suppression_key") or "")
            send_as = ledger.send_as
            cust_id = cand.customer["customer_id"] if cand.customer else None

            conv = ConversationState(
                conversation_id=conv_id,
                merchant_id=mid,
                customer_id=cust_id,
                trigger_id=cand.trigger_id,
                trigger_kind=cand.trigger.get("kind"),
                send_as=send_as,
                status="active",
                last_cta=final["cta"],
                turns=[
                    {
                        "from": send_as,
                        "body": final["body"],
                        "ts": req.now,
                        "turn_number": 1,
                    }
                ],
            )
            store.save_conversation(conv)
            ms.sent_bodies.append(final["body"])
            store.save_merchant_state(ms)
            if supp_key:
                store.record_suppression(
                    suppression_key=supp_key,
                    merchant_id=mid,
                    trigger_id=cand.trigger_id,
                    fired_at=req.now,
                    expires_at=cand.trigger.get("expires_at"),
                )

            return TickAction(
                conversation_id=conv_id,
                merchant_id=mid,
                customer_id=cust_id,
                send_as=send_as,
                trigger_id=cand.trigger_id,
                template_name=final["template_name"],
                template_params=final["template_params"],
                body=final["body"],
                cta=final["cta"],
                suppression_key=supp_key,
                rationale=final["rationale"],
            )

        try:
            results = await asyncio.wait_for(
                asyncio.gather(*(_compose_one(c, s) for c, s in assigned_slots), return_exceptions=True),
                timeout=cfg.tick_deadline_seconds,
            )
        except asyncio.TimeoutError:
            # Deterministic zero-latency safety fallback if overall batch ever approaches deadline
            results = []
            for cand in candidates:
                ledger = build_facts_ledger(
                    category=cand.category,
                    merchant=cand.merchant,
                    trigger=cand.trigger,
                    customer=cand.customer,
                    now_iso=req.now,
                )
                playbook = select_strategy(ledger)
                det = compose_deterministic(ledger, playbook)
                body = sanitize_body(det["body"])
                conv_id = _make_conversation_id(cand)
                if store.conversation_exists(conv_id):
                    continue
                supp_key = str(cand.trigger.get("suppression_key") or "")
                store.save_conversation(
                    ConversationState(
                        conversation_id=conv_id,
                        merchant_id=cand.merchant["merchant_id"],
                        customer_id=cand.customer["customer_id"] if cand.customer else None,
                        trigger_id=cand.trigger_id,
                        trigger_kind=cand.trigger.get("kind"),
                        send_as=ledger.send_as,
                        status="active",
                        last_cta=det["cta"],
                        turns=[{"from": ledger.send_as, "body": body, "ts": req.now, "turn_number": 1}],
                    )
                )
                if supp_key:
                    store.record_suppression(supp_key, cand.merchant["merchant_id"], cand.trigger_id, req.now, cand.trigger.get("expires_at"))
                results.append(
                    TickAction(
                        conversation_id=conv_id,
                        merchant_id=cand.merchant["merchant_id"],
                        customer_id=cand.customer["customer_id"] if cand.customer else None,
                        send_as=ledger.send_as,
                        trigger_id=cand.trigger_id,
                        template_name=playbook.template_name,
                        template_params=det.get("template_params") or [cand.merchant["identity"]["name"]],
                        body=body,
                        cta=det["cta"],
                        suppression_key=supp_key,
                        rationale=det["rationale"],
                    )
                )

        actions = [r for r in results if isinstance(r, TickAction)]
        return TickResponse(actions=actions[: cfg.max_actions_per_tick])

    @app.post("/v1/reply", response_model=ReplyResponse, response_model_exclude_none=True)
    async def reply(req: ReplyRequest):
        try:
            return await asyncio.wait_for(
                handle_reply(store=store, req=req, llm=llm if cfg.llm_enabled else None),
                timeout=cfg.reply_deadline_seconds,
            )
        except asyncio.TimeoutError:
            return await handle_reply(store=store, req=req, llm=None)

    @app.post("/v1/teardown")
    async def teardown():
        store.teardown()
        return {"status": "ok", "teardown": True, "cleared_at": utc_now_iso()}

    return app
