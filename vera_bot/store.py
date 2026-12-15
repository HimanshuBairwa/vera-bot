"""Thread-safe persistent versioned state store backed by in-memory cache + SQLite WAL."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import (
    normalize_category_payload,
    normalize_trigger_payload,
    parse_iso_dt,
    utc_now_iso,
)


@dataclass
class ContextRecord:
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str | None
    stored_at: str
    new_digest_ids: list[str] = field(default_factory=list)
    previous_performance: dict[str, Any] | None = None
    new_offer_titles: list[str] = field(default_factory=list)
    new_review_themes: list[str] = field(default_factory=list)


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: str
    customer_id: str | None
    trigger_id: str | None
    trigger_kind: str | None
    send_as: str
    status: str = "active"  # active | waiting | ended
    wait_until: str | None = None
    last_cta: str | None = None
    auto_reply_streak: int = 0
    turns: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def bot_bodies(self) -> list[str]:
        return [t["body"] for t in self.turns if t.get("from") in ("vera", "merchant_on_behalf", "bot") and t.get("body")]


@dataclass
class MerchantState:
    merchant_id: str
    suppressed_until: str | None = None
    suppression_reason: str | None = None
    auto_reply_streak: int = 0
    last_auto_reply_norm: str | None = None
    last_auto_reply_at: str | None = None
    sent_bodies: list[str] = field(default_factory=list)


class StateStore:
    """Atomic versioned context store and conversation/suppression state."""

    def __init__(self, db_path: str, reset_on_start: bool = False) -> None:
        self._lock = threading.RLock()
        self._db_path = db_path
        self._in_memory_only = db_path == ":memory:"
        if not self._in_memory_only:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")

        self._contexts: dict[tuple[str, str], ContextRecord] = {}
        self._conversations: dict[str, ConversationState] = {}
        self._merchant_states: dict[str, MerchantState] = {}
        self._suppressions: dict[str, dict[str, Any]] = {}

        self._init_schema()
        if reset_on_start:
            self.teardown()
        else:
            self._load_from_db()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contexts (
                    scope TEXT NOT NULL,
                    context_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    delivered_at TEXT,
                    stored_at TEXT NOT NULL,
                    new_digest_ids_json TEXT NOT NULL DEFAULT '[]',
                    previous_performance_json TEXT,
                    new_offer_titles_json TEXT NOT NULL DEFAULT '[]',
                    new_review_themes_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (scope, context_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    merchant_id TEXT NOT NULL,
                    customer_id TEXT,
                    trigger_id TEXT,
                    trigger_kind TEXT,
                    send_as TEXT NOT NULL,
                    status TEXT NOT NULL,
                    wait_until TEXT,
                    last_cta TEXT,
                    auto_reply_streak INTEGER NOT NULL DEFAULT 0,
                    turns_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS merchant_states (
                    merchant_id TEXT PRIMARY KEY,
                    suppressed_until TEXT,
                    suppression_reason TEXT,
                    auto_reply_streak INTEGER NOT NULL DEFAULT 0,
                    last_auto_reply_norm TEXT,
                    last_auto_reply_at TEXT,
                    sent_bodies_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suppressions (
                    suppression_key TEXT PRIMARY KEY,
                    merchant_id TEXT NOT NULL,
                    trigger_id TEXT NOT NULL,
                    fired_at TEXT NOT NULL,
                    expires_at TEXT
                )
                """
            )

    def _load_from_db(self) -> None:
        with self._lock:
            for row in self._conn.execute(
                "SELECT scope, context_id, version, payload_json, delivered_at, stored_at, new_digest_ids_json, previous_performance_json, new_offer_titles_json, new_review_themes_json FROM contexts"
            ):
                rec = ContextRecord(
                    scope=row[0],
                    context_id=row[1],
                    version=row[2],
                    payload=json.loads(row[3]),
                    delivered_at=row[4],
                    stored_at=row[5],
                    new_digest_ids=json.loads(row[6] or "[]"),
                    previous_performance=json.loads(row[7]) if row[7] else None,
                    new_offer_titles=json.loads(row[8] or "[]"),
                    new_review_themes=json.loads(row[9] or "[]"),
                )
                self._contexts[(rec.scope, rec.context_id)] = rec

            for row in self._conn.execute(
                "SELECT conversation_id, merchant_id, customer_id, trigger_id, trigger_kind, send_as, status, wait_until, last_cta, auto_reply_streak, turns_json, created_at, updated_at FROM conversations"
            ):
                conv = ConversationState(
                    conversation_id=row[0],
                    merchant_id=row[1],
                    customer_id=row[2],
                    trigger_id=row[3],
                    trigger_kind=row[4],
                    send_as=row[5],
                    status=row[6],
                    wait_until=row[7],
                    last_cta=row[8],
                    auto_reply_streak=row[9],
                    turns=json.loads(row[10] or "[]"),
                    created_at=row[11],
                    updated_at=row[12],
                )
                self._conversations[conv.conversation_id] = conv

            for row in self._conn.execute(
                "SELECT merchant_id, suppressed_until, suppression_reason, auto_reply_streak, last_auto_reply_norm, last_auto_reply_at, sent_bodies_json FROM merchant_states"
            ):
                ms = MerchantState(
                    merchant_id=row[0],
                    suppressed_until=row[1],
                    suppression_reason=row[2],
                    auto_reply_streak=row[3],
                    last_auto_reply_norm=row[4],
                    last_auto_reply_at=row[5],
                    sent_bodies=json.loads(row[6] or "[]"),
                )
                self._merchant_states[ms.merchant_id] = ms

            for row in self._conn.execute(
                "SELECT suppression_key, merchant_id, trigger_id, fired_at, expires_at FROM suppressions"
            ):
                self._suppressions[row[0]] = {
                    "suppression_key": row[0],
                    "merchant_id": row[1],
                    "trigger_id": row[2],
                    "fired_at": row[3],
                    "expires_at": row[4],
                }

    def push_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
        delivered_at: str | None = None,
    ) -> tuple[bool, int, str]:
        """Atomically store a higher-version context. Returns (accepted, version_now, stored_at)."""
        with self._lock:
            key = (scope, context_id)
            cur = self._contexts.get(key)
            if cur is not None and cur.version >= version:
                return False, cur.version, cur.stored_at

            normalized = payload
            new_digest_ids: list[str] = []
            previous_perf: dict[str, Any] | None = None
            new_offer_titles: list[str] = []
            new_review_themes: list[str] = []

            if scope == "category":
                normalized = normalize_category_payload(payload)
                if cur is not None:
                    old_ids = {d.get("id") for d in cur.payload.get("digest", []) if d.get("id")}
                    fresh_now = [
                        d.get("id")
                        for d in normalized.get("digest", [])
                        if d.get("id") and d.get("id") not in old_ids
                    ]
                    cur_ids = {d.get("id") for d in normalized.get("digest", []) if d.get("id")}
                    preserved_prior = [did for did in cur.new_digest_ids if did in cur_ids and did not in fresh_now]
                    new_digest_ids = fresh_now + preserved_prior
            elif scope == "trigger":
                normalized = normalize_trigger_payload(payload, context_id=context_id)
            elif scope == "merchant" and cur is not None:
                old_perf = cur.payload.get("performance")
                new_perf = normalized.get("performance")
                if old_perf and new_perf and old_perf != new_perf:
                    previous_perf = old_perf
                old_offers = {o.get("title") for o in (cur.payload.get("offers") or []) if o.get("title")}
                new_offer_titles = [
                    o.get("title")
                    for o in (normalized.get("offers") or [])
                    if o.get("title") and o.get("title") not in old_offers
                ]
                old_themes = {r.get("theme") for r in (cur.payload.get("review_themes") or []) if r.get("theme")}
                new_review_themes = [
                    r.get("theme")
                    for r in (normalized.get("review_themes") or [])
                    if r.get("theme") and r.get("theme") not in old_themes
                ]

            stored_at = utc_now_iso()
            rec = ContextRecord(
                scope=scope,
                context_id=context_id,
                version=version,
                payload=normalized,
                delivered_at=delivered_at,
                stored_at=stored_at,
                new_digest_ids=new_digest_ids,
                previous_performance=previous_perf,
                new_offer_titles=new_offer_titles,
                new_review_themes=new_review_themes,
            )
            self._contexts[key] = rec
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO contexts
                    (scope, context_id, version, payload_json, delivered_at, stored_at, new_digest_ids_json, previous_performance_json, new_offer_titles_json, new_review_themes_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scope,
                        context_id,
                        version,
                        json.dumps(normalized, ensure_ascii=False),
                        delivered_at,
                        stored_at,
                        json.dumps(new_digest_ids),
                        json.dumps(previous_perf) if previous_perf else None,
                        json.dumps(new_offer_titles, ensure_ascii=False),
                        json.dumps(new_review_themes, ensure_ascii=False),
                    ),
                )
            return True, version, stored_at

    def get_context_record(self, scope: str, context_id: str) -> ContextRecord | None:
        with self._lock:
            return self._contexts.get((scope, context_id))

    def get_context(self, scope: str, context_id: str) -> dict[str, Any] | None:
        rec = self.get_context_record(scope, context_id)
        return rec.payload if rec else None

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
            for scope, _ in self._contexts:
                out[scope] = out.get(scope, 0) + 1
            return out

    def get_conversation(self, conversation_id: str) -> ConversationState | None:
        with self._lock:
            return self._conversations.get(conversation_id)

    def find_active_conversation_for_trigger(
        self, merchant_id: str, trigger_id: str, customer_id: str | None
    ) -> ConversationState | None:
        with self._lock:
            for conv in self._conversations.values():
                if (
                    conv.merchant_id == merchant_id
                    and conv.trigger_id == trigger_id
                    and conv.customer_id == customer_id
                    and conv.status in ("active", "waiting", "ended")
                ):
                    return conv
            return None

    def conversation_exists(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._conversations

    def save_conversation(self, conv: ConversationState) -> None:
        with self._lock:
            conv.updated_at = utc_now_iso()
            self._conversations[conv.conversation_id] = conv
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO conversations
                    (conversation_id, merchant_id, customer_id, trigger_id, trigger_kind, send_as, status, wait_until, last_cta, auto_reply_streak, turns_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conv.conversation_id,
                        conv.merchant_id,
                        conv.customer_id,
                        conv.trigger_id,
                        conv.trigger_kind,
                        conv.send_as,
                        conv.status,
                        conv.wait_until,
                        conv.last_cta,
                        conv.auto_reply_streak,
                        json.dumps(conv.turns, ensure_ascii=False),
                        conv.created_at,
                        conv.updated_at,
                    ),
                )

    def get_or_create_merchant_state(self, merchant_id: str) -> MerchantState:
        with self._lock:
            ms = self._merchant_states.get(merchant_id)
            if ms is None:
                ms = MerchantState(merchant_id=merchant_id)
                self._merchant_states[merchant_id] = ms
            return ms

    def save_merchant_state(self, ms: MerchantState) -> None:
        with self._lock:
            self._merchant_states[ms.merchant_id] = ms
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO merchant_states
                    (merchant_id, suppressed_until, suppression_reason, auto_reply_streak, last_auto_reply_norm, last_auto_reply_at, sent_bodies_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ms.merchant_id,
                        ms.suppressed_until,
                        ms.suppression_reason,
                        ms.auto_reply_streak,
                        ms.last_auto_reply_norm,
                        ms.last_auto_reply_at,
                        json.dumps(ms.sent_bodies[-30:], ensure_ascii=False),
                    ),
                )

    def is_suppression_active(self, suppression_key: str, now_dt: datetime | None = None) -> bool:
        if not suppression_key:
            return False
        with self._lock:
            entry = self._suppressions.get(suppression_key)
            if not entry:
                return False
            if now_dt is not None and entry.get("expires_at"):
                exp_dt = parse_iso_dt(entry.get("expires_at"))
                if exp_dt and exp_dt <= now_dt:
                    return False
            return True

    def record_suppression(
        self, suppression_key: str, merchant_id: str, trigger_id: str, fired_at: str, expires_at: str | None
    ) -> None:
        if not suppression_key:
            return
        with self._lock:
            entry = {
                "suppression_key": suppression_key,
                "merchant_id": merchant_id,
                "trigger_id": trigger_id,
                "fired_at": fired_at,
                "expires_at": expires_at,
            }
            self._suppressions[suppression_key] = entry
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO suppressions
                    (suppression_key, merchant_id, trigger_id, fired_at, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (suppression_key, merchant_id, trigger_id, fired_at, expires_at),
                )

    def teardown(self) -> None:
        """Wipe all test contexts and conversational state cleanly."""
        with self._lock:
            self._contexts.clear()
            self._conversations.clear()
            self._merchant_states.clear()
            self._suppressions.clear()
            with self._conn:
                self._conn.execute("DELETE FROM contexts;")
                self._conn.execute("DELETE FROM conversations;")
                self._conn.execute("DELETE FROM merchant_states;")
                self._conn.execute("DELETE FROM suppressions;")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
