"""HTTP API contract, idempotency, persistence, and teardown tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from vera_bot.config import Settings
from vera_bot.main import create_app

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=str(tmp_path / "test_state.db"),
        llm_provider="none",
        llm_api_key="",
    )


def test_healthz_metadata_and_context_versioning(tmp_path: Path):
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        r = client.get("/v1/healthz")
        assert r.status_code == 200
        assert r.json()["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}

        meta = client.get("/v1/metadata")
        assert meta.status_code == 200
        mjson = meta.json()
        for key in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
            assert key in mjson

        dentists = json.loads((DATASET_DIR / "categories" / "dentists.json").read_text(encoding="utf-8"))
        # Invalid scope -> 400
        bad_scope = client.post(
            "/v1/context",
            json={"scope": "unknown", "context_id": "dentists", "version": 1, "payload": dentists},
        )
        assert bad_scope.status_code == 400
        assert bad_scope.json()["reason"] == "invalid_scope"

        # Valid push -> 200
        ok1 = client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists, "delivered_at": "2026-04-26T09:45:00Z"},
        )
        assert ok1.status_code == 200
        assert ok1.json()["accepted"] is True

        # Duplicate version -> 409 stale_version
        dup = client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists},
        )
        assert dup.status_code == 409
        assert dup.json() == {"accepted": False, "reason": "stale_version", "current_version": 1}

        # Higher version -> 200 atomic replace
        ok2 = client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 2, "payload": dentists},
        )
        assert ok2.status_code == 200
        assert ok2.json()["ack_id"] == "ack_dentists_v2"

        # Healthz counts reflect stored category
        assert client.get("/v1/healthz").json()["contexts_loaded"]["category"] == 1

    # Verify SQLite persistence across fresh app boot
    app2 = create_app(_make_settings(tmp_path))
    with TestClient(app2) as client2:
        assert client2.get("/v1/healthz").json()["contexts_loaded"]["category"] == 1
        td = client2.post("/v1/teardown")
        assert td.status_code == 200
        assert client2.get("/v1/healthz").json()["contexts_loaded"]["category"] == 0
