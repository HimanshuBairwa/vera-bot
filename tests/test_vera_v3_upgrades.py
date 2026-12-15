"""Tests covering Vera 3.0 upgrades: zero-duplication copy, history/content linking, multi-turn edit/confirm, frustration+GST flow, and circuit breaker."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vera_bot.config import Settings
from vera_bot.llm_client import AsyncLLMClient
from vera_bot.main import create_app

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def _seed(client: TestClient):
    cats = {}
    for p in (DATASET_DIR / "categories").glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        cats[d["slug"]] = d
        client.post("/v1/context", json={"scope": "category", "context_id": d["slug"], "version": 1, "payload": d})
    merchs = json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    for m in merchs:
        client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})
    custs = json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    for c in custs:
        client.post("/v1/context", json={"scope": "customer", "context_id": c["customer_id"], "version": 1, "payload": c})
    trgs = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    for t in trgs:
        client.post("/v1/context", json={"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t})
    return cats, merchs, custs, trgs


def test_clean_citations_history_matching_and_phase3_perf_shift(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "v3.db"), llm_provider="none"))
    with TestClient(app) as client:
        _, merchs, _, _ = _seed(client)

        # Research digest for Dr. Meera: single clean citation, aligner-matched patient content
        res = client.post(
            "/v1/tick",
            json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001_research_digest_dentists"]},
        )
        body = res.json()["actions"][0]["body"]
        assert body.count("JIDA Oct 2026, p.14") == 1
        assert "124" in body
        assert "Aligners or braces" in body

        # Phase 3 merchant performance update -> subsequent trigger reflects perf shift
        meera_v2 = copy.deepcopy(merchs[0])
        meera_v2["performance"]["views"] = 3150
        meera_v2["performance"]["calls"] = 29
        r_upd = client.post(
            "/v1/context",
            json={"scope": "merchant", "context_id": meera_v2["merchant_id"], "version": 2, "payload": meera_v2},
        )
        assert r_upd.status_code == 200

        trg_p3 = {
            "id": "trg_p3_meera_spike",
            "scope": "merchant",
            "kind": "perf_spike",
            "source": "internal",
            "merchant_id": meera_v2["merchant_id"],
            "customer_id": None,
            "payload": {"placeholder": True},
            "urgency": 2,
            "suppression_key": "p3:meera:spike",
            "expires_at": "2026-06-30T00:00:00Z",
        }
        client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_p3_meera_spike", "version": 1, "payload": trg_p3})
        res2 = client.post("/v1/tick", json={"now": "2026-04-26T10:50:00Z", "available_triggers": ["trg_p3_meera_spike"]})
        b2 = res2.json()["actions"][0]["body"]
        assert "2410 -> 3150" in b2 or "3,150" in b2


def test_multi_turn_edit_confirm_and_frustration_then_gst_curveball(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "mt.db"), llm_provider="none"))
    with TestClient(app) as client:
        _seed(client)

        # Turn 1 via tick
        t1 = client.post(
            "/v1/tick",
            json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001_research_digest_dentists"]},
        ).json()["actions"][0]
        cid = t1["conversation_id"]
        mid = t1["merchant_id"]

        # Turn 2: merchant asks for abstract + patient draft (uses aligner-matched patient content!)
        r2 = client.post(
            "/v1/reply",
            json={"conversation_id": cid, "merchant_id": mid, "from_role": "merchant", "message": "Yes please send the abstract and patient draft", "received_at": "2026-04-26T10:40:00Z", "turn_number": 2},
        ).json()
        assert r2["action"] == "send"
        assert "aligner" in r2["body"].lower() or "confirm" in r2["body"].lower()

        # Turn 3: merchant asks to make it shorter in Hindi
        r3 = client.post(
            "/v1/reply",
            json={"conversation_id": cid, "merchant_id": mid, "from_role": "merchant", "message": "Make it shorter in Hinglish please", "received_at": "2026-04-26T10:42:00Z", "turn_number": 3},
        ).json()
        assert r3["action"] == "send"
        assert "confirm" in r3["body"].lower()

        # Turn 4: merchant confirms -> cleanly completes without looping!
        r4 = client.post(
            "/v1/reply",
            json={"conversation_id": cid, "merchant_id": mid, "from_role": "merchant", "message": "CONFIRM", "received_at": "2026-04-26T10:44:00Z", "turn_number": 4},
        ).json()
        assert r4["action"] == "send"
        assert "queued" in r4["body"].lower() or "confirmed" in r4["body"].lower()

        # Phase 4 scenario 3 two-turn sequence: mild frustration -> apology -> GST curveball -> CA redirect
        r_ang = client.post(
            "/v1/reply",
            json={"conversation_id": "conv_p4_s3", "merchant_id": "m_003_studio11_salon_hyderabad", "from_role": "merchant", "message": "Why are you bothering me? This is useless.", "received_at": "2026-04-26T11:00:00Z", "turn_number": 2},
        ).json()
        assert r_ang["action"] == "send"
        assert "apolog" in r_ang["body"].lower()

        r_gst = client.post(
            "/v1/reply",
            json={"conversation_id": "conv_p4_s3", "merchant_id": "m_003_studio11_salon_hyderabad", "from_role": "merchant", "message": "Okay fine. Can you also help me file my GST?", "received_at": "2026-04-26T11:02:00Z", "turn_number": 3},
        ).json()
        assert r_gst["action"] == "send"
        assert "ca" in r_gst["body"].lower() or "gst" in r_gst["body"].lower()
        assert "studio11" in r_gst["body"].lower()


@pytest.mark.asyncio
async def test_llm_circuit_breaker_opens_on_auth_or_repeated_errors():
    cfg = Settings(llm_provider="openai", llm_api_key="dummy-key")
    client = AsyncLLMClient(cfg)
    try:
        assert not client.is_circuit_open()
        client._record_failure(status_code=401)
        assert client.is_circuit_open()
        # Opened circuit short-circuits immediately without network call
        res = await client.complete_json("sys", "usr")
        assert res is None
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_gemini_endpoint_routing_supports_aq_vertex_express_and_aiza_studio():
    aq_client = AsyncLLMClient(Settings(llm_provider="gemini", llm_api_key="AQ.dummy_vertex_key"))
    aiza_client = AsyncLLMClient(Settings(llm_provider="gemini", llm_api_key="AIza_dummy_studio_key"))
    try:
        aq_targets = aq_client._gemini_endpoints("gemini-2.5-flash")
        aiza_targets = aiza_client._gemini_endpoints("gemini-2.5-flash")
        assert "generativelanguage.googleapis.com" in aq_targets[0][0]
        assert aq_targets[0][2].get("x-goog-api-key") == "AQ.dummy_vertex_key"
        assert "aiplatform.googleapis.com" in aq_targets[1][0]
        assert "generativelanguage.googleapis.com" in aiza_targets[0][0]
        assert aiza_targets[0][1].get("key") == "AIza_dummy_studio_key"
    finally:
        await aq_client.close()
        await aiza_client.close()


def test_audit_hardening_regression_suite(tmp_path: Path):
    from vera_bot.guardrails import audit_message, sanitize_body
    from vera_bot.facts_synthesizer import build_facts_ledger

    app = create_app(Settings(db_path=str(tmp_path / "audit.db"), llm_provider="none"))
    with TestClient(app) as client:
        cats, merchs, _, trgs = _seed(client)

        # 1. HEAD /v1/healthz & GET/HEAD / & /v1/context/ trailing slash 400
        assert client.head("/v1/healthz").status_code == 200
        assert client.get("/").status_code == 200
        assert client.head("/").status_code == 200
        bad = client.post("/v1/context/", json={"scope": "category"})
        assert bad.status_code == 400
        assert bad.json()["accepted"] is False

        # 2. Twice "Yes" must NOT trigger auto-reply backoff
        r1 = client.post(
            "/v1/reply",
            json={"conversation_id": "conv_yes_twice", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Yes", "turn_number": 2},
        ).json()
        r2 = client.post(
            "/v1/reply",
            json={"conversation_id": "conv_yes_twice", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Yes", "turn_number": 3},
        ).json()
        assert r1["action"] == "send" and r2["action"] == "send"

        # 3. Topic pivot after "not interested" stays active; standalone ends without 30d ban
        rpiv = client.post(
            "/v1/reply",
            json={"conversation_id": "conv_piv", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Not interested in whitening promo, maybe ultrasonic scaling offer?", "turn_number": 2},
        ).json()
        assert rpiv["action"] == "send"

        rdec = client.post(
            "/v1/reply",
            json={"conversation_id": "conv_dec", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Not interested", "turn_number": 2},
        ).json()
        assert rdec["action"] == "end"
        # Merchant still receives critical compliance alert after soft thread decline
        t_comp = client.post("/v1/tick", json={"now": "2026-04-26T12:00:00Z", "available_triggers": ["trg_002_compliance_dci_radiograph"]}).json()
        assert len(t_comp["actions"]) == 1

        # 4. In surgery / evening wait pattern
        rsurg = client.post(
            "/v1/reply",
            json={"conversation_id": "conv_surg", "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "In surgery right now, ping me evening", "turn_number": 2},
        ).json()
        assert rsurg["action"] == "wait" and rsurg["wait_seconds"] == 14400

        # 5. Cancelled Phase 3 trigger skipped cleanly
        cancel_trg = copy.deepcopy(trgs[3])
        cancel_trg["status"] = "cancelled"
        client.post("/v1/context", json={"scope": "trigger", "context_id": cancel_trg["id"], "version": 2, "payload": cancel_trg})
        rcan = client.post("/v1/tick", json={"now": "2026-04-26T12:05:00Z", "available_triggers": [cancel_trg["id"]]}).json()
        assert rcan["actions"] == []

        # 6. Supply alert regulator hallucination & keycap emoji sanitization & customer biz identity check
        pharm = merchs[8]
        sup_trg = [t for t in trgs if t["kind"] == "supply_alert"][0]
        sup_ledger = build_facts_ledger(cats["pharmacies"], pharm, sup_trg)
        assert any("unverified_regulator:fda" in v for v in audit_message("Ramesh, urgent FDA batch notice for Apollo Health Plus Pharmacy: atorvastatin.", sup_ledger))
        assert any("clinical_overstatement" in v for v in audit_message("Ramesh, urgent CDSCO safety alert for Apollo Health Plus Pharmacy: atorvastatin.", sup_ledger))
        assert sanitize_body("Choose 1️⃣ or 2️⃣") == "Choose 1 or 2"
        cust_trg = [t for t in trgs if t["kind"] == "wedding_package_followup"][0]
        cust_ledger = build_facts_ledger(cats["salons"], merchs[2], cust_trg, json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"][4])
        assert "customer_missing_business_identity" in audit_message("Hi Kavya, your trial was in March and you have 196 days left.", cust_ledger)
