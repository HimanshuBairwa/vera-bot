"""Tests for simulated-time triage, consent gating, proxy recipients, placeholder triggers, and Phase 3 adaptation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from fastapi.testclient import TestClient

from vera_bot.config import Settings
from vera_bot.main import create_app

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def _load_seeds():
    cats = {}
    for p in (DATASET_DIR / "categories").glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        cats[data["slug"]] = data
    merchs = {m["merchant_id"]: m for m in json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]}
    custs = {c["customer_id"]: c for c in json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]}
    trgs = {t["id"]: t for t in json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]}
    return cats, merchs, custs, trgs


def _seed_app(client: TestClient):
    cats, merchs, custs, trgs = _load_seeds()
    for slug, c in cats.items():
        client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": c})
    for mid, m in merchs.items():
        client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m})
    for cid, cu in custs.items():
        client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "payload": cu})
    for tid, t in trgs.items():
        client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "payload": t})
    return cats, merchs, custs, trgs


def test_simulated_clock_expiry_and_suppression(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "sim.db"), llm_provider="none"))
    with TestClient(app) as client:
        _, _, _, trgs = _seed_app(client)

        # Trigger expires 2026-05-03; should fire at 2026-04-26 simulated time
        r1 = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
        assert r1.status_code == 200
        actions1 = r1.json()["actions"]
        assert len(actions1) == 1
        assert "JIDA" in actions1[0]["body"]
        assert "Dr. Meera" in actions1[0]["body"]

        # Re-ticking with same trigger hits suppression_key + active conv -> empty actions
        r2 = client.post("/v1/tick", json={"now": "2026-04-26T10:40:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
        assert r2.json()["actions"] == []

        # Expired trigger at simulated future date -> skipped
        r3 = client.post("/v1/tick", json={"now": "2026-05-05T10:00:00Z", "available_triggers": ["trg_022_cde_webinar_dentists"]})
        assert r3.json()["actions"] == []

        # Wall-clock judge_simulator.py behavior: delivered_at == now == 2026-12-15 on April fixture
        client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": "trg_022_cde_webinar_dentists",
                "version": 2,
                "payload": trgs["trg_022_cde_webinar_dentists"],
                "delivered_at": "2026-12-15T04:00:00Z",
            },
        )
        r4 = client.post("/v1/tick", json={"now": "2026-12-15T04:00:05Z", "available_triggers": ["trg_022_cde_webinar_dentists"]})
        assert len(r4.json()["actions"]) == 1


def test_consent_block_and_proxy_customer_addressing(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "cust.db"), llm_provider="none"))
    with TestClient(app) as client:
        _seed_app(client)

        # Push trigger targeting uncontactable anonymous walk-in c_015
        anon_trg = {
            "id": "trg_anon_test",
            "scope": "customer",
            "kind": "recall_due",
            "source": "internal",
            "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow",
            "customer_id": "c_015_anonymous_for_m010",
            "payload": {"placeholder": True},
            "urgency": 2,
            "suppression_key": "anon_test",
            "expires_at": "2026-06-30T00:00:00Z",
        }
        client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_anon_test", "version": 1, "payload": anon_trg})
        r_anon = client.post("/v1/tick", json={"now": "2026-04-26T11:00:00Z", "available_triggers": ["trg_anon_test"]})
        assert r_anon.json()["actions"] == []

        # Parent-routed minor customer c_012 (Karthik via parent Sumitra)
        r_parent = client.post("/v1/tick", json={"now": "2026-04-26T11:05:00Z", "available_triggers": ["trg_017_kids_yoga_trial_followup_karthik"]})
        a_parent = r_parent.json()["actions"][0]
        assert a_parent["send_as"] == "merchant_on_behalf"
        assert "Sumitra" in a_parent["body"]
        assert "Karthik" in a_parent["body"]
        assert "(parent:" not in a_parent["body"]
        assert "vera" not in a_parent["body"].lower()

        # Senior citizen via son WhatsApp c_013 (Mr. Sharma)
        r_son = client.post("/v1/tick", json={"now": "2026-04-26T11:10:00Z", "available_triggers": ["trg_019_chronic_refill_grandfather"]})
        a_son = r_son.json()["actions"][0]
        assert a_son["send_as"] == "merchant_on_behalf"
        assert "Namaste" in a_son["body"]
        assert "Sharma" in a_son["body"]
        assert "metformin" in a_son["body"].lower()
        assert "28 Apr" in a_son["body"]


def test_phase3_mid_test_context_injection_adaptation(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "p3.db"), llm_provider="none"))
    with TestClient(app) as client:
        cats, merchs, _, _ = _seed_app(client)

        # Push category v2 with brand-new digest item
        dent_v2 = copy.deepcopy(cats["dentists"])
        dent_v2["digest"].append({
            "id": "d_2026W18_new_laser_guideline",
            "kind": "research",
            "title": "Diode laser peri-implantitis protocol cuts bleeding 47%",
            "source": "JIDA May 2026 Special, p.9",
            "trial_n": 850,
            "summary": "Multi-center evaluation shows 47% bleeding reduction in implant maintenance.",
            "actionable": "Share preventive checkup tip with implant patients",
        })
        client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": dent_v2})

        # Placeholder research trigger pushed after v2 update should pick up newly injected digest item!
        new_trg = {
            "id": "trg_p3_new_digest",
            "scope": "merchant",
            "kind": "research_digest",
            "source": "external",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "customer_id": None,
            "payload": {"placeholder": True},
            "urgency": 3,
            "suppression_key": "p3:new_digest",
            "expires_at": "2026-06-30T00:00:00Z",
        }
        client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_p3_new_digest", "version": 1, "payload": new_trg})
        res = client.post("/v1/tick", json={"now": "2026-05-01T10:00:00Z", "available_triggers": ["trg_p3_new_digest"]})
        actions = res.json()["actions"]
        assert len(actions) == 1
        assert "JIDA May 2026 Special" in actions[0]["body"]
        assert "47%" in actions[0]["body"]
