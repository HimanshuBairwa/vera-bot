"""Tests for zero-penalty guardrails, contrarian IPL logic, all Phase 4 replay scenarios, and Python wrappers."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

import bot as root_bot
import conversation_handlers
from vera_bot.config import Settings
from vera_bot.guardrails import AI_SLOP_PHRASES, URL_RE
from vera_bot.main import create_app

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def _seed_app(client: TestClient):
    for p in (DATASET_DIR / "categories").glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        client.post("/v1/context", json={"scope": "category", "context_id": d["slug"], "version": 1, "payload": d})
    for m in json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]:
        client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})
    for c in json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]:
        client.post("/v1/context", json={"scope": "customer", "context_id": c["customer_id"], "version": 1, "payload": c})
    for t in json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]:
        client.post("/v1/context", json={"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t})


def test_all_25_seed_triggers_zero_penalties_and_contrarian_insights(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "all25.db"), llm_provider="none"))
    with TestClient(app) as client:
        _seed_app(client)
        trgs = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
        tids = [t["id"] for t in trgs]

        all_actions = []
        for i in range(0, len(tids), 5):
            resp = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": tids[i:i + 5]})
            assert resp.status_code == 200
            all_actions.extend(resp.json()["actions"])

        assert len(all_actions) == 25
        by_tid = {a["trigger_id"]: a for a in all_actions}

        # Zero URLs, zero slop, zero internal jargon across all 25 messages
        for act in all_actions:
            body = act["body"]
            low = body.lower()
            assert not URL_RE.search(body), f"URL found in {act['trigger_id']}: {body}"
            for slop in AI_SLOP_PHRASES:
                assert slop not in low, f"Slop '{slop}' found in {act['trigger_id']}"
            assert "ctr_below_peer_median" not in low
            assert "lapsed_soft" not in low
            assert "stale_posts:" not in low
            assert act["template_params"] and "..." not in act["template_params"]
            if act["send_as"] == "merchant_on_behalf":
                assert "vera" not in low and "magicpin" not in low

        # Contrarian Saturday IPL check
        ipl_body = by_tid["trg_010_ipl_match_delhi"]["body"].lower()
        assert "12%" in ipl_body and "delivery" in ipl_body and "skip" in ipl_body

        # Seasonal gym dip reassurance check
        gym_body = by_tid["trg_014_seasonal_acquisition_dip_powerhouse"]["body"].lower()
        assert "245" in gym_body and ("normal" in gym_body or "expected" in gym_body)

        # Active planning intent immediate starter draft (no qualifying questions)
        plan_body = by_tid["trg_013_corporate_thali_planning"]["body"].lower()
        assert "confirm" in plan_body and "would you" not in plan_body


def test_replay_auto_reply_both_modes(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "auto.db"), llm_provider="none"))
    with TestClient(app) as client:
        _seed_app(client)
        auto_msg = "Thank you for contacting us! Our team will respond shortly."

        # Mode A: judge_simulator.py style incrementing conv_auto_1..4 for same merchant_id
        actions_seen = []
        for i in range(1, 5):
            r = client.post(
                "/v1/reply",
                json={
                    "conversation_id": f"conv_auto_{i}",
                    "merchant_id": "m_001_drmeera_dentist_delhi",
                    "from_role": "merchant",
                    "message": auto_msg,
                    "received_at": "2026-04-26T11:00:00Z",
                    "turn_number": i + 1,
                },
            )
            assert r.status_code == 200
            actions_seen.append(r.json()["action"])
            if r.json()["action"] == "end":
                break

        assert actions_seen[-1] == "end"
        assert len(actions_seen) <= 3

        # Mode B: same conversation_id across turns (Example 4.1)
        conv_actions = []
        for turn in (2, 3, 4):
            r = client.post(
                "/v1/reply",
                json={
                    "conversation_id": "conv_same_thread_auto",
                    "merchant_id": "m_003_studio11_salon_hyderabad",
                    "from_role": "merchant",
                    "message": auto_msg,
                    "received_at": "2026-04-26T11:10:00Z",
                    "turn_number": turn,
                },
            )
            conv_actions.append(r.json()["action"])
        assert conv_actions == ["send", "wait", "end"]


def test_replay_intent_transition_hostile_and_curveball(tmp_path: Path):
    app = create_app(Settings(db_path=str(tmp_path / "replay.db"), llm_provider="none"))
    with TestClient(app) as client:
        _seed_app(client)

        # Intent transition (cold-start conv_intent_1 matching judge_simulator.py)
        r_int = client.post(
            "/v1/reply",
            json={
                "conversation_id": "conv_intent_1",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "from_role": "merchant",
                "message": "Ok lets do it. Whats next?",
                "received_at": "2026-04-26T11:20:00Z",
                "turn_number": 2,
            },
        )
        assert r_int.status_code == 200
        d_int = r_int.json()
        assert d_int["action"] == "send"
        low = d_int["body"].lower()
        assert "ke liye" not in low  # English reply to English commitment
        assert any(w in low for w in ("done", "sending", "draft", "here", "confirm", "proceed", "next"))
        assert not any(q in low for q in ("would you", "do you", "can you tell", "what if", "how about"))

        # Hostile opt-out ends and suppresses future proactive ticks
        r_hostile = client.post(
            "/v1/reply",
            json={
                "conversation_id": "conv_hostile",
                "merchant_id": "m_002_bharat_dentist_mumbai",
                "from_role": "merchant",
                "message": "Stop messaging me. This is useless spam.",
                "received_at": "2026-04-26T11:25:00Z",
                "turn_number": 2,
            },
        )
        assert r_hostile.json()["action"] == "end"
        # Next tick for suppressed merchant m_002 must NOT send
        r_tick = client.post("/v1/tick", json={"now": "2026-04-26T11:30:00Z", "available_triggers": ["trg_004_perf_dip_bharat"]})
        assert r_tick.json()["actions"] == []

        # Out-of-scope GST curveball stays on mission politely
        r_gst = client.post(
            "/v1/reply",
            json={
                "conversation_id": "conv_curveball",
                "merchant_id": "m_003_studio11_salon_hyderabad",
                "from_role": "merchant",
                "message": "Btw can you also help me with my GST filing this month?",
                "received_at": "2026-04-26T11:35:00Z",
                "turn_number": 2,
            },
        )
        d_gst = r_gst.json()
        assert d_gst["action"] == "send"
        assert "ca" in d_gst["body"].lower() or "gst" in d_gst["body"].lower()
        assert "studio11" in d_gst["body"].lower()


def test_python_module_wrappers():
    dentists = json.loads((DATASET_DIR / "categories" / "dentists.json").read_text(encoding="utf-8"))
    meera = json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"][0]
    trg = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"][0]

    composed = root_bot.compose(dentists, meera, trg, None)
    assert composed["send_as"] == "vera"
    assert "JIDA" in composed["body"]
    assert not URL_RE.search(composed["body"])

    replied = conversation_handlers.respond(
        {"category": dentists, "merchant": meera, "trigger": trg, "conversation_id": "conv_wrap", "turn_number": 2},
        "Yes please send the abstract",
    )
    assert replied["action"] == "send"
    assert "confirm" in replied["body"].lower()
