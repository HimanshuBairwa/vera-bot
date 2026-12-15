"""Full end-to-end Phase 1-4 harness simulation over the complete expanded dataset (50m, 200c, 100t)."""

from __future__ import annotations

import copy
import json
import random
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset.generate_dataset import SEED, expand_customers, expand_merchants, expand_triggers, load_seeds
from vera_bot.config import Settings
from vera_bot.guardrails import AI_SLOP_PHRASES, URL_RE
from vera_bot.main import create_app


def run_harness() -> None:
    categories, m_seeds, c_seeds, t_seeds = load_seeds(ROOT / "dataset")
    rnd = random.Random(SEED)
    merchants = expand_merchants(m_seeds, rnd)
    customers = expand_customers(c_seeds, merchants, rnd)
    triggers = expand_triggers(t_seeds, merchants, customers, rnd)

    with tempfile.TemporaryDirectory() as tmpdir:
        settings = Settings(db_path=str(Path(tmpdir) / "full_harness.db"), llm_provider="none")
        app = create_app(settings)

        with TestClient(app) as client:
            # Phase 1: Warmup
            assert client.get("/v1/healthz").json()["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
            for slug, cat in categories.items():
                assert client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": cat}).status_code == 200
            for m in merchants:
                assert client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m}).status_code == 200
            for c in customers:
                assert client.post("/v1/context", json={"scope": "customer", "context_id": c["customer_id"], "version": 1, "payload": c}).status_code == 200

            counts = client.get("/v1/healthz").json()["contexts_loaded"]
            assert counts == {"category": 5, "merchant": 50, "customer": 200, "trigger": 0}, counts
            print(f"[PHASE 1 PASS] Warmup verified: {counts}")

            # Phase 2: Push all 100 triggers and tick in batches of 10
            for t in triggers:
                assert client.post("/v1/context", json={"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t}).status_code == 200

            tids = [t["id"] for t in triggers]
            all_actions = []
            max_tick_ms = 0.0
            for i in range(0, len(tids), 10):
                t0 = time.perf_counter()
                res = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": tids[i:i + 10]})
                dt_ms = (time.perf_counter() - t0) * 1000
                max_tick_ms = max(max_tick_ms, dt_ms)
                assert res.status_code == 200
                all_actions.extend(res.json()["actions"])

            print(f"[PHASE 2 PASS] Dispatched {len(all_actions)}/100 actions (uncontactable/non-opted-in filtered cleanly). Max 10-trigger tick latency: {max_tick_ms:.1f}ms")

            # Audit every single produced message
            urls = 0
            slop_hits = 0
            leaks = 0
            for a in all_actions:
                b = a["body"]
                low = b.lower()
                if URL_RE.search(b):
                    urls += 1
                if any(s in low for s in AI_SLOP_PHRASES):
                    slop_hits += 1
                if any(j in low for j in ("ctr_below_peer_median", "lapsed_soft", "stale_posts:", "merchant_on_behalf")):
                    leaks += 1
                assert "dipped +" not in low, f"Sign contradiction in {a['trigger_id']}: {b}"
                assert "))" not in b, f"Double parenthesis in {a['trigger_id']}: {b}"
                assert len(b) >= 40
                assert a["template_params"]

            assert urls == 0 and slop_hits == 0 and leaks == 0, (urls, slop_hits, leaks)
            print("[AUDIT PASS] 0 URLs, 0 AI-slop phrases, 0 internal jargon leaks across all expanded compositions.")

            # Print representative samples (seed + placeholder + customer)
            samples = {a["trigger_id"]: a for a in all_actions}
            print("\n--- SAMPLE OUTPUTS ---")
            sample_ids = [
                "trg_001_research_digest_dentists",
                "trg_003_recall_due_priya",
                "trg_010_ipl_match_delhi",
                "trg_014_seasonal_acquisition_dip_powerhouse",
                "trg_019_chronic_refill_grandfather",
                "trg_023_competitor_opened_dentist",
            ] + [tids[i] for i in (30, 40, 45, 65) if i < len(tids)]
            for tid in sample_ids:
                if tid in samples:
                    s = samples[tid]
                    print(f"[{tid}] ({s['send_as']} | cta={s['cta']}):\n  {s['body']}\n")


if __name__ == "__main__":
    run_harness()
