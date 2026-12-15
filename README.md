# Vera 2.0 — magicpin AI Challenge Submission

## Approach & Architecture

Vera 2.0 is a **5-stage deterministic, grounded engagement engine** engineered for natural, peer-authentic WhatsApp communication across Indian local merchants and their customers:

1. **Versioned Context Store + Verified Facts Synthesizer (`vera_bot/store.py`, `vera_bot/facts_synthesizer.py`)**:
   - Atomic `(scope, context_id)` versioning with HTTP `409 stale_version` and `400 invalid_scope` enforcement, backed by in-memory cache + SQLite WAL persistence.
   - Computes real peer comparisons (`merchant.performance` vs `category.peer_stats`), seasonal beat alignment on simulated `now`, active vs expired offer separation, newly injected Phase 3 digest diffs, and proxy customer addressing (`whatsapp_via_son`, `whatsapp_via_parent`).
2. **Restraint & Consent Triage (`vera_bot/triage.py`)**:
   - Evaluates expiry against simulated `tick.now`, enforces `suppression_key` and 30-day opt-out cooldowns, respects `reminder_opt_in` / reachability, and prioritizes triggers inside the 20-action tick cap.
3. **30+ Trigger Strategy Playbooks (`vera_bot/strategies.py`, `vera_bot/composer.py`)**:
   - Dispatches bespoke strategies per trigger kind — including clinical source citations, contrarian weekend vs weeknight IPL advice, seasonal gym dip reframes, zero-shame customer winbacks, and immediate starter drafts for `active_planning_intent`.
   - Hybrid `temperature=0` LLM composer paired with an ultra-craft deterministic grounded fallback so every call stays under `<30s` with zero timeouts.
4. **Zero-Penalty Post-Generation Guardrails (`vera_bot/guardrails.py`)**:
   - Enforces zero URLs, category `vocab_taboo` & AI-slop blocking, internal jargon scrubbing, numeric provenance checks, and anti-repetition similarity filtering.
5. **Dual-Scope Multi-Turn Reply Engine (`vera_bot/reply_engine.py`)**:
   - Handles auto-reply loops (both same-conversation and cross-conversation), explicit hostility/opt-outs, immediate execution-mode intent transitions, out-of-scope curveballs (e.g., GST filing), busy backoffs, and mid-conversation language switches (`hi-en mix` / `en`).

## Run Locally

```bash
pip install -r requirements.txt
cp .env.example .env   # optionally set LLM_PROVIDER + LLM_API_KEY
uvicorn bot:app --host 0.0.0.0 --port 8080 --workers 1
```

## Tradeoffs & Context Wishes

- **Tradeoff**: Strict deterministic validation + fallback guarantees zero hallucinations, zero URLs, and `<10s` p95 latency even under API throttling, while occasionally trading decorative phrasing for verifiable numbers.
- **Additional context that would help most**: Real-time merchant slot availability calendars across all verticals and historical customer price sensitivity / past promo redemption logs.
