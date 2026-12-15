#!/usr/bin/env python3
"""Run official judge_simulator.py reading .env cleanly and supporting both AIza (AI Studio) and AQ. (Vertex Express) keys."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib import error as urlerror, request as urlrequest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import judge_simulator as js
from vera_bot.config import DEFAULT_MODELS, get_settings


class SmartGeminiProvider(js.LLMProvider):
    def __init__(self, api_key: str, model: str = ""):
        self.api_key = api_key
        self.model = model or "gemini-3.5-flash"

    def name(self) -> str:
        mode = "Vertex Express" if self.api_key.startswith("AQ.") else "AI Studio"
        return f"Gemini {mode} ({self.model})"

    def complete(self, prompt: str, system: str = None) -> str:
        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1500},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if ("2.5-flash" in self.model or "3.5-flash" in self.model) and "lite" not in self.model:
            payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}

        vertex = (
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{self.model}:generateContent",
            {"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        studio_hdr = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        studio_qry = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}",
            {"Content-Type": "application/json"},
        )
        targets = [studio_hdr, vertex] if self.api_key.startswith("AQ.") else [studio_qry, studio_hdr, vertex]

        data_bytes = json.dumps(payload).encode("utf-8")
        last_err = None
        for url, headers in targets:
            req = urlrequest.Request(url, data=data_bytes, headers=headers)
            try:
                resp = urlrequest.urlopen(req, timeout=js.TIMEOUT_LLM)
                out = json.loads(resp.read().decode("utf-8"))
                return out["candidates"][0]["content"]["parts"][0]["text"]
            except urlerror.HTTPError as e:
                last_err = e
                if e.code == 429 and self.model != "gemini-3.5-flash-lite":
                    lite_url = url.replace(self.model, "gemini-3.5-flash-lite")
                    lite_payload = dict(payload)
                    lite_gen = dict(payload["generationConfig"])
                    lite_gen.pop("thinkingConfig", None)
                    lite_payload["generationConfig"] = lite_gen
                    try:
                        resp2 = urlrequest.urlopen(
                            urlrequest.Request(lite_url, data=json.dumps(lite_payload).encode("utf-8"), headers=headers),
                            timeout=js.TIMEOUT_LLM,
                        )
                        out2 = json.loads(resp2.read().decode("utf-8"))
                        return out2["candidates"][0]["content"]["parts"][0]["text"]
                    except Exception:
                        pass
                if e.code not in (400, 401, 403, 404):
                    raise
        if last_err:
            raise last_err
        raise RuntimeError("No Gemini endpoint succeeded")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot-url", default="http://localhost:8080")
    parser.add_argument("--scenario", default="all", choices=["warmup", "phase2_short", "auto_reply_hell", "intent_transition", "hostile", "all", "full_evaluation"])
    args = parser.parse_args()

    cfg = get_settings()
    if not cfg.llm_enabled:
        print("Error: set LLM_API_KEY (or GEMINI_API_KEY / VERTEX_API_KEY) in .env first.")
        sys.exit(1)

    js.BOT_URL = args.bot_url
    js.LLM_PROVIDER = cfg.llm_provider
    js.LLM_API_KEY = cfg.llm_api_key
    js.LLM_MODEL = cfg.llm_model or DEFAULT_MODELS.get(cfg.llm_provider, "gemini-3.5-flash")

    if cfg.llm_provider in ("gemini", "vertex_express"):
        llm: js.LLMProvider = SmartGeminiProvider(cfg.llm_api_key, js.LLM_MODEL)
    else:
        llm = js.create_provider()

    sim = js.JudgeSimulator(llm)
    ok = sim.run(args.scenario)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
