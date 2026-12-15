"""Async multi-provider LLM client with temperature=0 determinism and strict timeouts."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import httpx

from .config import DEFAULT_MODELS, Settings

logger = logging.getLogger("vera_bot.llm")


class AsyncLLMClient:
    """Thin async httpx client supporting Gemini, OpenAI, Anthropic, DeepSeek, Groq, OpenRouter, Ollama."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: httpx.AsyncClient | None = None
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._locked_gemini_target_idx: int | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds)
        return self._client

    def is_circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def _record_failure(self, status_code: int | None = None) -> None:
        self._consecutive_failures += 1
        if status_code in (401, 402, 403):
            self._circuit_open_until = time.monotonic() + 600.0
        elif self._consecutive_failures >= 3:
            self._circuit_open_until = time.monotonic() + 45.0

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """Call configured LLM at temperature=0 and parse JSON object; returns None on error/timeout."""
        if not self.settings.llm_enabled or self.is_circuit_open():
            return None

        raw = await self.complete_text(system_prompt, user_prompt, timeout=timeout)
        if not raw:
            return None
        return _extract_json_object(raw)

    async def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float | None = None,
    ) -> str | None:
        if not self.settings.llm_enabled or self.is_circuit_open():
            return None

        provider = self.settings.llm_provider
        model = self.settings.llm_model or DEFAULT_MODELS.get(provider, "")
        eff_timeout = timeout or self.settings.llm_timeout_seconds

        try:
            if provider in ("gemini", "vertex_express"):
                res = await self._call_gemini(model, system_prompt, user_prompt, eff_timeout)
            elif provider == "anthropic":
                res = await self._call_anthropic(model, system_prompt, user_prompt, eff_timeout)
            elif provider == "ollama":
                res = await self._call_ollama(model, system_prompt, user_prompt, eff_timeout)
            else:
                res = await self._call_openai_compat(provider, model, system_prompt, user_prompt, eff_timeout)
            if res is not None:
                self._record_success()
            return res
        except Exception:
            self._record_failure()
            return None

    def _gemini_endpoints(self, model: str) -> list[tuple[str, dict[str, str], dict[str, str]]]:
        """Return ordered (url, params, headers) targets supporting both AI Studio (AIza) and Vertex Express (AQ.)."""
        key = self.settings.llm_api_key
        vertex_target = (
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent",
            {},
            {"Content-Type": "application/json", "x-goog-api-key": key},
        )
        studio_header_target = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {},
            {"Content-Type": "application/json", "x-goog-api-key": key},
        )
        studio_query_target = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"key": key},
            {"Content-Type": "application/json"},
        )
        if self.settings.llm_provider == "vertex_express":
            return [vertex_target, studio_header_target]
        if key.startswith("AQ."):
            return [studio_header_target, vertex_target]
        return [studio_query_target, studio_header_target, vertex_target]

    async def _call_gemini(self, model: str, system_prompt: str, user_prompt: str, timeout: float) -> str | None:
        models_to_try = [model]
        if model != "gemini-3.5-flash-lite":
            models_to_try.append("gemini-3.5-flash-lite")

        last_status: int | None = None
        for m_name in models_to_try:
            gen_cfg: dict[str, Any] = {
                "temperature": 0.0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
            }
            # Disable thinking overhead on non-lite Flash models for ~1s JSON generation
            if ("2.5-flash" in m_name or "3.5-flash" in m_name) and "lite" not in m_name:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            endpoints = self._gemini_endpoints(m_name)
            if self._locked_gemini_target_idx is not None and self._locked_gemini_target_idx < len(endpoints):
                ordered = [(self._locked_gemini_target_idx, endpoints[self._locked_gemini_target_idx])]
            else:
                ordered = list(enumerate(endpoints))

            client = self._get_client()
            for idx, (url, params, headers) in ordered:
                resp = await client.post(
                    url,
                    params=params or None,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    self._locked_gemini_target_idx = idx
                    data = resp.json()
                    cands = data.get("candidates") or []
                    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                    text_chunks = [
                        p["text"]
                        for p in parts
                        if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str)
                    ]
                    joined = "".join(text_chunks).strip()
                    if joined:
                        return joined
                    last_status = 204
                    logger.warning("Gemini returned empty candidates/parts for model=%s", m_name)
                    continue
                last_status = resp.status_code
                logger.warning("Gemini HTTP %s on model=%s target_idx=%s", resp.status_code, m_name, idx)
                # Switch endpoint only on auth/route mismatch (401/403/404), never on rate-limit 429 or transient 5xx
                if resp.status_code not in (400, 401, 403, 404):
                    break
            if last_status not in (404, 429, 500, 502, 503, 504):
                break
        self._record_failure(last_status)
        return None

    async def _call_anthropic(self, model: str, system_prompt: str, user_prompt: str, timeout: float) -> str | None:
        payload = {
            "model": model,
            "max_tokens": 900,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = await self._get_client().post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.settings.llm_api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        if resp.status_code != 200:
            self._record_failure(resp.status_code)
            return None
        data = resp.json()
        return data["content"][0]["text"]

    async def _call_openai_compat(
        self, provider: str, model: str, system_prompt: str, user_prompt: str, timeout: float
    ) -> str | None:
        endpoints = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "deepseek": "https://api.deepseek.com/v1/chat/completions",
            "groq": "https://api.groq.com/openai/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }
        url = endpoints.get(provider, endpoints["openai"])
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        if provider == "openrouter":
            headers["HTTP-Referer"] = "https://magicpin.com"

        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 900,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if provider in ("openai", "deepseek", "groq"):
            payload["response_format"] = {"type": "json_object"}
            payload["seed"] = 42

        resp = await self._get_client().post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code != 200:
            self._record_failure(resp.status_code)
            return None
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def _call_ollama(self, model: str, system_prompt: str, user_prompt: str, timeout: float) -> str | None:
        payload = {
            "model": model,
            "prompt": f"{system_prompt}\n\n{user_prompt}",
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "seed": 42},
        }
        resp = await self._get_client().post(
            f"{self.settings.ollama_url.rstrip('/')}/api/generate",
            json=payload,
            timeout=timeout,
        )
        if resp.status_code != 200:
            self._record_failure(resp.status_code)
            return None
        return resp.json().get("response")


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        obj = json.loads(match.group())
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
