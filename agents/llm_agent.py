"""Minimal OpenAI-compatible LLM agent (Groq free-tier default) using pure-Python httpx.

Consumes the exact same strictly causal, label-free feature summary from
``mediguard/features.py`` that PPO receives — no elapsed-clock hints, no
ground-truth labels, and compact single-turn JSON prompts paced for Groq's
free-tier RPM / TPM caps.

Uses ``httpx`` directly against ``{base_url}/chat/completions`` (no dependency on
``openai``'s Rust ``jiter`` wheel, keeping it lighter and compatible with Windows
Application Control).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

from mediguard.config import (
    ACTION_LABELS,
    ACTIVITY_NAMES,
    NORM_RANGES,
    TREND_KEYS,
    VITAL_KEYS,
    denormalize_vital,
)

load_dotenv()

PROVIDER_CONFIG: Dict[str, Dict[str, Any]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "qwen/qwen3.8-27b",
        "key_envs": ("GROQ_API_KEY", "API_KEY", "OPENAI_API_KEY"),
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.2",
        "key_envs": ("OLLAMA_API_KEY",),
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "key_envs": ("OPENAI_API_KEY", "API_KEY"),
    },
}

_SYSTEM_PROMPTS: Dict[str, str] = {
    "suppression": (
        "ICU monitor (hypertensive patient: high baseline BP is normal). "
        "Decide action strictly from causal vitals in clinical units "
        "(value, delta vs personal rolling median, slope/step) and activity. "
        "Rules: eating/walking causes benign spikes -> 0(IGNORE). "
        "Single-vital 1-2 step probe glitches with other vitals flat -> 0(IGNORE). "
        "Sustained coherent multi-vital shift while resting -> 2(ALERT). "
        "Uncertain mild shift -> 1(VERIFY). "
        'Reply ONLY JSON: {"action":0|1|2,"reasoning":"<12 words"}'
    ),
    "deterioration": (
        "ICU sepsis monitor. Decide action from causal vitals in clinical units "
        "(value, delta vs rolling median, slope/step) and activity. "
        "Rules: stable/normal noise -> 0(IGNORE). "
        "Early ambiguous drift (rising temp/HR/RR, falling SpO2/BP) -> 1(VERIFY). "
        "Confirmed sustained multi-vital deterioration -> 2(ALERT). "
        'Reply ONLY JSON: {"action":0|1|2,"reasoning":"<12 words"}'
    ),
    "triage": (
        "ICU triage for 4 concurrent patients. Rank patients against each other using causal "
        "vitals in clinical units (value, delta vs personal rolling median, slope/step) and activity. "
        "Ignore benign activity spikes or single-vital glitches (e.g. hypertensive/post-op distractions). "
        "0(IGNORE)=stable, 1(VERIFY)=early borderline drift, 2(ALERT)=confirmed emergency. "
        'Reply ONLY JSON: {"actions":[a0,a1,a2,a3],"reasoning":"<15 words"}'
    ),
}

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if len(lines) > 2 else lines[1:]).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = _JSON_RE.search(cleaned)
        if not match:
            raise
        return json.loads(match.group(0))


_DISPLAY_META: List[Tuple[str, str, str, int]] = [
    ("heart_rate", "HR", "bpm", 0),
    ("systolic_bp", "SysBP", "mmHg", 0),
    ("diastolic_bp", "DiaBP", "mmHg", 0),
    ("spo2", "SpO2", "%", 1),
    ("respiratory_rate", "RR", "/min", 0),
    ("temperature", "Temp", "C", 1),
]


def _fmt_action_label(action: Any) -> str:
    if isinstance(action, (list, tuple)):
        return "[" + ",".join(ACTION_LABELS.get(int(a), str(a)) for a in action) + "]"
    return ACTION_LABELS.get(int(action), str(action))


def format_causal_patient(summary: Dict[str, Any], label: Optional[str] = None) -> str:
    """
    Compact clinical-units string built strictly from ``mediguard/features.py``.
    Converts normalized vitals, causal signed deltas, and OLS slopes back into
    physical units via ``NORM_RANGES`` (no reward, no clock, no label leakage).
    """
    vitals = summary["vitals"]
    deltas = summary["signed_deltas"]
    slopes = summary["trend_slopes"]
    act = ACTIVITY_NAMES.get(int(summary["activity"]), "unknown")

    parts: List[str] = []
    for key, short, unit, prec in _DISPLAY_META:
        idx = VITAL_KEYS.index(key)
        lo, hi = NORM_RANGES[key]
        span = hi - lo
        val = denormalize_vital(key, float(vitals[idx]))
        dlt = float(deltas[idx]) * span
        if key in TREND_KEYS:
            slp = float(slopes.get(key, 0.0)) * span
            parts.append(f"{short}={val:.{prec}f} ({dlt:+.{prec}f}, {slp:+.1f}/step){unit}")
        else:
            parts.append(f"{short}={val:.{prec}f} ({dlt:+.{prec}f}){unit}")

    prefix = f"{label}: " if label else ""
    return f"{prefix}act={act} | " + " | ".join(parts)


def build_user_prompt(
    task: str,
    feature_summary: Any,
    recent_actions: Optional[List[Any]] = None,
) -> str:
    if task == "triage":
        lines = [format_causal_patient(s, label=f"P{i}") for i, s in enumerate(feature_summary)]
    else:
        lines = [format_causal_patient(feature_summary)]

    if recent_actions:
        # Action history only — deliberately drop reward values to prevent leakage.
        labels = []
        for entry in recent_actions[-3:]:
            act = entry[0] if isinstance(entry, tuple) else entry
            labels.append(_fmt_action_label(act))
        lines.append("recent_actions: " + ", ".join(labels))
    return "\n".join(lines)


def _retry_after_seconds(headers: Any, attempt: int) -> float:
    if headers is not None:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                return max(1.0, float(raw)) + 0.5
            except ValueError:
                pass
    return min(60.0, 4.0 * (2 ** attempt))


class LLMAgent:
    """OpenAI-compatible paced agent supporting Groq free tier, Ollama, and OpenAI."""

    def __init__(
        self,
        provider: str = "groq",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        min_interval: float = 6.5,
        timeout: float = 20.0,
        max_retries: int = 3,
        max_completion_tokens: int = 128,
        client: Any = None,
    ) -> None:
        provider_key = provider.lower()
        if provider_key not in PROVIDER_CONFIG:
            raise ValueError(f"Unsupported provider '{provider}'. Choose: {', '.join(PROVIDER_CONFIG)}.")

        preset = PROVIDER_CONFIG[provider_key]
        self.provider = provider_key
        self.base_url = (base_url or str(preset["base_url"])).rstrip("/")
        self.model = model or str(preset["default_model"])
        self.min_interval = float(min_interval)
        self.max_retries = int(max_retries)
        self.max_completion_tokens = int(max_completion_tokens)
        self.timeout = float(timeout)

        resolved_key = api_key
        if not resolved_key:
            for env_name in preset["key_envs"]:
                val = os.getenv(env_name)
                if val:
                    resolved_key = val
                    break
        if provider_key == "ollama" and not resolved_key:
            resolved_key = "ollama"

        self._api_key = resolved_key or ""
        self.has_api_key = bool(resolved_key)
        self._client = client if client is not None else (
            httpx.Client(timeout=self.timeout) if self.has_api_key else None
        )
        self._owns_client = client is None
        self._last_call_ts: Optional[float] = None
        self._use_reasoning_effort = provider_key == "groq" and "qwen3" in self.model.lower()
        self._use_json_mode = True
        self._use_max_completion_tokens = provider_key == "groq"

        # Cumulative telemetry
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.latencies_ms: List[float] = []
        self.parse_errors = 0
        self.rate_limit_retries = 0
        self.api_errors = 0

    def close(self) -> None:
        if self._owns_client and self._client is not None and hasattr(self._client, "close"):
            self._client.close()

    def _pace(self) -> None:
        if self._last_call_ts is None or self.min_interval <= 0.0:
            return
        elapsed = time.monotonic() - self._last_call_ts
        wait = self.min_interval - elapsed
        if wait > 0.0:
            time.sleep(wait)

    def _build_payload(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
        }
        if self._use_max_completion_tokens:
            payload["max_completion_tokens"] = self.max_completion_tokens
        else:
            payload["max_tokens"] = self.max_completion_tokens
        if self._use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self._use_reasoning_effort:
            payload["reasoning_effort"] = "none"
        return payload

    def _request_completion(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        if self._client is None:
            raise RuntimeError(f"No API key configured for provider '{self.provider}'.")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            self._pace()
            payload = self._build_payload(messages)
            t0 = time.perf_counter()
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                self._last_call_ts = time.monotonic()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                status = int(resp.status_code)

                if status == 400:
                    body_low = (resp.text or "").lower()
                    if self._use_reasoning_effort and "reasoning" in body_low:
                        self._use_reasoning_effort = False
                        continue
                    if self._use_json_mode and "response_format" in body_low:
                        self._use_json_mode = False
                        continue
                    if self._use_max_completion_tokens and "max_completion_tokens" in body_low:
                        self._use_max_completion_tokens = False
                        continue
                    self.api_errors += 1
                    raise RuntimeError(f"HTTP 400 from {self.provider}: {resp.text[:300]}")

                if status == 429:
                    body_low = (resp.text or "").lower()
                    raw_ra = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
                    ra_val: Optional[float] = None
                    if raw_ra is not None:
                        try:
                            ra_val = float(raw_ra)
                        except ValueError:
                            ra_val = None
                    is_daily = any(tok in body_low for tok in ("per day", "rpd", "tpd", "daily"))
                    if is_daily or (ra_val is not None and ra_val > 60.0):
                        self.api_errors += 1
                        raise RuntimeError(
                            f"HTTP 429 daily/long quota limit from {self.provider} "
                            f"(retry-after={raw_ra!r}): {resp.text[:400]}"
                        )
                    if attempt < self.max_retries:
                        self.rate_limit_retries += 1
                        wait = _retry_after_seconds(resp.headers, attempt)
                        print(
                            f"[LLM] HTTP 429 — sleeping {wait:.1f}s (retry {attempt + 1}/{self.max_retries})",
                            flush=True,
                        )
                        time.sleep(wait)
                        continue

                if status >= 400:
                    self.api_errors += 1
                    raise RuntimeError(f"HTTP {status} from {self.provider}: {resp.text[:300]}")

                data = resp.json()
                self.latencies_ms.append(latency_ms)
                self.calls += 1
                usage = data.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                self.total_tokens += int(usage.get("total_tokens", 0) or 0)
                return data
            except RuntimeError:
                raise
            except Exception as exc:
                self._last_call_ts = time.monotonic()
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(15.0, 2.0 * (2 ** attempt)))
                    continue
                self.api_errors += 1
                raise

        raise last_exc if last_exc is not None else RuntimeError("LLM request failed.")

    def act(
        self,
        task: str,
        feature_summary: Any,
        recent_actions: Optional[List[Tuple[Any, float]]] = None,
    ) -> Tuple[Any, str]:
        """Query the LLM and return ``(action, reasoning)``."""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPTS[task]},
            {"role": "user", "content": build_user_prompt(task, feature_summary, recent_actions)},
        ]
        data = self._request_completion(messages)
        content = (data["choices"][0]["message"]["content"] or "").strip()
        try:
            parsed = _extract_json(content)
        except Exception:
            self.parse_errors += 1
            raise

        reasoning = str(parsed.get("reasoning", ""))[:100]
        if task == "triage":
            raw_actions = parsed.get("actions")
            if not isinstance(raw_actions, list) or len(raw_actions) != 4:
                self.parse_errors += 1
                raise ValueError(f"Expected 4 triage actions, got: {content!r}")
            actions = [max(0, min(2, int(a))) for a in raw_actions]
            return actions, reasoning

        if "action" not in parsed:
            self.parse_errors += 1
            raise ValueError(f"Missing 'action' key in: {content!r}")
        action = max(0, min(2, int(parsed["action"])))
        return action, reasoning

    def get_stats(self) -> Dict[str, Any]:
        avg_lat = sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0
        return {
            "provider": self.provider,
            "model": self.model,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": round(avg_lat, 1),
            "parse_errors": self.parse_errors,
            "rate_limit_retries": self.rate_limit_retries,
            "api_errors": self.api_errors,
        }
