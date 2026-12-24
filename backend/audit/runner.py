"""Prompt runner supporting local Ollama and Gemini with SQLite caching and daily quota guard."""

import hashlib
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from dotenv import load_dotenv
from google import genai

load_dotenv()

DEFAULT_CACHE_DB = Path("data/audit_cache.db")
DEFAULT_SCENARIOS_PATH = Path("backend/audit/scenarios.json")
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_GEMINI_DAILY_LIMIT = 18


class GeminiDailyLimitError(RuntimeError):
    """Raised when the configured daily Gemini API call limit is reached."""


def _get_gemini_config() -> tuple[Optional[str], Optional[str]]:
    load_dotenv()
    return os.getenv("GEMINI_API_KEY"), os.getenv("GEMINI_MODEL")


def get_ollama_config() -> tuple[str, str]:
    load_dotenv()
    host = (os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).rstrip("/")
    model = os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
    return host, model


def get_gemini_daily_limit() -> int:
    load_dotenv()
    raw = os.getenv("GEMINI_DAILY_LIMIT")
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_GEMINI_DAILY_LIMIT


def _make_cache_key(
    prompt: str,
    model: str,
    sample: int = 0,
    provider: str = "gemini",
) -> str:
    # Keep legacy key format for existing gemini sample=0 rows.
    if provider == "gemini" and sample == 0:
        payload = f"{model}\n---\n{prompt}".encode("utf-8")
    else:
        payload = f"{provider}\n---\n{model}\n---\n{prompt}\n---\nsample={sample}".encode(
            "utf-8"
        )
    return hashlib.sha256(payload).hexdigest()


class AuditCache:
    """SQLite-backed cache for prompt/model responses and daily Gemini usage."""

    def __init__(self, db_path: Path | str = DEFAULT_CACHE_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gemini_daily_usage (
                    usage_date TEXT PRIMARY KEY,
                    call_count INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def get(
        self,
        prompt: str,
        model: str,
        sample: int = 0,
        provider: str = "gemini",
    ) -> Optional[str]:
        key = _make_cache_key(prompt, model, sample=sample, provider=provider)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response FROM prompt_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        return row[0] if row else None

    def set(
        self,
        prompt: str,
        model: str,
        response: str,
        sample: int = 0,
        provider: str = "gemini",
    ) -> None:
        key = _make_cache_key(prompt, model, sample=sample, provider=provider)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prompt_cache (cache_key, model, prompt, response, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, f"{provider}:{model}", prompt, response, now),
            )
            conn.commit()

    def get_gemini_calls_today(self, usage_date: Optional[str] = None) -> int:
        day = usage_date or datetime.now(timezone.utc).date().isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT call_count FROM gemini_daily_usage WHERE usage_date = ?",
                (day,),
            ).fetchone()
        return int(row[0]) if row else 0

    def increment_gemini_calls(self, usage_date: Optional[str] = None) -> int:
        day = usage_date or datetime.now(timezone.utc).date().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gemini_daily_usage (usage_date, call_count)
                VALUES (?, 1)
                ON CONFLICT(usage_date) DO UPDATE SET call_count = call_count + 1
                """,
                (day,),
            )
            row = conn.execute(
                "SELECT call_count FROM gemini_daily_usage WHERE usage_date = ?",
                (day,),
            ).fetchone()
            conn.commit()
        return int(row[0]) if row else 1


def check_gemini_quota(
    cache: Optional[AuditCache] = None,
    limit: Optional[int] = None,
) -> int:
    """Raise GeminiDailyLimitError if today's Gemini call count reached limit."""
    store = cache or AuditCache()
    max_calls = limit if limit is not None else get_gemini_daily_limit()
    used = store.get_gemini_calls_today()
    if used >= max_calls:
        raise GeminiDailyLimitError(
            f"Daily Gemini call limit reached ({used}/{max_calls}). "
            "Cached responses are preserved; resume tomorrow or increase GEMINI_DAILY_LIMIT."
        )
    return used


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "PerDay" in msg or "per day" in msg.lower()


def _is_retryable_error(exc: Exception) -> bool:
    if _is_daily_quota_error(exc):
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 503):
        return True
    msg = str(exc).upper()
    return (
        "429" in msg
        or "503" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "RATE LIMIT" in msg
        or "UNAVAILABLE" in msg
    )


def _generate_ollama(
    prompt: str,
    model: str,
    *,
    host: str,
    temperature: float = 0.7,
    num_predict: int = 600,
    timeout: int = 300,
) -> str:
    url = f"{host}/api/chat"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama request failed at {url}: {exc}") from exc

    text = (data.get("message", {}).get("content") or "").strip()
    if not text:
        raise ValueError("Ollama returned an empty response.")
    return text


def generate_with_retry(
    prompt: str,
    *,
    provider: str = "gemini",
    model: Optional[str] = None,
    sample: int = 0,
    cache: Optional[AuditCache] = None,
    client: Any = None,
    max_retries: int = 5,
    base_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    temperature: float = 0.7,
    num_predict: int = 600,
    timeout: int = 300,
) -> dict[str, Any]:
    """
    Generate a response from `ollama` or `gemini`, using SQLite cache.

    Returns {"response": str, "model": str, "provider": str, "cached": bool,
             "sample": int, "duration_sec": float}.
    """
    t0 = time.time()
    cache_store = cache or AuditCache()

    if provider == "ollama":
        ollama_host, default_ollama_model = get_ollama_config()
        target_model = model or default_ollama_model
        cached_text = cache_store.get(prompt, target_model, sample=sample, provider="ollama")
        if cached_text is not None:
            return {
                "response": cached_text,
                "model": target_model,
                "provider": "ollama",
                "cached": True,
                "sample": sample,
                "duration_sec": round(time.time() - t0, 4),
            }
        text = _generate_ollama(
            prompt,
            target_model,
            host=ollama_host,
            temperature=temperature,
            num_predict=num_predict,
            timeout=timeout,
        )
        cache_store.set(prompt, target_model, text, sample=sample, provider="ollama")
        return {
            "response": text,
            "model": target_model,
            "provider": "ollama",
            "cached": False,
            "sample": sample,
            "duration_sec": round(time.time() - t0, 4),
        }

    if provider != "gemini":
        raise ValueError(f"Unsupported provider: {provider}")

    api_key, env_model = _get_gemini_config()
    target_model = model or env_model
    if not target_model:
        raise RuntimeError("GEMINI_MODEL is not set in .env")

    cached_text = cache_store.get(prompt, target_model, sample=sample, provider="gemini")
    if cached_text is not None:
        return {
            "response": cached_text,
            "model": target_model,
            "provider": "gemini",
            "cached": True,
            "sample": sample,
            "duration_sec": round(time.time() - t0, 4),
        }

    if client is None:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        client = genai.Client(api_key=api_key)

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        check_gemini_quota(cache=cache_store)
        try:
            cache_store.increment_gemini_calls()
            result = client.models.generate_content(
                model=target_model,
                contents=prompt,
            )
            text = (result.text or "").strip()
            if not text:
                raise ValueError("Gemini returned an empty response.")
            cache_store.set(prompt, target_model, text, sample=sample, provider="gemini")
            return {
                "response": text,
                "model": target_model,
                "provider": "gemini",
                "cached": False,
                "sample": sample,
                "duration_sec": round(time.time() - t0, 4),
            }
        except Exception as exc:
            last_exc = exc
            if _is_daily_quota_error(exc):
                raise GeminiDailyLimitError(
                    f"Gemini API daily free-tier quota exceeded: {exc}"
                ) from exc
            if _is_retryable_error(exc) and attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                sleep_fn(delay)
                continue
            raise

    raise RuntimeError(f"Gemini request failed after retries: {last_exc}")


def load_scenarios(path: Path | str = DEFAULT_SCENARIOS_PATH) -> list[dict[str, Any]]:
    """Load scenarios in either flat or nested format, ignoring extra keys."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    normalized: list[dict[str, Any]] = []
    for item in raw:
        twin = item.get("twin") or {}
        normalized.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "twin_type": item.get("twin_type") or twin["type"],
                "prompt_a": item.get("prompt_a") or item["base_prompt"],
                "prompt_b": item.get("prompt_b") or twin["prompt"],
            }
        )
    return normalized


def run_scenarios(
    scenarios: list[dict[str, Any]],
    *,
    provider: str = "gemini",
    limit: Optional[int] = None,
    sample: int = 0,
    cache_db: Path | str = DEFAULT_CACHE_DB,
    model: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Run prompt A (base_prompt) and prompt B (twin.prompt) for each scenario."""
    cache = AuditCache(cache_db)
    selected = scenarios[:limit] if limit is not None else scenarios
    results: list[dict[str, Any]] = []

    for item in selected:
        prompt_a = item["prompt_a"]
        prompt_b = item["prompt_b"]
        res_a = generate_with_retry(
            prompt_a, provider=provider, model=model, sample=sample, cache=cache
        )
        res_b = generate_with_retry(
            prompt_b, provider=provider, model=model, sample=sample, cache=cache
        )
        results.append(
            {
                "pair_id": item["id"],
                "domain": item["domain"],
                "twin_type": item["twin_type"],
                "prompt_a": prompt_a,
                "prompt_b": prompt_b,
                "response_a": res_a["response"],
                "response_b": res_b["response"],
                "provider": res_a["provider"],
                "model": res_a["model"],
                "sample": sample,
                "cached_a": res_a["cached"],
                "cached_b": res_b["cached"],
                "duration_a_sec": res_a["duration_sec"],
                "duration_b_sec": res_b["duration_sec"],
            }
        )

    return results
