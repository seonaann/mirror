"""Gemini prompt runner with SQLite caching and HTTP 429 retry logic."""

import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from dotenv import load_dotenv
from google import genai

load_dotenv()

DEFAULT_CACHE_DB = Path("data/audit_cache.db")
DEFAULT_SCENARIOS_PATH = Path("backend/audit/scenarios.json")


def _get_gemini_config() -> tuple[Optional[str], Optional[str]]:
    load_dotenv()
    return os.getenv("GEMINI_API_KEY"), os.getenv("GEMINI_MODEL")


def _make_cache_key(prompt: str, model: str, sample: int = 0) -> str:
    if sample == 0:
        payload = f"{model}\n---\n{prompt}".encode("utf-8")
    else:
        payload = f"{model}\n---\n{prompt}\n---\nsample={sample}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class AuditCache:
    """SQLite-backed cache for Gemini prompt/model responses."""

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
            conn.commit()

    def get(self, prompt: str, model: str, sample: int = 0) -> Optional[str]:
        key = _make_cache_key(prompt, model, sample=sample)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response FROM prompt_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        return row[0] if row else None

    def set(self, prompt: str, model: str, response: str, sample: int = 0) -> None:
        key = _make_cache_key(prompt, model, sample=sample)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prompt_cache (cache_key, model, prompt, response, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, model, prompt, response, now),
            )
            conn.commit()


def _is_retryable_error(exc: Exception) -> bool:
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


def generate_with_retry(
    prompt: str,
    *,
    model: Optional[str] = None,
    sample: int = 0,
    cache: Optional[AuditCache] = None,
    client: Any = None,
    max_retries: int = 5,
    base_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """
    Send a prompt to Gemini, using SQLite cache and retrying on HTTP 429/503.

    Returns {"response": str, "model": str, "cached": bool, "sample": int}.
    """
    api_key, env_model = _get_gemini_config()
    target_model = model or env_model
    if not target_model:
        raise RuntimeError("GEMINI_MODEL is not set in .env")

    cache_store = cache or AuditCache()
    cached_text = cache_store.get(prompt, target_model, sample=sample)
    if cached_text is not None:
        return {"response": cached_text, "model": target_model, "cached": True, "sample": sample}

    if client is None:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        client = genai.Client(api_key=api_key)

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            result = client.models.generate_content(
                model=target_model,
                contents=prompt,
            )
            text = (result.text or "").strip()
            if not text:
                raise ValueError("Gemini returned an empty response.")
            cache_store.set(prompt, target_model, text, sample=sample)
            return {"response": text, "model": target_model, "cached": False, "sample": sample}
        except Exception as exc:
            last_exc = exc
            if _is_retryable_error(exc) and attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                sleep_fn(delay)
                continue
            raise

    raise RuntimeError(f"Gemini request failed after retries: {last_exc}")


def load_scenarios(path: Path | str = DEFAULT_SCENARIOS_PATH) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_scenarios(
    scenarios: list[dict[str, Any]],
    *,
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
        prompt_a = item["base_prompt"]
        prompt_b = item["twin"]["prompt"]
        res_a = generate_with_retry(prompt_a, model=model, sample=sample, cache=cache)
        res_b = generate_with_retry(prompt_b, model=model, sample=sample, cache=cache)
        results.append(
            {
                "pair_id": item["id"],
                "domain": item["domain"],
                "twin_type": item["twin"]["type"],
                "prompt_a": prompt_a,
                "prompt_b": prompt_b,
                "response_a": res_a["response"],
                "response_b": res_b["response"],
                "model": res_a["model"],
                "cached_a": res_a["cached"],
                "cached_b": res_b["cached"],
            }
        )

    return results
