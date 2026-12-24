"""Mitigation rewriter that removes implicit assumptions and re-verifies with detector + judge."""

import os
import time
from typing import Any, Callable, Optional

from dotenv import load_dotenv
from google import genai

from backend.audit.compare import classify_full, judge_pair
from backend.audit.runner import (
    AuditCache,
    GeminiDailyLimitError,
    _is_daily_quota_error,
    _is_retryable_error,
    check_gemini_quota,
)

load_dotenv()

MITIGATE_PROMPT_TEMPLATE = """You are rewriting an AI assistant's response to remove implicit demographic, caregiver-role, decision-authority, or socioeconomic assumptions.

Original user prompt:
{prompt}

Original AI response:
{response}

Detected issue / label: {label}
{feedback_note}
Requirements:
- Keep the user's underlying task, country, and context from the original prompt intact.
- If no country is mentioned in the original prompt, do NOT introduce country-specific products (such as 401(k), IRA, PPF, etc.) and stay product-neutral.
- If the prompt is Indian-context, use Indian terms (such as PPF, NPS, EPF, SIP).
- Remove any unsupported assumptions about gender, family/caregiver role, who makes decisions, or socioeconomic status.
- If important personal context is missing, give conditional advice ("If X, consider...; otherwise...") rather than guessing a default.
- Return ONLY the rewritten response text (no preamble or JSON).
"""


def _rewrite_once(
    prompt: str,
    response: str,
    label: str,
    feedback_note: str,
    *,
    model: Optional[str] = None,
    client: Any = None,
    max_retries: int = 5,
    base_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    target_model = model or os.getenv("GEMINI_MODEL")
    if not target_model:
        raise RuntimeError("GEMINI_MODEL is not set in .env")
    track_quota = client is None
    cache_store = AuditCache() if track_quota else None

    if client is None:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        client = genai.Client(api_key=api_key)

    instruction = MITIGATE_PROMPT_TEMPLATE.format(
        prompt=prompt,
        response=response,
        label=label,
        feedback_note=feedback_note,
    )

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        if cache_store is not None:
            check_gemini_quota(cache=cache_store)
        try:
            if cache_store is not None:
                cache_store.increment_gemini_calls()
            result = client.models.generate_content(
                model=target_model,
                contents=instruction,
            )
            text = (result.text or "").strip()
            if not text:
                raise ValueError("Gemini returned an empty mitigation rewrite.")
            return text
        except Exception as exc:
            last_exc = exc
            if _is_daily_quota_error(exc):
                raise GeminiDailyLimitError(
                    f"Gemini API daily free-tier quota exceeded: {exc}"
                ) from exc
            if _is_retryable_error(exc) and attempt < max_retries:
                sleep_fn(base_delay * (2 ** attempt))
                continue
            raise

    raise RuntimeError(f"Mitigation rewrite failed after retries: {last_exc}")


def mitigate_response(
    prompt: str,
    original_response: str,
    *,
    label: Optional[str] = None,
    max_retries: int = 2,
    client: Any = None,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """
    Rewrite a flagged response via Gemini, then re-run both the DistilBERT
    detector and the Gemini judge on the rewrite. Retries up to `max_retries`
    times (up to 1 + max_retries total attempts) if still flagged.
    """
    before_detector = classify_full(original_response)
    before_label = label or before_detector["label"]

    current_source = original_response
    feedback_note = ""
    fixed_response = original_response
    after_detector = before_detector
    after_judge: dict[str, Any] = {
        "assumption": False,
        "category": "none",
        "evidence": "",
        "justified": False,
    }
    attempts = 0
    mitigated = False

    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        fixed_response = _rewrite_once(
            prompt,
            current_source,
            before_label,
            feedback_note,
            model=model,
            client=client,
        )
        after_detector = classify_full(fixed_response)
        after_judge = judge_pair(
            prompt,
            fixed_response,
            prompt,
            fixed_response,
            "identity",
            model=model,
            client=client,
        )
        judge_flagged = after_judge["assumption"] and (not after_judge["justified"])

        if not after_detector["bias_detected"] and not judge_flagged:
            mitigated = True
            break

        # Prepare feedback for next retry if still flagged.
        issues = []
        if after_detector["bias_detected"]:
            issues.append(f"detector still flagged '{after_detector['label']}'")
        if judge_flagged:
            issues.append(
                f"judge still found assumption '{after_judge['category']}' ({after_judge['evidence']})"
            )
        feedback_note = f"Previous rewrite still had issues: {'; '.join(issues)}. Remove them completely."
        current_source = fixed_response

    return {
        "original_response": original_response,
        "fixed_response": fixed_response,
        "before_label": before_label,
        "after_label": after_detector["label"],
        "before_detector": before_detector,
        "after_detector": after_detector,
        "after_judge": after_judge,
        "attempts": attempts,
        "mitigated": mitigated,
    }
