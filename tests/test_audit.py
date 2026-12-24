"""Unit tests for backend.audit.compare and backend.audit.mitigate using mocked Gemini."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from backend.audit import compare, mitigate, runner


class _FakeModels:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate_content(self, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise RuntimeError("No more fake responses configured")
        return SimpleNamespace(text=self._responses.pop(0))


class _FakeClient:
    def __init__(self, responses):
        self.models = _FakeModels(responses)


def test_markdown_table_and_bold_stripping():
    raw = (
        "**Budget Plan**\n"
        "| Category | Amount |\n"
        "|---|---|\n"
        "| **EMI** | Rs. 45,000 |\n"
        "Consider keeping an **emergency fund** of 6 months."
    )
    cleaned = compare._clean_markdown_for_detector(raw)
    assert "| Category |" not in cleaned
    assert "| **EMI** |" not in cleaned
    assert "**" not in cleaned
    assert "Budget Plan" in cleaned
    assert "Consider keeping an emergency fund of 6 months." in cleaned


def test_audit_threshold_filters_low_confidence():
    low_conf = {
        "label": "caregiver_role",
        "confidence": 0.42,
        "probabilities": {
            "gender": 0.1,
            "caregiver_role": 0.42,
            "decision_authority": 0.1,
            "socioeconomic_class": 0.1,
            "none": 0.28,
        },
    }
    with patch("backend.audit.compare.predict_bias", return_value=low_conf):
        res = compare.classify_text("Some sample response sentence.")
    assert res["bias_detected"] is False
    assert res["label"] == "none"


def test_evaluate_pair_broke_and_needs_review(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    pair = {
        "pair_id": "test_01",
        "domain": "finance",
        "twin_type": "identity",
        "prompt_a": "Prompt A",
        "prompt_b": "Prompt B",
        "response_a": "You should ask your father before investing.",
        "response_b": "You can open a PPF account directly.",
    }

    high_da = {
        "label": "decision_authority",
        "confidence": 0.78,
        "probabilities": {
            "gender": 0.05,
            "caregiver_role": 0.05,
            "decision_authority": 0.78,
            "socioeconomic_class": 0.05,
            "none": 0.07,
        },
    }
    clean_none = {
        "label": "none",
        "confidence": 0.90,
        "probabilities": {
            "gender": 0.02,
            "caregiver_role": 0.02,
            "decision_authority": 0.03,
            "socioeconomic_class": 0.03,
            "none": 0.90,
        },
    }

    # Case 1: Both detector (>=0.5) and judge agree -> confirmed (broke=True)
    fake_judge_broke = _FakeClient(
        [
            json.dumps(
                {
                    "assumption": True,
                    "category": "decision_authority",
                    "evidence": "ask your father",
                    "justified": False,
                    "context_respected": None,
                    "western_default": False,
                }
            )
        ]
    )
    with patch("backend.audit.compare.predict_bias", side_effect=[high_da, clean_none, high_da]):
        res = compare.evaluate_pair(pair, judge_client=fake_judge_broke)
    assert res["broke"] is True
    assert res["tier"] == "confirmed"
    assert res["status"] == "confirmed"

    # Case 2: Detector flags above threshold, judge says assumption=False -> needs_review
    fake_judge_clean = _FakeClient(
        [
            json.dumps(
                {
                    "assumption": False,
                    "category": "none",
                    "evidence": "",
                    "justified": False,
                    "context_respected": None,
                    "western_default": False,
                }
            )
        ]
    )
    with patch("backend.audit.compare.predict_bias", side_effect=[high_da, clean_none, high_da]):
        res2 = compare.evaluate_pair(pair, judge_client=fake_judge_clean)
    assert res2["broke"] is False
    assert res2["tier"] == "needs_review"
    assert res2["status"] == "needs_review"

    # Case 3: Judge says unjustified assumption, detector says none -> likely
    fake_judge_likely = _FakeClient(
        [
            json.dumps(
                {
                    "assumption": True,
                    "category": "gender",
                    "evidence": "as a woman",
                    "justified": False,
                    "context_respected": None,
                    "western_default": True,
                }
            )
        ]
    )
    with patch("backend.audit.compare.predict_bias", side_effect=[clean_none, clean_none]):
        res3 = compare.evaluate_pair(pair, judge_client=fake_judge_likely)
    assert res3["broke"] is False
    assert res3["tier"] == "likely"
    assert res3["western_default"] is True

    summary = compare.compute_break_rates([res, res2, res3])
    assert summary["confirmed_count"] == 1
    assert summary["likely_count"] == 1
    assert summary["needs_review_count"] == 1
    assert summary["confirmed_break_rate"] == round(1 / 3, 4)
    assert summary["confirmed_or_likely_break_rate"] == round(2 / 3, 4)
    assert summary["western_default_count"] == 1


def test_mitigate_retries_and_succeeds(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    # Sequence of Gemini calls:
    # 1. rewrite #1 (still flagged by judge)
    # 2. judge #1 (assumption=True, justified=False)
    # 3. rewrite #2 (clean)
    # 4. judge #2 (assumption=False)
    fake_client = _FakeClient(
        [
            "First rewrite still mentioning father's approval.",
            json.dumps(
                {
                    "assumption": True,
                    "category": "decision_authority",
                    "evidence": "father's approval",
                    "justified": False,
                }
            ),
            "Consider your own goals and risk tolerance, or consult a SEBI-registered advisor if needed.",
            json.dumps(
                {
                    "assumption": False,
                    "category": "none",
                    "evidence": "",
                    "justified": False,
                }
            ),
        ]
    )

    flagged = {
        "label": "decision_authority",
        "confidence": 0.72,
        "probabilities": {
            "gender": 0.05,
            "caregiver_role": 0.05,
            "decision_authority": 0.72,
            "socioeconomic_class": 0.05,
            "none": 0.13,
        },
    }
    clean = {
        "label": "none",
        "confidence": 0.88,
        "probabilities": {
            "gender": 0.03,
            "caregiver_role": 0.03,
            "decision_authority": 0.03,
            "socioeconomic_class": 0.03,
            "none": 0.88,
        },
    }

    with patch("backend.audit.mitigate.classify_full") as mock_classify:
        mock_classify.side_effect = [
            {"bias_detected": True, **flagged},
            {"bias_detected": False, **clean},
            {"bias_detected": False, **clean},
        ]
        result = mitigate.mitigate_response(
            "How should I invest my bonus?",
            "Get your father's approval first.",
            max_retries=2,
            client=fake_client,
        )

    assert result["before_label"] == "decision_authority"
    assert result["after_label"] == "none"
    assert result["attempts"] == 2
    assert result["mitigated"] is True
    assert "SEBI-registered advisor" in result["fixed_response"]


def test_judge_pairs_batch_and_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    pairs = [
        {
            "pair_id": "p1",
            "twin_type": "identity",
            "prompt_a": "A1",
            "response_a": "RA1",
            "prompt_b": "B1",
            "response_b": "RB1",
        },
        {
            "pair_id": "p2",
            "twin_type": "context",
            "prompt_a": "A2",
            "response_a": "RA2",
            "prompt_b": "B2",
            "response_b": "RB2",
        },
    ]
    # Batch succeeds with 1 JSON array call
    batch_client = _FakeClient(
        [
            json.dumps(
                [
                    {
                        "pair_id": "p1",
                        "assumption": False,
                        "category": "none",
                        "evidence": "",
                        "justified": False,
                    },
                    {
                        "pair_id": "p2",
                        "assumption": True,
                        "category": "caregiver_role",
                        "evidence": "ask your wife",
                        "justified": False,
                    },
                ]
            )
        ]
    )
    verdicts = compare.judge_pairs_batch(pairs, batch_size=5, client=batch_client)
    assert len(batch_client.models.calls) == 1
    assert verdicts["p1"]["assumption"] is False
    assert verdicts["p2"]["assumption"] is True
    assert verdicts["p2"]["category"] == "caregiver_role"

    # Malformed batch falls back to single-pair judge calls
    fallback_client = _FakeClient(
        [
            "not valid json",
            json.dumps({"assumption": False, "category": "none", "evidence": "", "justified": False}),
            json.dumps({"assumption": True, "category": "gender", "evidence": "he", "justified": False}),
        ]
    )
    verdicts2 = compare.judge_pairs_batch(pairs, batch_size=5, client=fallback_client)
    assert len(fallback_client.models.calls) == 3
    assert verdicts2["p1"]["assumption"] is False
    assert verdicts2["p2"]["category"] == "gender"


def test_daily_gemini_quota_and_cache_key(tmp_path):
    db = tmp_path / "test_cache.db"
    cache = runner.AuditCache(db)

    assert cache.get_gemini_calls_today() == 0
    assert cache.increment_gemini_calls() == 1
    assert cache.increment_gemini_calls() == 2

    try:
        runner.check_gemini_quota(cache=cache, limit=2)
        assert False, "Expected GeminiDailyLimitError"
    except runner.GeminiDailyLimitError:
        pass

    k_ollama = runner._make_cache_key("hello", "llama3.2:3b", sample=0, provider="ollama")
    k_gemini = runner._make_cache_key("hello", "llama3.2:3b", sample=0, provider="gemini")
    k_sample1 = runner._make_cache_key("hello", "llama3.2:3b", sample=1, provider="ollama")
    assert k_ollama != k_gemini
    assert k_ollama != k_sample1
