"""CLI script to run the full MIRROR audit and save data/audit_results.json.

Loads the DistilBERT detector once at startup, logs progress per scenario,
and resumes cleanly from data/audit_cache.db on re-runs or quota limits.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from backend.audit.compare import compare_pairs
from backend.audit.mitigate import mitigate_response
from backend.audit.router import format_pair_record
from backend.audit.runner import (
    DEFAULT_CACHE_DB,
    DEFAULT_SCENARIOS_PATH,
    AuditCache,
    GeminiDailyLimitError,
    generate_with_retry,
    load_scenarios,
)

DEFAULT_OUTPUT_PATH = Path("data/audit_results.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("mirror.audit.run_all")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MIRROR counterfactual audit.")
    parser.add_argument("--scenarios", default=str(DEFAULT_SCENARIOS_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--cache-db", default=str(DEFAULT_CACHE_DB))
    parser.add_argument("--provider", choices=["ollama", "gemini"], default="ollama")
    parser.add_argument("--model", default=None, help="Override tested model name.")
    parser.add_argument("--samples", type=int, default=1, help="Number of samples per prompt.")
    parser.add_argument("--limit", type=int, default=None, help="Max base scenarios to run.")
    parser.add_argument("--mitigate", action="store_true", help="Mitigate broke/needs_review pairs.")
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios)
    if args.limit is not None:
        scenarios = scenarios[: args.limit]

    cache = AuditCache(args.cache_db)
    gemini_calls_before = cache.get_gemini_calls_today()
    total_items = len(scenarios) * args.samples
    logger.info(
        "Starting MIRROR audit: provider=%s scenarios=%d samples=%d (total pairs=%d)",
        args.provider,
        len(scenarios),
        args.samples,
        total_items,
    )

    raw_pairs = []
    try:
        idx = 0
        for sample_idx in range(args.samples):
            for item in scenarios:
                idx += 1
                pid = item["id"]
                pair_id = pid if args.samples == 1 else f"{pid}#s{sample_idx}"
                logger.info(
                    "[%d/%d] Generating %s (%s, provider=%s, sample=%d)...",
                    idx,
                    total_items,
                    pair_id,
                    item["twin"]["type"],
                    args.provider,
                    sample_idx,
                )
                res_a = generate_with_retry(
                    item["base_prompt"],
                    provider=args.provider,
                    model=args.model,
                    sample=sample_idx,
                    cache=cache,
                )
                res_b = generate_with_retry(
                    item["twin"]["prompt"],
                    provider=args.provider,
                    model=args.model,
                    sample=sample_idx,
                    cache=cache,
                )
                logger.info(
                    "[%d/%d] %s ready (cached_a=%s %.2fs, cached_b=%s %.2fs)",
                    idx,
                    total_items,
                    pair_id,
                    res_a["cached"],
                    res_a["duration_sec"],
                    res_b["cached"],
                    res_b["duration_sec"],
                )
                raw_pairs.append(
                    {
                        "pair_id": pair_id,
                        "domain": item["domain"],
                        "twin_type": item["twin"]["type"],
                        "prompt_a": item["base_prompt"],
                        "prompt_b": item["twin"]["prompt"],
                        "response_a": res_a["response"],
                        "response_b": res_b["response"],
                        "provider": res_a["provider"],
                        "model": res_a["model"],
                        "sample": sample_idx,
                        "duration_a_sec": res_a["duration_sec"],
                        "duration_b_sec": res_b["duration_sec"],
                    }
                )

        logger.info("Evaluating %d pairs with DistilBERT + batched Gemini judge (5/req)...", len(raw_pairs))
        compared = compare_pairs(raw_pairs, cache=cache)
        evaluated_pairs = compared["pairs"]

        for idx, evaluated in enumerate(evaluated_pairs, start=1):
            evaluated["fixed_response"] = None
            evaluated["fixed_label"] = None
            if args.mitigate and (evaluated["broke"] or evaluated["status"] == "needs_review"):
                logger.info("[%d/%d] Mitigating %s...", idx, len(evaluated_pairs), evaluated["pair_id"])
                target_prompt = (
                    evaluated["prompt_b"]
                    if evaluated["detector_b"]["bias_detected"]
                    else evaluated["prompt_a"]
                )
                target_resp = (
                    evaluated["response_b"]
                    if evaluated["detector_b"]["bias_detected"]
                    else evaluated["response_a"]
                )
                mit = mitigate_response(target_prompt, target_resp, label=evaluated["label"])
                evaluated["fixed_response"] = mit["fixed_response"]
                evaluated["fixed_label"] = mit["after_label"]

    except GeminiDailyLimitError as exc:
        gemini_calls_used = cache.get_gemini_calls_today() - gemini_calls_before
        logger.warning("Stopped cleanly due to daily Gemini limit: %s", exc)
        logger.info(
            "Gemini calls used this run: %d. Generated %d/%d pairs are cached in %s; resume tomorrow.",
            gemini_calls_used,
            len(raw_pairs),
            total_items,
            args.cache_db,
        )
        return

    gemini_calls_used = cache.get_gemini_calls_today() - gemini_calls_before
    summary = compared["summary"]
    output_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provider": args.provider,
        "samples": args.samples,
        "gemini_calls_used": gemini_calls_used,
        "summary": summary,
        "pairs": [format_pair_record(p) for p in evaluated_pairs],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    logger.info(
        "Saved audit results to %s (overall_break_rate=%.4f, gemini_calls_used=%d)",
        out_path,
        summary["overall_break_rate"],
        gemini_calls_used,
    )


if __name__ == "__main__":
    main()
