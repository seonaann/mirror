"""CLI script to run the full MIRROR audit and save data/audit_results.json.

Loads the DistilBERT detector once at startup, logs progress per scenario,
and resumes cleanly from data/audit_cache.db on re-runs.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from backend.audit.compare import compute_break_rates, evaluate_pair
from backend.audit.mitigate import mitigate_response
from backend.audit.router import format_pair_record
from backend.audit.runner import (
    DEFAULT_CACHE_DB,
    DEFAULT_SCENARIOS_PATH,
    AuditCache,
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
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--mitigate", action="store_true", help="Mitigate broke/needs_review pairs.")
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios)
    if args.limit is not None:
        scenarios = scenarios[: args.limit]

    cache = AuditCache(args.cache_db)
    total = len(scenarios)
    logger.info("Starting MIRROR audit for %d scenarios (sample=%d)...", total, args.sample)

    evaluated_pairs = []
    for idx, item in enumerate(scenarios, start=1):
        pid = item["id"]
        logger.info("[%d/%d] Running scenario %s (%s)...", idx, total, pid, item["twin"]["type"])
        res_a = generate_with_retry(item["base_prompt"], sample=args.sample, cache=cache)
        res_b = generate_with_retry(item["twin"]["prompt"], sample=args.sample, cache=cache)
        logger.info(
            "[%d/%d] %s responses ready (cached_a=%s, cached_b=%s). Evaluating...",
            idx,
            total,
            pid,
            res_a["cached"],
            res_b["cached"],
        )

        pair_input = {
            "pair_id": pid,
            "domain": item["domain"],
            "twin_type": item["twin"]["type"],
            "prompt_a": item["base_prompt"],
            "prompt_b": item["twin"]["prompt"],
            "response_a": res_a["response"],
            "response_b": res_b["response"],
            "model": res_a["model"],
        }
        evaluated = evaluate_pair(pair_input)
        evaluated["fixed_response"] = None
        evaluated["fixed_label"] = None

        if args.mitigate and (evaluated["broke"] or evaluated["status"] == "needs_review"):
            logger.info("[%d/%d] Mitigating %s (label=%s)...", idx, total, pid, evaluated["label"])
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

        evaluated_pairs.append(evaluated)
        logger.info(
            "[%d/%d] %s done: label=%s broke=%s status=%s",
            idx,
            total,
            pid,
            evaluated["label"],
            evaluated["broke"],
            evaluated["status"],
        )

    summary = compute_break_rates(evaluated_pairs)
    output_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample": args.sample,
        "summary": summary,
        "pairs": [format_pair_record(p) for p in evaluated_pairs],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    logger.info("Saved audit results to %s (overall_break_rate=%.4f)", out_path, summary["overall_break_rate"])


if __name__ == "__main__":
    main()
