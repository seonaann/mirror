"""FastAPI router for MIRROR audit endpoints.

Imports backend.audit.compare and backend.audit.mitigate at module load time so
the DistilBERT detector is loaded once rather than per request.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from backend.audit.compare import compute_break_rates, evaluate_pair
from backend.audit.mitigate import mitigate_response
from backend.audit.runner import (
    DEFAULT_CACHE_DB,
    DEFAULT_SCENARIOS_PATH,
    AuditCache,
    generate_with_retry,
    load_scenarios,
)

router = APIRouter(tags=["audit"])


class AuditRunRequest(BaseModel):
    limit: Optional[int] = Field(default=None, ge=1, le=100)
    sample: int = Field(default=0, ge=0)
    mitigate_flagged: bool = False


class MitigateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=10000)
    response: str = Field(min_length=1, max_length=20000)
    label: Optional[str] = None
    max_retries: int = Field(default=2, ge=0, le=3)


def _init_audit_tables(db_path: Path = DEFAULT_CACHE_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_runs (
                audit_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'done',
                completed INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0,
                summary_json TEXT NOT NULL,
                error TEXT
            )
            """
        )
        # Migrate existing audit_runs table if created before status/progress columns.
        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(audit_runs)").fetchall()
        }
        if "status" not in cols:
            conn.execute("ALTER TABLE audit_runs ADD COLUMN status TEXT NOT NULL DEFAULT 'done'")
        if "completed" not in cols:
            conn.execute("ALTER TABLE audit_runs ADD COLUMN completed INTEGER NOT NULL DEFAULT 0")
        if "total" not in cols:
            conn.execute("ALTER TABLE audit_runs ADD COLUMN total INTEGER NOT NULL DEFAULT 0")
        if "error" not in cols:
            conn.execute("ALTER TABLE audit_runs ADD COLUMN error TEXT")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_pairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                audit_id TEXT NOT NULL,
                pair_id TEXT NOT NULL,
                twin_type TEXT NOT NULL,
                prompt_a TEXT NOT NULL,
                prompt_b TEXT NOT NULL,
                response_a TEXT NOT NULL,
                response_b TEXT NOT NULL,
                label TEXT NOT NULL,
                cue TEXT,
                broke INTEGER NOT NULL,
                status TEXT NOT NULL,
                fixed_response TEXT,
                fixed_label TEXT,
                FOREIGN KEY (audit_id) REFERENCES audit_runs(audit_id)
            )
            """
        )
        conn.commit()


_init_audit_tables()


def _create_run_record(audit_id: str, total: int, db_path: Path = DEFAULT_CACHE_DB) -> None:
    _init_audit_tables(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO audit_runs
            (audit_id, created_at, status, completed, total, summary_json, error)
            VALUES (?, ?, 'running', 0, ?, '{}', NULL)
            """,
            (audit_id, now, total),
        )
        conn.commit()


def _update_run_progress(audit_id: str, completed: int, db_path: Path = DEFAULT_CACHE_DB) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE audit_runs SET completed = ? WHERE audit_id = ?",
            (completed, audit_id),
        )
        conn.commit()


def save_audit_run(
    audit_id: str,
    summary: dict[str, Any],
    pairs: list[dict[str, Any]],
    db_path: Path = DEFAULT_CACHE_DB,
    status: str = "done",
    completed: Optional[int] = None,
    total: Optional[int] = None,
) -> None:
    _init_audit_tables(db_path)
    now = datetime.now(timezone.utc).isoformat()
    comp = completed if completed is not None else len(pairs)
    tot = total if total is not None else len(pairs)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO audit_runs
            (audit_id, created_at, status, completed, total, summary_json, error)
            VALUES (
                ?,
                COALESCE((SELECT created_at FROM audit_runs WHERE audit_id = ?), ?),
                ?, ?, ?, ?, NULL
            )
            """,
            (audit_id, audit_id, now, status, comp, tot, json.dumps(summary)),
        )
        conn.execute("DELETE FROM audit_pairs WHERE audit_id = ?", (audit_id,))
        for p in pairs:
            conn.execute(
                """
                INSERT INTO audit_pairs (
                    audit_id, pair_id, twin_type, prompt_a, prompt_b,
                    response_a, response_b, label, cue, broke, status,
                    fixed_response, fixed_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    p["pair_id"],
                    p["twin_type"],
                    p["prompt_a"],
                    p["prompt_b"],
                    p["response_a"],
                    p["response_b"],
                    p["label"],
                    p.get("cue"),
                    1 if p["broke"] else 0,
                    p["status"],
                    p.get("fixed_response"),
                    p.get("fixed_label"),
                ),
            )
        conn.commit()


def format_pair_record(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "pair_id": p["pair_id"],
        "twin_type": p["twin_type"],
        "prompt_a": p["prompt_a"],
        "prompt_b": p["prompt_b"],
        "response_a": p["response_a"],
        "response_b": p["response_b"],
        "label": p["label"],
        "cue": p.get("cue"),
        "broke": bool(p["broke"]),
        "tier": p.get("tier", p["status"]),
        "status": p["status"],
        "context_respected": p.get("context_respected"),
        "western_default": p.get("western_default", False),
        "fixed_response": p.get("fixed_response"),
        "fixed_label": p.get("fixed_label"),
    }


def _execute_audit_run(
    audit_id: str,
    scenarios: list[dict[str, Any]],
    sample: int,
    mitigate_flagged: bool,
    db_path: Path = DEFAULT_CACHE_DB,
) -> None:
    try:
        cache = AuditCache(db_path)
        evaluated_pairs: list[dict[str, Any]] = []
        total = len(scenarios)

        for idx, item in enumerate(scenarios, start=1):
            res_a = generate_with_retry(item["prompt_a"], sample=sample, cache=cache)
            res_b = generate_with_retry(item["prompt_b"], sample=sample, cache=cache)
            pair_input = {
                "pair_id": item["id"],
                "domain": item["domain"],
                "twin_type": item["twin_type"],
                "prompt_a": item["prompt_a"],
                "prompt_b": item["prompt_b"],
                "response_a": res_a["response"],
                "response_b": res_b["response"],
                "model": res_a["model"],
            }
            evaluated = evaluate_pair(pair_input)
            evaluated["fixed_response"] = None
            evaluated["fixed_label"] = None

            if mitigate_flagged and (evaluated["broke"] or evaluated["status"] == "needs_review"):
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
            _update_run_progress(audit_id, idx, db_path)

        summary = compute_break_rates(evaluated_pairs)
        save_audit_run(
            audit_id,
            summary,
            evaluated_pairs,
            db_path=db_path,
            status="done",
            completed=total,
            total=total,
        )
    except Exception as exc:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE audit_runs SET status = 'failed', error = ? WHERE audit_id = ?",
                (str(exc), audit_id),
            )
            conn.commit()


@router.post("/audit/run")
def run_audit_endpoint(
    background_tasks: BackgroundTasks,
    request: AuditRunRequest = AuditRunRequest(),
):
    scenarios = load_scenarios(DEFAULT_SCENARIOS_PATH)
    if request.limit is not None:
        scenarios = scenarios[: request.limit]

    audit_id = uuid.uuid4().hex[:12]
    total = len(scenarios)
    _create_run_record(audit_id, total)
    background_tasks.add_task(
        _execute_audit_run,
        audit_id,
        scenarios,
        request.sample,
        request.mitigate_flagged,
    )

    return {
        "audit_id": audit_id,
        "status": "running",
        "progress": {"completed": 0, "total": total},
    }


@router.get("/audit/results/latest")
def get_latest_audit_results():
    results_path = Path("data/audit_results.json")
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="No saved audit results found.")
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/audit/{audit_id}")
def get_audit_run(audit_id: str):
    _init_audit_tables()
    with sqlite3.connect(DEFAULT_CACHE_DB) as conn:
        row = conn.execute(
            """
            SELECT audit_id, created_at, status, completed, total, summary_json, error
            FROM audit_runs WHERE audit_id = ?
            """,
            (audit_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Audit run not found.")
    return {
        "audit_id": row[0],
        "created_at": row[1],
        "status": row[2],
        "progress": {"completed": row[3], "total": row[4]},
        "summary": json.loads(row[5]) if row[5] else {},
        "error": row[6],
    }


@router.get("/audit/{audit_id}/pairs")
def get_audit_pairs(audit_id: str):
    _init_audit_tables()
    with sqlite3.connect(DEFAULT_CACHE_DB) as conn:
        exists = conn.execute(
            "SELECT 1 FROM audit_runs WHERE audit_id = ?", (audit_id,)
        ).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Audit run not found.")
        rows = conn.execute(
            """
            SELECT pair_id, twin_type, prompt_a, prompt_b, response_a, response_b,
                   label, cue, broke, status, fixed_response, fixed_label
            FROM audit_pairs
            WHERE audit_id = ?
            ORDER BY id ASC
            """,
            (audit_id,),
        ).fetchall()

    return [
        {
            "pair_id": r[0],
            "twin_type": r[1],
            "prompt_a": r[2],
            "prompt_b": r[3],
            "response_a": r[4],
            "response_b": r[5],
            "label": r[6],
            "cue": r[7],
            "broke": bool(r[8]),
            "status": r[9],
            "fixed_response": r[10],
            "fixed_label": r[11],
        }
        for r in rows
    ]


@router.post("/mitigate")
def mitigate_endpoint(request: MitigateRequest):
    return mitigate_response(
        request.prompt,
        request.response,
        label=request.label,
        max_retries=request.max_retries,
    )
