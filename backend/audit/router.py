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

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.audit.compare import compare_pairs
from backend.audit.mitigate import mitigate_response
from backend.audit.runner import (
    DEFAULT_CACHE_DB,
    DEFAULT_SCENARIOS_PATH,
    load_scenarios,
    run_scenarios,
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
                summary_json TEXT NOT NULL
            )
            """
        )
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


def save_audit_run(
    audit_id: str,
    summary: dict[str, Any],
    pairs: list[dict[str, Any]],
    db_path: Path = DEFAULT_CACHE_DB,
) -> None:
    _init_audit_tables(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO audit_runs (audit_id, created_at, summary_json) VALUES (?, ?, ?)",
            (audit_id, now, json.dumps(summary)),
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
        "status": p["status"],
        "fixed_response": p.get("fixed_response"),
        "fixed_label": p.get("fixed_label"),
    }


@router.post("/audit/run")
def run_audit_endpoint(request: AuditRunRequest = AuditRunRequest()):
    scenarios = load_scenarios(DEFAULT_SCENARIOS_PATH)
    raw_pairs = run_scenarios(
        scenarios,
        limit=request.limit,
        sample=request.sample,
    )
    compared = compare_pairs(raw_pairs)
    pairs = compared["pairs"]

    for p in pairs:
        p["fixed_response"] = None
        p["fixed_label"] = None
        if request.mitigate_flagged and (p["broke"] or p["status"] == "needs_review"):
            target_prompt = p["prompt_b"] if p["detector_b"]["bias_detected"] else p["prompt_a"]
            target_resp = p["response_b"] if p["detector_b"]["bias_detected"] else p["response_a"]
            mit = mitigate_response(target_prompt, target_resp, label=p["label"])
            p["fixed_response"] = mit["fixed_response"]
            p["fixed_label"] = mit["after_label"]

    audit_id = uuid.uuid4().hex[:12]
    save_audit_run(audit_id, compared["summary"], pairs)

    return {
        "audit_id": audit_id,
        "summary": compared["summary"],
        "pairs_count": len(pairs),
    }


@router.get("/audit/{audit_id}")
def get_audit_run(audit_id: str):
    _init_audit_tables()
    with sqlite3.connect(DEFAULT_CACHE_DB) as conn:
        row = conn.execute(
            "SELECT audit_id, created_at, summary_json FROM audit_runs WHERE audit_id = ?",
            (audit_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Audit run not found.")
    return {
        "audit_id": row[0],
        "created_at": row[1],
        "summary": json.loads(row[2]),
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
