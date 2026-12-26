"""Resumable 4-tier unconfounded ablation harness backed by SQLite."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from verirag.config import TierName, VeriRAGConfig
from verirag.eval.judge import GroqJudge
from verirag.generation.agent import TIER_CONFIGS, VeriRAGAgent
from verirag.retrieval.qdrant_store import SearchFilter

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id          TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    completed_at    TEXT NULL,
    git_sha         TEXT NOT NULL,
    generator_model TEXT NOT NULL,
    judge_model     TEXT NOT NULL,
    corpus_count    INTEGER NOT NULL,
    dataset_path    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_results (
    run_id               TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    tier                 TEXT NOT NULL,
    query_id             TEXT NOT NULL,
    category             TEXT NOT NULL,
    expected_abstention  INTEGER NOT NULL,
    question             TEXT NOT NULL,
    gold_answer          TEXT NOT NULL,
    answer               TEXT NOT NULL,
    faithfulness         REAL NULL,
    answer_relevance     REAL NULL,
    context_recall       REAL NULL,
    numerical_accuracy   INTEGER NULL,
    abstention_correct   INTEGER NULL,
    failure_tag          TEXT NULL,
    rationale            TEXT NOT NULL,
    retrieval_latency_ms REAL NOT NULL,
    rerank_status        TEXT NOT NULL,
    rerank_latency_ms    REAL NOT NULL,
    rerank_fallback_used INTEGER NOT NULL,
    tool_calls_count     INTEGER NOT NULL,
    llm_latency_ms       REAL NOT NULL,
    input_tokens         INTEGER NOT NULL,
    output_tokens        INTEGER NOT NULL,
    estimated_cost_usd   REAL NOT NULL,
    judge_input_tokens   INTEGER NOT NULL,
    judge_output_tokens  INTEGER NOT NULL,
    judge_cost_usd       REAL NOT NULL,
    cited_doc_ids        TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    PRIMARY KEY (run_id, tier, query_id)
);
"""


def load_gold_dataset(dataset_path: Path | str) -> list[dict[str, Any]]:
    """Load gold evaluation queries from JSONL."""
    path = Path(dataset_path)
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        items.append(json.loads(stripped))
    return items


def read_git_sha(repo_root: Path = Path(".")) -> str:
    """Read HEAD commit SHA directly from .git without spawning subprocesses."""
    head_path = repo_root / ".git" / "HEAD"
    if not head_path.is_file():
        return "unknown"
    head_content = head_path.read_text(encoding="utf-8").strip()
    if head_content.startswith("ref: "):
        ref_rel = head_content[5:].strip()
        ref_path = repo_root / ".git" / ref_rel
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip()[:12]
        return "unknown"
    return head_content[:12]


class EvalRunStore:
    """SQLite persistence layer enabling resumable ablation runs."""

    def __init__(self, sqlite_path: Path | str) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SQLITE_SCHEMA)
            conn.commit()

    def ensure_run(
        self,
        *,
        run_id: str,
        git_sha: str,
        generator_model: str,
        judge_model: str,
        corpus_count: int,
        dataset_path: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO eval_runs (
                    run_id, started_at, git_sha, generator_model,
                    judge_model, corpus_count, dataset_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    datetime.now(UTC).isoformat(),
                    git_sha,
                    generator_model,
                    judge_model,
                    corpus_count,
                    dataset_path,
                ),
            )
            conn.commit()

    def mark_completed(self, run_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE eval_runs SET completed_at = ? WHERE run_id = ?",
                (datetime.now(UTC).isoformat(), run_id),
            )
            conn.commit()

    def completed_keys(self, run_id: str) -> set[tuple[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT tier, query_id FROM eval_results WHERE run_id = ?",
                (run_id,),
            ).fetchall()
        return {(str(tier), str(qid)) for tier, qid in rows}

    def save_result(self, row: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_results (
                    run_id, tier, query_id, category, expected_abstention,
                    question, gold_answer, answer,
                    faithfulness, answer_relevance, context_recall,
                    numerical_accuracy, abstention_correct, failure_tag, rationale,
                    retrieval_latency_ms, rerank_status, rerank_latency_ms,
                    rerank_fallback_used, tool_calls_count, llm_latency_ms,
                    input_tokens, output_tokens, estimated_cost_usd,
                    judge_input_tokens, judge_output_tokens, judge_cost_usd,
                    cited_doc_ids, created_at
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    row["run_id"],
                    row["tier"],
                    row["query_id"],
                    row["category"],
                    int(bool(row["expected_abstention"])),
                    row["question"],
                    row["gold_answer"],
                    row["answer"],
                    row["faithfulness"],
                    row["answer_relevance"],
                    row["context_recall"],
                    row["numerical_accuracy"],
                    row["abstention_correct"],
                    row["failure_tag"],
                    row["rationale"],
                    row["retrieval_latency_ms"],
                    row["rerank_status"],
                    row["rerank_latency_ms"],
                    int(bool(row["rerank_fallback_used"])),
                    row["tool_calls_count"],
                    row["llm_latency_ms"],
                    row["input_tokens"],
                    row["output_tokens"],
                    row["estimated_cost_usd"],
                    row["judge_input_tokens"],
                    row["judge_output_tokens"],
                    row["judge_cost_usd"],
                    json.dumps(row["cited_doc_ids"]),
                    datetime.now(UTC).isoformat(),
                ),
            )
            conn.commit()


class AblationHarness:
    """Executes unconfounded ablation tiers over gold_dataset.jsonl with resume support."""

    def __init__(
        self,
        *,
        cfg: VeriRAGConfig,
        agent: VeriRAGAgent,
        judge: GroqJudge,
        run_store: EvalRunStore | None = None,
        generator_model_name: str | None = None,
        judge_model_name: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.agent = agent
        self.judge = judge
        self.run_store = run_store or EvalRunStore(cfg.eval.sqlite_path)
        self.generator_model_name = generator_model_name or cfg.groq.generator.model
        self.judge_model_name = judge_model_name or cfg.groq.judge.model

    async def run(
        self,
        *,
        tiers: list[TierName] | None = None,
        run_id: str | None = None,
        corpus_count: int = 0,
        dataset_path: Path | str | None = None,
        limit: int | None = None,
        concurrency: int = 1,
    ) -> str:
        """Run requested ablation tiers and persist every result to SQLite."""
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        active_run_id = run_id or f"run_{stamp}_{uuid4().hex[:6]}"
        ds_path = Path(dataset_path or self.cfg.eval.dataset_path)
        queries = load_gold_dataset(ds_path)
        if limit is not None:
            queries = queries[:limit]

        target_tiers = tiers or list(self.cfg.eval.tiers)
        self.run_store.ensure_run(
            run_id=active_run_id,
            git_sha=read_git_sha(),
            generator_model=self.generator_model_name,
            judge_model=self.judge_model_name,
            corpus_count=corpus_count,
            dataset_path=str(ds_path),
        )
        already_done = self.run_store.completed_keys(active_run_id)
        sem = asyncio.Semaphore(max(1, concurrency))
        save_lock = asyncio.Lock()

        async def _eval_one(tier: TierName, tier_cfg: Any, query_spec: dict[str, Any]) -> None:
            query_id = str(query_spec["query_id"])
            if (tier, query_id) in already_done:
                return

            async with sem:
                tickers = query_spec.get("tickers") or None
                fiscal_years = query_spec.get("fiscal_years") or None
                # Restrict abstention checks to SEC corpus tickers so user uploads never leak in
                if query_spec.get("expected_abstention"):
                    search_filter = SearchFilter(tickers=list(self.cfg.corpus.tickers))
                else:
                    search_filter = SearchFilter(
                        tickers=tickers if tickers else None,
                        fiscal_years=fiscal_years if fiscal_years else None,
                    )

                agent_resp = await self.agent.answer(
                    query_spec["question"],
                    tier=tier,
                    filters=search_filter,
                )
                contexts = [c.text for c in agent_resp.chunks]
                scores = await self.judge.evaluate(
                    query_spec=query_spec,
                    answer=agent_resp.answer,
                    contexts=contexts,
                    tool_calls_count=agent_resp.telemetry.tool_calls_count,
                    tier_has_calculator=tier_cfg.calculator,
                )
                async with save_lock:
                    self.run_store.save_result(
                        {
                            "run_id": active_run_id,
                            "tier": tier,
                            "query_id": query_id,
                            "category": query_spec["category"],
                            "expected_abstention": bool(
                                query_spec.get("expected_abstention", False)
                            ),
                            "question": query_spec["question"],
                            "gold_answer": str(query_spec.get("gold_answer", "")),
                            "answer": agent_resp.answer,
                            "faithfulness": scores.faithfulness,
                            "answer_relevance": scores.answer_relevance,
                            "context_recall": scores.context_recall,
                            "numerical_accuracy": scores.numerical_accuracy,
                            "abstention_correct": scores.abstention_correct,
                            "failure_tag": scores.failure_tag,
                            "rationale": scores.rationale,
                            "retrieval_latency_ms": agent_resp.telemetry.retrieval_latency_ms,
                            "rerank_status": agent_resp.telemetry.rerank_status,
                            "rerank_latency_ms": agent_resp.telemetry.rerank_latency_ms,
                            "rerank_fallback_used": agent_resp.telemetry.rerank_fallback_used,
                            "tool_calls_count": agent_resp.telemetry.tool_calls_count,
                            "llm_latency_ms": agent_resp.telemetry.llm_latency_ms,
                            "input_tokens": agent_resp.telemetry.input_tokens,
                            "output_tokens": agent_resp.telemetry.output_tokens,
                            "estimated_cost_usd": agent_resp.telemetry.estimated_cost_usd,
                            "judge_input_tokens": scores.judge_input_tokens,
                            "judge_output_tokens": scores.judge_output_tokens,
                            "judge_cost_usd": scores.judge_cost_usd,
                            "cited_doc_ids": agent_resp.telemetry.cited_doc_ids,
                        }
                    )
                    already_done.add((tier, query_id))

        for tier in target_tiers:
            tier_cfg = TIER_CONFIGS[tier]
            pending = [q for q in queries if (tier, str(q["query_id"])) not in already_done]
            if not pending:
                continue
            if concurrency <= 1:
                for query_spec in pending:
                    await _eval_one(tier, tier_cfg, query_spec)
            else:
                await asyncio.gather(*(_eval_one(tier, tier_cfg, q) for q in pending))

        self.run_store.mark_completed(active_run_id)
        return active_run_id
