"""Statistical significance (McNemar's test), latency percentiles, and report renderer."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

PAIRWISE_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("tier2_dense_calc", "tier1_dense_only"),
    ("tier3_hybrid_calc", "tier2_dense_calc"),
    ("tier4_full", "tier3_hybrid_calc"),
    ("tier4_full", "tier1_dense_only"),
)

CATEGORY_LABELS: dict[str, str] = {
    "single_hop_factoid": "Single-Hop",
    "multi_step_arithmetic": "Multi-Step Arithmetic",
    "cross_company_comparative": "Cross-Company",
    "unanswerable": "Unanswerable",
}


@dataclass(frozen=True)
class McNemarResult:
    """Result of an exact two-sided McNemar's test over paired binary outcomes."""

    n_pairs: int
    both_correct: int
    a_only_correct: int
    b_only_correct: int
    both_wrong: int
    p_value: float
    significant_005: bool


def mcnemar_test(a_correct: list[int], b_correct: list[int]) -> McNemarResult:
    """Compute exact two-sided McNemar's test comparing system A vs baseline B."""
    if len(a_correct) != len(b_correct):
        raise ValueError("McNemar inputs must have equal length.")

    both_correct = 0
    a_only = 0
    b_only = 0
    both_wrong = 0
    for a, b in zip(a_correct, b_correct, strict=True):
        a_ok = int(bool(a))
        b_ok = int(bool(b))
        if a_ok and b_ok:
            both_correct += 1
        elif a_ok and not b_ok:
            a_only += 1
        elif not a_ok and b_ok:
            b_only += 1
        else:
            both_wrong += 1

    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(a_only, discordant, 0.5, alternative="two-sided").pvalue)

    return McNemarResult(
        n_pairs=len(a_correct),
        both_correct=both_correct,
        a_only_correct=a_only,
        b_only_correct=b_only,
        both_wrong=both_wrong,
        p_value=p_val,
        significant_005=p_val < 0.05,
    )


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a list of floats."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_vals[low])
    weight = rank - low
    return float(sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight)


def _mean(values: list[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _fmt_float(value: float | None, decimals: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.1f}%"


def _binary_outcome(row: dict[str, Any]) -> int | None:
    if row["expected_abstention"]:
        return int(row["abstention_correct"]) if row["abstention_correct"] is not None else None
    if row["numerical_accuracy"] is not None:
        return int(row["numerical_accuracy"])
    if row["faithfulness"] is not None:
        return 1 if float(row["faithfulness"]) >= 0.7 else 0
    return None


def _load_run_and_results(
    sqlite_path: Path,
    run_id: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    try:
        if run_id is None:
            run_row = conn.execute(
                "SELECT * FROM eval_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        else:
            run_row = conn.execute(
                "SELECT * FROM eval_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if run_row is None:
            raise ValueError(f"No evaluation run found in {sqlite_path} (run_id={run_id}).")
        run_meta = dict(run_row)
        result_rows = conn.execute(
            "SELECT * FROM eval_results WHERE run_id = ? ORDER BY tier, query_id",
            (run_meta["run_id"],),
        ).fetchall()
        return run_meta, [dict(r) for r in result_rows]
    finally:
        conn.close()


def render_benchmark_report(
    sqlite_path: Path | str,
    output_path: Path | str,
    *,
    run_id: str | None = None,
) -> str:
    """Render the exact 5-section BENCHMARK_REPORT.md from SQLite evaluation results."""
    run_meta, rows = _load_run_and_results(Path(sqlite_path), run_id=run_id)
    tiers_present = list(dict.fromkeys(str(r["tier"]) for r in rows))
    total_cost = sum(
        float(r["estimated_cost_usd"] or 0.0) + float(r["judge_cost_usd"] or 0.0)
        for r in rows
    )

    lines: list[str] = [
        "# VeriRAG Benchmark Report",
        "",
        "## 1. Run Metadata",
        "",
        f"- **Timestamp:** {run_meta.get('started_at') or datetime.now(UTC).isoformat()}",
        f"- **Run ID:** `{run_meta['run_id']}`",
        f"- **Git SHA:** `{run_meta.get('git_sha', 'unknown')}`",
        f"- **Generator Model:** `{run_meta.get('generator_model', 'openai/gpt-oss-120b')}`",
        f"- **Judge Model:** `{run_meta.get('judge_model', 'qwen/qwen3.8-27b')}`",
        f"- **Corpus Count:** {run_meta.get('corpus_count', 0)}",
        f"- **Total USD Cost:** ${total_cost:.6f}",
        "",
        "## 2. 4-Tier Ablation Summary Table",
        "",
        "| Tier | Faithfulness | Relevance | Context Recall | Num. Acc. | Abstention | "
        "Rerank Fallback % | p50/p95/p99 ms | Cost ($) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in tiers_present}
    for row in rows:
        by_tier[str(row["tier"])].append(row)

    for tier in tiers_present:
        t_rows = by_tier[tier]
        faith = _mean([r["faithfulness"] for r in t_rows])
        rel = _mean([r["answer_relevance"] for r in t_rows])
        rec = _mean([r["context_recall"] for r in t_rows])
        num_acc = _mean([r["numerical_accuracy"] for r in t_rows])
        abst = _mean([r["abstention_correct"] for r in t_rows])
        fallbacks = [1.0 if r["rerank_fallback_used"] else 0.0 for r in t_rows]
        fallback_rate = _mean(fallbacks)
        totals_ms = [
            float(r["retrieval_latency_ms"] or 0.0)
            + float(r["rerank_latency_ms"] or 0.0)
            + float(r["llm_latency_ms"] or 0.0)
            for r in t_rows
        ]
        p50 = percentile(totals_ms, 50)
        p95 = percentile(totals_ms, 95)
        p99 = percentile(totals_ms, 99)
        tier_cost = sum(
            float(r["estimated_cost_usd"] or 0.0) + float(r["judge_cost_usd"] or 0.0)
            for r in t_rows
        )
        lines.append(
            f"| `{tier}` | {_fmt_float(faith)} | {_fmt_float(rel)} | {_fmt_float(rec)} | "
            f"{_fmt_pct(num_acc)} | {_fmt_pct(abst)} | {_fmt_pct(fallback_rate)} | "
            f"{p50:.1f}/{p95:.1f}/{p99:.1f} | ${tier_cost:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Pairwise Significance (McNemar's Test)",
            "",
            "| Comparison | Pairs (n) | A-only | B-only | p-value | Significant (p < 0.05) |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    lookup: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["tier"]), str(r["query_id"])): r for r in rows
    }
    query_ids = sorted({str(r["query_id"]) for r in rows})
    for tier_a, tier_b in PAIRWISE_COMPARISONS:
        a_vals: list[int] = []
        b_vals: list[int] = []
        for qid in query_ids:
            ra = lookup.get((tier_a, qid))
            rb = lookup.get((tier_b, qid))
            if ra is None or rb is None:
                continue
            oa = _binary_outcome(ra)
            ob = _binary_outcome(rb)
            if oa is None or ob is None:
                continue
            a_vals.append(oa)
            b_vals.append(ob)
        if not a_vals:
            lines.append(f"| `{tier_a} vs {tier_b}` | 0 | 0 | 0 | N/A | No |")
            continue
        res = mcnemar_test(a_vals, b_vals)
        sig_str = "Yes" if res.significant_005 else "No"
        lines.append(
            f"| `{tier_a} vs {tier_b}` | {res.n_pairs} | {res.a_only_correct} | "
            f"{res.b_only_correct} | {res.p_value:.4f} | {sig_str} |"
        )

    lines.extend(
        [
            "",
            "## 4. Category Breakdown",
            "",
            "| Tier | Category | Count | Num. Acc. / Abstention | Faithfulness | Context Recall |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for tier in tiers_present:
        t_rows = by_tier[tier]
        for cat_key, cat_label in CATEGORY_LABELS.items():
            c_rows = [r for r in t_rows if str(r["category"]) == cat_key]
            if not c_rows:
                continue
            if cat_key == "unanswerable":
                acc = _mean([r["abstention_correct"] for r in c_rows])
            else:
                acc = _mean([r["numerical_accuracy"] for r in c_rows])
            faith = _mean([r["faithfulness"] for r in c_rows])
            rec = _mean([r["context_recall"] for r in c_rows])
            lines.append(
                f"| `{tier}` | {cat_label} | {len(c_rows)} | {_fmt_pct(acc)} | "
                f"{_fmt_float(faith)} | {_fmt_float(rec)} |"
            )

    lines.extend(
        [
            "",
            "## 5. Failure Taxonomy",
            "",
            "| Query ID | Tier | Category | Root-Cause Tag | Rationale |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    failed_rows = [r for r in rows if r.get("failure_tag")]
    failed_rows.sort(
        key=lambda r: (0 if r["tier"] == "tier4_full" else 1, str(r["query_id"]))
    )
    if not failed_rows:
        lines.append("| (none) | — | — | — | No tagged failures in this run. |")
    else:
        for fr in failed_rows[:5]:
            rationale = str(fr.get("rationale") or "").replace("|", "/").replace("\n", " ")[:120]
            lines.append(
                f"| `{fr['query_id']}` | `{fr['tier']}` | {fr['category']} | "
                f"`{fr['failure_tag']}` | {rationale} |"
            )

    markdown = "\n".join(lines) + "\n"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    return markdown
