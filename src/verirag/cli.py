"""Typer CLI entrypoint for VeriRAG."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import psycopg
import typer
from rich.console import Console
from rich.panel import Panel

from verirag.config import TierName, load_config
from verirag.db.registry import DocumentRegistry
from verirag.eval.harness import AblationHarness
from verirag.eval.judge import GroqJudge
from verirag.eval.stats import render_benchmark_report
from verirag.generation.agent import GroqCaller, OpenAICompatibleCaller, VeriRAGAgent
from verirag.ingest.indexer import FilingIndexer, HybridEmbedder
from verirag.retrieval.qdrant_store import QdrantHybridStore, SearchFilter
from verirag.retrieval.reranker import CrossEncoderReranker

app = typer.Typer(
    name="verirag",
    help="VeriRAG: verifiable RAG and 4-tier evaluation CLI for SEC 10-K filings.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def _root_callback() -> None:
    """VeriRAG command group."""


def _print_connection_error(service: str, exc: Exception) -> None:
    console.print(
        f"[red]Cannot connect to {service}.[/red] "
        "Start Docker services with [bold]docker desktop start[/bold] and "
        "[bold]docker compose up -d --wait[/bold] first.\n"
        f"[dim]{exc}[/dim]"
    )


@app.command("init-db")
def init_db(
    config_path: Path = typer.Option(
        Path("config.yaml"),
        "--config",
        help="Path to VeriRAG YAML configuration file.",
    ),
) -> None:
    """Apply PostgreSQL schema and create/verify Qdrant hybrid collection and indexes."""
    cfg = load_config(config_path)

    registry = DocumentRegistry(cfg.env.postgres_dsn)
    try:
        registry.apply_schema()
    except psycopg.OperationalError as exc:
        _print_connection_error("PostgreSQL", exc)
        raise typer.Exit(code=1) from None
    console.print("[green]PostgreSQL schema applied successfully.[/green]")

    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )
    try:
        store.ensure_collection()
    except Exception as exc:
        _print_connection_error("Qdrant", exc)
        raise typer.Exit(code=1) from None
    console.print(
        f"[green]Qdrant collection '{cfg.qdrant.collection_name}' "
        "and payload indexes verified.[/green]"
    )


@app.command("ingest")
def ingest(
    path: Path = typer.Option(
        Path("data/raw_pdfs"),
        "--path",
        help="Directory containing SEC 10-K / 10-K/A PDF filings.",
    ),
    parser_backend: str | None = typer.Option(
        None,
        "--parser",
        help="Override parser backend: 'fast_layout' or 'docling'.",
    ),
    config_path: Path = typer.Option(
        Path("config.yaml"),
        "--config",
        help="Path to VeriRAG YAML configuration file.",
    ),
) -> None:
    """Run SHA-256 check, layout-aware parsing, and hybrid Qdrant indexing over PDF filings."""
    cfg = load_config(config_path)
    if parser_backend is not None:
        if parser_backend not in {"fast_layout", "docling"}:
            raise typer.BadParameter("Expected --parser to be 'fast_layout' or 'docling'.")
        cfg = cfg.model_copy(
            update={"chunking": cfg.chunking.model_copy(update={"parser_backend": parser_backend})}
        )
    registry = DocumentRegistry(cfg.env.postgres_dsn)
    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )
    indexer = FilingIndexer(cfg=cfg, registry=registry, store=store)

    try:
        if path.is_file():
            outcomes = [indexer.ingest_file(path, manifest_path=path.parent / "manifest.yaml")]
        elif path.is_dir():
            outcomes = indexer.ingest_directory(path)
        else:
            console.print(f"[red]Path not found: {path}[/red]")
            raise typer.Exit(code=1)
    except psycopg.OperationalError as exc:
        _print_connection_error("PostgreSQL", exc)
        raise typer.Exit(code=1) from None

    counts = {"indexed": 0, "amended": 0, "skipped_unchanged": 0, "failed": 0}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
        console.print(
            f"[cyan]{outcome.status}[/cyan] {outcome.pdf_path.name} "
            f"(sha256={outcome.file_sha256[:12]}..., chunks={outcome.chunk_count})"
        )
    console.print(
        f"[bold]Summary:[/bold] indexed={counts['indexed']}, amended={counts['amended']}, "
        f"skipped_unchanged={counts['skipped_unchanged']}, failed={counts['failed']}"
    )


@app.command("query")
def query(
    question: str = typer.Argument(..., help="Financial analysis question to answer."),
    tier: str = typer.Option(
        "tier4_full",
        "--tier",
        help="Ablation tier configuration to run.",
    ),
    ticker: str | None = typer.Option(None, "--ticker", help="Filter by single ticker."),
    fiscal_year: int | None = typer.Option(
        None,
        "--fiscal-year",
        help="Filter by fiscal year.",
    ),
    sector: str | None = typer.Option(None, "--sector", help="Filter by sector."),
    section: str | None = typer.Option(None, "--section", help="Filter by SEC section."),
    config_path: Path = typer.Option(
        Path("config.yaml"),
        "--config",
        help="Path to VeriRAG YAML configuration file.",
    ),
) -> None:
    """Execute a single grounded query and display answer, citations, latency, and cost."""
    cfg = load_config(config_path)
    if tier not in cfg.eval.tiers:
        raise typer.BadParameter(
            f"Unknown tier '{tier}'. Valid options: {', '.join(cfg.eval.tiers)}"
        )
    validated_tier = cast(TierName, tier)
    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )
    embedder = HybridEmbedder(
        dense_model=cfg.qdrant.dense_model,
        sparse_model=cfg.qdrant.sparse_model,
    )
    reranker = CrossEncoderReranker(
        model_name=cfg.reranker.model,
        timeout_ms=cfg.reranker.timeout_ms,
    )
    if cfg.reranker.warmup_on_start and tier == "tier4_full":
        reranker.warmup()

    caller = GroqCaller(api_key=cfg.env.groq_api_key, model_cfg=cfg.groq.generator)
    agent = VeriRAGAgent(
        cfg=cfg,
        store=store,
        embedder=embedder,
        reranker=reranker,
        caller=caller,
    )
    search_filter = SearchFilter(
        ticker=ticker,
        fiscal_year=fiscal_year,
        sector=sector,
        section=section,
    )
    try:
        resp = asyncio.run(agent.answer(question, tier=validated_tier, filters=search_filter))
    finally:
        reranker.close()

    t = resp.telemetry
    console.print(Panel(resp.answer, title=f"VeriRAG ({tier})", border_style="green"))
    console.print(f"[bold]Citations:[/bold] {', '.join(resp.citations) or '(none)'}")
    console.print(
        f"[bold]Telemetry:[/bold] retrieval={t.retrieval_latency_ms:.1f}ms | "
        f"rerank={t.rerank_status} ({t.rerank_latency_ms:.1f}ms, "
        f"fallback={t.rerank_fallback_used}) | "
        f"llm={t.llm_latency_ms:.1f}ms | tools={t.tool_calls_count} | "
        f"tokens={t.input_tokens}/{t.output_tokens} | cost=${t.estimated_cost_usd:.6f}"
    )


@app.command("eval")
def run_eval(
    all_tiers: bool = typer.Option(
        False,
        "--all-tiers",
        help="Run all 4 unconfounded ablation tiers.",
    ),
    tier: list[str] | None = typer.Option(
        None,
        "--tier",
        help="Specific tier(s) to run (repeatable).",
    ),
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        help="Resume or assign an explicit SQLite evaluation run ID.",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        help="Optional cap on number of dataset queries to evaluate.",
    ),
    dataset_path: Path | None = typer.Option(
        None,
        "--dataset",
        help="Optional override path to evaluation JSONL dataset.",
    ),
    provider: str = typer.Option(
        "auto",
        "--provider",
        help="LLM provider: 'auto', 'coarena', or 'groq'.",
    ),
    concurrency: int = typer.Option(
        0,
        "--concurrency",
        help="Concurrent eval workers (0 = auto: 4 for coarena, 1 for groq).",
    ),
    config_path: Path = typer.Option(
        Path("config.yaml"),
        "--config",
        help="Path to VeriRAG YAML configuration file.",
    ),
) -> None:
    """Execute the 4-tier ablation harness against live LLM APIs and save to SQLite."""
    cfg = load_config(config_path)
    if provider not in {"auto", "coarena", "groq"}:
        raise typer.BadParameter(
            f"Unknown provider '{provider}'. Valid options: auto, coarena, groq."
        )
    if all_tiers or not tier:
        target_tiers: list[TierName] = list(cfg.eval.tiers)
    else:
        invalid = [t for t in tier if t not in cfg.eval.tiers]
        if invalid:
            raise typer.BadParameter(
                f"Unknown tier(s): {', '.join(invalid)}. Valid options: {', '.join(cfg.eval.tiers)}"
            )
        target_tiers = [cast(TierName, t) for t in tier]

    coarena_key = cfg.env.coarena_api_key.strip()
    coarena_ok = bool(coarena_key) and coarena_key != "replace_me"
    if provider == "coarena" or (provider == "auto" and coarena_ok):
        active_provider = "coarena"
        base_url = (cfg.env.coarena_base_url or cfg.llm.base_url).rstrip("/")
        gen_model = cfg.llm.model
        judge_model = "gpt-6-1-terra"
        gen_caller: GroqCaller | OpenAICompatibleCaller = OpenAICompatibleCaller(
            api_key=coarena_key,
            base_url=base_url,
            model=gen_model,
            temperature=0.0,
            max_tokens=1024,
            min_delay_seconds=0.2,
            max_retries=4,
        )
        judge_caller: GroqCaller | OpenAICompatibleCaller = OpenAICompatibleCaller(
            api_key=coarena_key,
            base_url=base_url,
            model=judge_model,
            temperature=0.0,
            max_tokens=512,
            min_delay_seconds=0.2,
            max_retries=4,
        )
        effective_concurrency = concurrency if concurrency > 0 else 4
    else:
        active_provider = "groq"
        gen_model = cfg.groq.generator.model
        judge_model = cfg.groq.judge.model
        gen_caller = GroqCaller(api_key=cfg.env.groq_api_key, model_cfg=cfg.groq.generator)
        judge_caller = GroqCaller(api_key=cfg.env.groq_api_key, model_cfg=cfg.groq.judge)
        effective_concurrency = concurrency if concurrency > 0 else 1

    console.print(
        f"[cyan]Running eval[/cyan] provider={active_provider} "
        f"gen={gen_model} judge={judge_model} "
        f"tiers={len(target_tiers)} concurrency={effective_concurrency}"
    )

    registry = DocumentRegistry(cfg.env.postgres_dsn)
    corpus_count = len(registry.get_active_documents())
    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )
    embedder = HybridEmbedder(
        dense_model=cfg.qdrant.dense_model,
        sparse_model=cfg.qdrant.sparse_model,
    )
    reranker = CrossEncoderReranker(
        model_name=cfg.reranker.model,
        timeout_ms=cfg.reranker.timeout_ms,
    )
    if cfg.reranker.warmup_on_start and "tier4_full" in target_tiers:
        reranker.warmup()

    agent = VeriRAGAgent(
        cfg=cfg,
        store=store,
        embedder=embedder,
        reranker=reranker,
        caller=gen_caller,
        context_max_chars=10000 if active_provider == "groq" else 16000,
    )
    judge = GroqJudge(caller=judge_caller, model_cfg=cfg.groq.judge)
    harness = AblationHarness(
        cfg=cfg,
        agent=agent,
        judge=judge,
        generator_model_name=gen_model,
        judge_model_name=judge_model,
    )

    try:
        completed_id = asyncio.run(
            harness.run(
                tiers=target_tiers,
                run_id=run_id,
                corpus_count=corpus_count,
                dataset_path=dataset_path,
                limit=limit,
                concurrency=effective_concurrency,
            )
        )
    finally:
        reranker.close()

    console.print(
        f"[green]Evaluation run '{completed_id}' completed "
        f"({len(target_tiers)} tiers) -> {cfg.eval.sqlite_path}[/green]"
    )


@app.command("report")
def report(
    output: Path = typer.Option(
        Path("BENCHMARK_REPORT.md"),
        "--output",
        help="Destination path for the rendered Markdown benchmark report.",
    ),
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        help="Specific SQLite run ID to render (defaults to latest run).",
    ),
    config_path: Path = typer.Option(
        Path("config.yaml"),
        "--config",
        help="Path to VeriRAG YAML configuration file.",
    ),
) -> None:
    """Render BENCHMARK_REPORT.md with McNemar's test and failure taxonomy from SQLite."""
    cfg = load_config(config_path)
    render_benchmark_report(cfg.eval.sqlite_path, output, run_id=run_id)
    console.print(f"[green]Benchmark report written to {output}[/green]")


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the web server."),
    port: int = typer.Option(8000, "--port", help="Port for the web server."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
    no_warmup: bool = typer.Option(
        False,
        "--no-warmup",
        help="Skip ONNX cross-encoder warmup during server startup.",
    ),
    config_path: Path = typer.Option(
        Path("config.yaml"),
        "--config",
        help="Path to VeriRAG YAML configuration file.",
    ),
) -> None:
    """Launch the interactive VeriRAG chat UI and grounded API."""
    import uvicorn

    from verirag.web.app import create_app

    web_app = create_app(config_path=config_path, warmup=not no_warmup)
    console.print(f"[green]Starting VeriRAG chat interface at http://{host}:{port}[/green]")
    uvicorn.run(web_app, host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
