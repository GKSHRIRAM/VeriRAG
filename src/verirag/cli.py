"""Typer CLI entrypoint for VeriRAG."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from verirag.config import load_config
from verirag.db.registry import DocumentRegistry
from verirag.ingest.indexer import FilingIndexer
from verirag.retrieval.qdrant_store import QdrantHybridStore

app = typer.Typer(
    name="verirag",
    help="VeriRAG: verifiable RAG and 4-tier evaluation CLI for SEC 10-K filings.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def _root_callback() -> None:
    """VeriRAG command group."""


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
    registry.apply_schema()
    console.print("[green]PostgreSQL schema applied successfully.[/green]")

    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )
    store.ensure_collection()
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
    config_path: Path = typer.Option(
        Path("config.yaml"),
        "--config",
        help="Path to VeriRAG YAML configuration file.",
    ),
) -> None:
    """Run SHA-256 check, Docling parsing, and hybrid Qdrant indexing over PDF filings."""
    cfg = load_config(config_path)
    registry = DocumentRegistry(cfg.env.postgres_dsn)
    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )
    indexer = FilingIndexer(cfg=cfg, registry=registry, store=store)

    if path.is_file():
        outcomes = [indexer.ingest_file(path, manifest_path=path.parent / "manifest.yaml")]
    elif path.is_dir():
        outcomes = indexer.ingest_directory(path)
    else:
        console.print(f"[red]Path not found: {path}[/red]")
        raise typer.Exit(code=1)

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


if __name__ == "__main__":
    app()
