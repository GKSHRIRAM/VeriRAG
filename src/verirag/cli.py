"""Typer CLI entrypoint for VeriRAG."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from verirag.config import load_config
from verirag.db.registry import DocumentRegistry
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


if __name__ == "__main__":
    app()
