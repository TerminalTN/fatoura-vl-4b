"""CLI for batch invoice ingestion into DuckDB and predefined analytical SQL queries."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import click

from invoice_tn.db import DEFAULT_DB_PATH, InvoiceDB
from invoice_tn.money import DEFAULT_TOLERANCE_MILLIMES
from invoice_tn.preprocess import DEFAULT_MAX_SIDE, iter_document_files, load_document_pages
from invoice_tn.schema import InvoiceTN, aggregate_pages
from invoice_tn.vlm_client import VLMClient


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return f"{obj:.3f}"
    return str(obj)


def _format_rows(rows: list[dict[str, Any]], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(rows, ensure_ascii=False, indent=2, default=_json_default)
    if fmt == "csv":
        if not rows:
            return ""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: (f"{v:.3f}" if isinstance(v, Decimal) else v) for k, v in row.items()}
            )
        return buf.getvalue()

    # Plain readable table
    if not rows:
        return "(0 rows)"
    headers = list(rows[0].keys())
    str_rows = [
        [f"{row[h]:.3f}" if isinstance(row[h], Decimal) else ("" if row[h] is None else str(row[h])) for h in headers]
        for row in rows
    ]
    widths = [
        max(len(h), *(len(r[idx]) for r in str_rows))
        for idx, h in enumerate(headers)
    ]
    sep = " | "
    header_line = sep.join(h.ljust(widths[i]) for i, h in enumerate(headers))
    divider = "-+-".join("-" * w for w in widths)
    body = "\n".join(
        sep.join(cell.ljust(widths[i]) for i, cell in enumerate(r))
        for r in str_rows
    )
    return f"{header_line}\n{divider}\n{body}"


@dataclass(frozen=True)
class IngestSummary:
    total_files: int
    ingested: int
    out_of_scope: int
    failed: int


def ingest_directory(
    input_dir: Path | str,
    *,
    model_version: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    vlm_client: VLMClient | None = None,
    base_url: str = "http://localhost:8080/v1",
    model: str = "qwen3-vl-4b",
    dpi: int = 250,
    deskew: bool = True,
    max_side: int | None = DEFAULT_MAX_SIDE,
    extract_lines: bool = True,
) -> IngestSummary:
    """Ingest a folder of PDF/image invoices through the VLM into DuckDB."""
    files = iter_document_files(input_dir)
    own_client = vlm_client is None
    client = vlm_client or VLMClient(base_url=base_url, model=model)

    ingested = 0
    out_of_scope = 0
    failed = 0

    try:
        with InvoiceDB(db_path) as db:
            for file_path in files:
                try:
                    doc = load_document_pages(
                        file_path,
                        dpi=dpi,
                        deskew=deskew,
                        max_side=max_side,
                    )
                    if doc.is_out_of_scope and doc.out_of_scope_reason is not None:
                        inv = InvoiceTN.make_out_of_scope(
                            doc.out_of_scope_reason,
                            total_pages=doc.page_count,
                        )
                        db.upsert_invoice(
                            file_hash=doc.file_hash,
                            model_version=model_version,
                            invoice=inv,
                            raw_json=inv.model_dump_json(),
                            source_path=doc.source_path,
                        )
                        out_of_scope += 1
                        ingested += 1
                        continue

                    page_models: list[InvoiceTN] = []
                    page_raws: list[dict[str, Any]] = []
                    page_failed = False

                    for idx, png_bytes in enumerate(doc.pages_png, start=1):
                        res = client.extract_page(
                            png_bytes,
                            page_number=idx,
                            total_pages=doc.page_count,
                            extract_lines=extract_lines,
                        )
                        page_raws.append(
                            {
                                "page": idx,
                                "raw": json.loads(res.raw_json_str),
                                "latency_ms": round(res.latency_ms, 2),
                                "parse_error": res.parse_error,
                            }
                        )
                        if not res.is_valid or res.parsed is None:
                            page_failed = True
                        else:
                            page_models.append(res.parsed)

                    if page_failed or not page_models:
                        failed += 1
                        continue

                    invoice = aggregate_pages(page_models)
                    raw_payload: str | dict[str, Any] = (
                        page_raws[0]["raw"] if len(page_raws) == 1 else {"pages": page_raws}
                    )
                    db.upsert_invoice(
                        file_hash=doc.file_hash,
                        model_version=model_version,
                        invoice=invoice,
                        raw_json=raw_payload,
                        source_path=doc.source_path,
                    )
                    if invoice.is_out_of_scope:
                        out_of_scope += 1
                    ingested += 1
                except Exception as exc:
                    click.echo(f"[ERROR] {file_path}: {exc}", err=True)
                    failed += 1
    finally:
        if own_client:
            client.close()

    return IngestSummary(
        total_files=len(files),
        ingested=ingested,
        out_of_scope=out_of_scope,
        failed=failed,
    )


@click.group()
def main() -> None:
    """CLI fiscalite-tn : ingestion VLM et requêtage analytique DuckDB."""


@main.command("ingest")
@click.argument("input_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--model-version", required=True, help="Tag de version du modèle (ex. qwen3-vl-4b-q8_0).")
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=DEFAULT_DB_PATH, show_default=True)
@click.option("--base-url", default="http://localhost:8080/v1", show_default=True)
@click.option("--model", default="qwen3-vl-4b", show_default=True)
@click.option("--dpi", default=250, type=int, show_default=True)
@click.option(
    "--max-side",
    default=DEFAULT_MAX_SIDE,
    type=int,
    show_default=True,
    help="Dimension max (px) du plus grand côté avant envoi au VLM (0 = désactivé).",
)
@click.option("--no-deskew", is_flag=True, default=False)
@click.option(
    "--fast",
    is_flag=True,
    default=False,
    help="Mode rapide CPU : extrait en-têtes, totaux et TVA sans le détail des lignes (lines=[]).",
)
def ingest_cmd(
    input_dir: Path,
    model_version: str,
    db_path: Path,
    base_url: str,
    model: str,
    dpi: int,
    max_side: int,
    no_deskew: bool,
    fast: bool,
) -> None:
    """Ingère un dossier de factures (PDF/images) -> VLM -> Pydantic -> DuckDB."""
    summary = ingest_directory(
        input_dir,
        model_version=model_version,
        db_path=db_path,
        base_url=base_url,
        model=model,
        dpi=dpi,
        deskew=not no_deskew,
        max_side=max_side if max_side > 0 else None,
        extract_lines=not fast,
    )
    click.echo(
        f"Terminé : {summary.ingested}/{summary.total_files} ingérés "
        f"(dont {summary.out_of_scope} OUT_OF_SCOPE), {summary.failed} échecs."
    )


@main.group("query")
def query_group() -> None:
    """Requêtes analytiques SQL prédéfinies sur DuckDB."""


@query_group.command("by-supplier-month")
@click.option("--model-version", required=True)
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=DEFAULT_DB_PATH, show_default=True)
@click.option("--format", "fmt", type=click.Choice(["table", "json", "csv"]), default="table", show_default=True)
def query_by_supplier_month_cmd(model_version: str, db_path: Path, fmt: str) -> None:
    """Totaux exacts (DECIMAL) par fournisseur et par mois."""
    with InvoiceDB(db_path) as db:
        rows = db.query_by_supplier_month(model_version)
    click.echo(_format_rows(rows, fmt))


@query_group.command("anomalies")
@click.option("--model-version", required=True)
@click.option("--tolerance", default=DEFAULT_TOLERANCE_MILLIMES, type=int, show_default=True)
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=DEFAULT_DB_PATH, show_default=True)
@click.option("--format", "fmt", type=click.Choice(["table", "json", "csv"]), default="table", show_default=True)
def query_anomalies_cmd(model_version: str, tolerance: int, db_path: Path, fmt: str) -> None:
    """Liste des factures en anomalie mathématique."""
    with InvoiceDB(db_path) as db:
        rows = db.query_anomalies(model_version, tolerance_millimes=tolerance)
    click.echo(_format_rows(rows, fmt))


@query_group.command("compare-models")
@click.option("--v1", required=True, help="Première model_version (ex. base).")
@click.option("--v2", required=True, help="Seconde model_version (ex. qlora-q8_0).")
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=DEFAULT_DB_PATH, show_default=True)
@click.option("--format", "fmt", type=click.Choice(["table", "json", "csv"]), default="table", show_default=True)
def query_compare_models_cmd(v1: str, v2: str, db_path: Path, fmt: str) -> None:
    """Compare deux versions du VLM en SQL sur les mêmes file_hash."""
    with InvoiceDB(db_path) as db:
        res = db.query_compare_models(v1, v2)
    if fmt == "json":
        payload = {"v1": res.v1, "v2": res.v2, "summary": res.summary, "divergences": res.divergences}
        click.echo(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))
        return
    click.echo(f"=== Résumé comparaison : {res.v1} vs {res.v2} ===")
    click.echo(_format_rows([res.summary], fmt))
    if res.divergences:
        click.echo("\n=== Divergences détectées ===")
        click.echo(_format_rows(res.divergences, fmt))


if __name__ == "__main__":
    main()
