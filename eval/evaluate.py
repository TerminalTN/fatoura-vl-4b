"""CLI to benchmark Base vs Fine-tuned BF16 vs Quantized GGUF checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import click

from eval.metrics import (
    EvalRecord,
    compute_evaluation_report,
    format_comparison_csv,
    format_comparison_markdown,
)
from invoice_tn.db import InvoiceDB
from invoice_tn.money import DEFAULT_TOLERANCE_MILLIMES
from invoice_tn.preprocess import load_document_pages
from invoice_tn.schema import InvoiceTN, aggregate_pages
from invoice_tn.vlm_client import VLMClient


def evaluate_dataset(
    dataset_jsonl: Path,
    *,
    model_version: str,
    vlm_client: VLMClient,
    tolerance_millimes: int = DEFAULT_TOLERANCE_MILLIMES,
    predictions_out: Path | None = None,
    save_db_path: Path | None = None,
) -> dict[str, Any]:
    """Run VLM extraction over an eval JSONL dataset and compute stratified metrics."""
    base_dir = dataset_jsonl.parent
    records: list[EvalRecord] = []
    pred_lines: list[dict[str, Any]] = []

    db_ctx = InvoiceDB(save_db_path) if save_db_path is not None else None
    try:
        with dataset_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                sample_id = item["id"]
                stratum = item.get("stratum", "fr_clean")
                gt = InvoiceTN.model_validate(item["ground_truth"])

                # Accept either list of pre-rendered page images or a single PDF/image path
                image_entries = item.get("images") or ([item["file"]] if "file" in item else [])
                pages_png: list[bytes] = []
                file_hash = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()

                for img_rel in image_entries:
                    img_path = Path(img_rel)
                    if not img_path.is_absolute():
                        img_path = base_dir / img_path
                    doc = load_document_pages(img_path, deskew=False)
                    file_hash = doc.file_hash
                    pages_png.extend(doc.pages_png)

                page_models: list[InvoiceTN] = []
                page_raws: list[str] = []
                all_valid = len(pages_png) > 0

                for p_idx, png_bytes in enumerate(pages_png, start=1):
                    res = vlm_client.extract_page(
                        png_bytes,
                        page_number=p_idx,
                        total_pages=len(pages_png),
                    )
                    page_raws.append(res.raw_json_str)
                    if res.is_valid and res.parsed is not None:
                        page_models.append(res.parsed)
                    else:
                        all_valid = False

                prediction = aggregate_pages(page_models) if (all_valid and page_models) else None
                records.append(
                    EvalRecord(
                        sample_id=sample_id,
                        stratum=stratum,
                        ground_truth=gt,
                        prediction=prediction,
                        json_valid=prediction is not None,
                    )
                )
                pred_lines.append(
                    {
                        "id": sample_id,
                        "stratum": stratum,
                        "json_valid": prediction is not None,
                        "prediction": prediction.model_dump() if prediction else None,
                        "raw_pages": page_raws,
                    }
                )
                if db_ctx is not None and prediction is not None:
                    raw_store = page_raws[0] if len(page_raws) == 1 else json.dumps(page_raws)
                    db_ctx.upsert_invoice(
                        file_hash=file_hash,
                        model_version=model_version,
                        invoice=prediction,
                        raw_json=raw_store,
                        source_path=str(image_entries[0]) if image_entries else sample_id,
                    )
    finally:
        if db_ctx is not None:
            db_ctx.close()

    if predictions_out is not None:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with predictions_out.open("w", encoding="utf-8") as out_fh:
            for p in pred_lines:
                out_fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    return compute_evaluation_report(
        records,
        model_version=model_version,
        tolerance_millimes=tolerance_millimes,
    )


@click.group()
def main() -> None:
    """Harnais CLI d'évaluation avant/après fine-tuning et post-quantisation."""


@main.command("run")
@click.option("--dataset", "dataset_jsonl", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--model-version", required=True, help="Ex: base, qlora-bf16, qlora-q8_0, qlora-q4_k_m.")
@click.option("--base-url", default="http://localhost:8080/v1", show_default=True)
@click.option("--model", default="qwen3-vl-4b", show_default=True)
@click.option("--out", "report_out", required=True, type=click.Path(path_type=Path))
@click.option("--predictions-out", type=click.Path(path_type=Path), default=None)
@click.option("--save-db", "save_db_path", type=click.Path(path_type=Path), default=None)
@click.option("--tolerance", default=DEFAULT_TOLERANCE_MILLIMES, type=int, show_default=True)
def run_cmd(
    dataset_jsonl: Path,
    model_version: str,
    base_url: str,
    model: str,
    report_out: Path,
    predictions_out: Path | None,
    save_db_path: Path | None,
    tolerance: int,
) -> None:
    """Exécute l'inférence VLM sur un jeu annoté et écrit le rapport JSON stratifié."""
    with VLMClient(base_url=base_url, model=model) as client:
        report = evaluate_dataset(
            dataset_jsonl,
            model_version=model_version,
            vlm_client=client,
            tolerance_millimes=tolerance,
            predictions_out=predictions_out,
            save_db_path=save_db_path,
        )
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    click.echo(format_comparison_markdown([report]))


@main.command("compare")
@click.option(
    "--reports",
    "report_paths",
    required=True,
    multiple=True,
    type=click.Path(exists=True, path_type=Path),
    help="Rapports JSON dans l'ordre (ex: --reports base.json --reports bf16.json --reports q8_0.json).",
)
@click.option("--out-md", type=click.Path(path_type=Path), default=None)
@click.option("--out-csv", type=click.Path(path_type=Path), default=None)
def compare_cmd(
    report_paths: tuple[Path, ...],
    out_md: Path | None,
    out_csv: Path | None,
) -> None:
    """Compare plusieurs rapports JSON (Base vs Fine-tuné BF16 vs GGUF) en Markdown et CSV."""
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in report_paths]
    md = format_comparison_markdown(reports)
    csv_text = format_comparison_csv(reports)

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_csv.write_text(csv_text, encoding="utf-8")
    click.echo(md)


if __name__ == "__main__":
    main()
