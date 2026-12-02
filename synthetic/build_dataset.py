"""CLI to build the synthetic Tunisian invoice dataset and Colab `.tar` archive."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import click

from invoice_tn.vlm_client import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from synthetic.augment import degrade_png_bytes
from synthetic.generator import (
    SplitName,
    generate_split_samples,
    verify_no_template_leakage,
)
from synthetic.render import PlaywrightRenderer, build_jinja_env, render_page_html


def _write_sha256_manifest(archive_path: Path) -> Path:
    hasher = hashlib.sha256()
    with archive_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    manifest_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
    manifest_path.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    return manifest_path


def build_synthetic_dataset(
    *,
    out_dir: Path,
    n_train: int = 3600,
    n_val: int = 400,
    n_test: int = 500,
    seed: int = 42,
    tar_path: Path | None = None,
) -> dict[str, int]:
    """Generate, render, degrade, and package train/val/test_ood splits."""
    verify_no_template_leakage()
    out_dir.mkdir(parents=True, exist_ok=True)
    jinja_env = build_jinja_env()

    split_specs: list[tuple[SplitName, int, int]] = [
        ("train", n_train, seed),
        ("val", n_val, seed + 10_000),
        ("test_ood", n_test, seed + 20_000),
    ]
    counts: dict[str, int] = {}

    with PlaywrightRenderer() as renderer:
        for split, count, split_seed in split_specs:
            samples = generate_split_samples(split, count, seed=split_seed)
            img_dir = out_dir / "images" / split
            img_dir.mkdir(parents=True, exist_ok=True)

            jsonl_path = out_dir / f"{split}.jsonl"
            meta_path = out_dir / f"{split}_eval.jsonl"
            page_records = 0

            with (
                jsonl_path.open("w", encoding="utf-8") as conv_fh,
                meta_path.open("w", encoding="utf-8") as eval_fh,
            ):
                for s_idx, sample in enumerate(samples):
                    page_paths: list[str] = []
                    for p_idx, page_model in enumerate(sample.pages):
                        html = render_page_html(
                            sample.template.filename,
                            sample.render_context,
                            page_index=p_idx,
                            env=jinja_env,
                        )
                        raw_png = renderer.html_to_png(html)
                        degraded_png = degrade_png_bytes(
                            raw_png,
                            profile=sample.template.degradation_profile,
                            seed=split_seed + s_idx * 10 + p_idx,
                            supplier_mf=page_model.supplier.matricule_fiscal,
                        )
                        rel_img = f"images/{split}/{sample.sample_id}_p{p_idx + 1}.png"
                        (out_dir / rel_img).write_bytes(degraded_png)
                        page_paths.append(rel_img)

                        # Unsloth / Qwen3-VL multimodal conversation record (1 record per page)
                        conversation = {
                            "id": f"{sample.sample_id}_p{p_idx + 1}",
                            "image": rel_img,
                            "stratum": sample.stratum,
                            "template_id": sample.template.template_id,
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image", "image": rel_img},
                                        {
                                            "type": "text",
                                            "text": USER_PROMPT_TEMPLATE.format(
                                                page_number=p_idx + 1,
                                                total_pages=len(sample.pages),
                                            ),
                                        },
                                    ],
                                },
                                {
                                    "role": "assistant",
                                    "content": page_model.model_dump_json(),
                                },
                            ],
                        }
                        conv_fh.write(json.dumps(conversation, ensure_ascii=False) + "\n")
                        page_records += 1

                    # Document-level evaluation record
                    eval_rec = {
                        "id": sample.sample_id,
                        "stratum": sample.stratum,
                        "template_id": sample.template.template_id,
                        "images": page_paths,
                        "ground_truth": sample.document.model_dump(),
                    }
                    eval_fh.write(json.dumps(eval_rec, ensure_ascii=False) + "\n")
                    if (s_idx + 1) % 100 == 0 or (s_idx + 1) == len(samples):
                        print(f"[{split}] {s_idx + 1}/{len(samples)} factures ({page_records} pages)", flush=True)

            counts[split] = page_records

    if tar_path is not None:
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w") as tar:
            tar.add(out_dir, arcname=out_dir.name)
        _write_sha256_manifest(tar_path)

    return counts


@click.command()
@click.option("--out", "out_dir", type=click.Path(path_type=Path), default=Path("data/synthetic"), show_default=True)
@click.option("--n-train", default=3600, type=int, show_default=True)
@click.option("--n-val", default=400, type=int, show_default=True)
@click.option("--n-test", default=500, type=int, show_default=True)
@click.option("--seed", default=42, type=int, show_default=True)
@click.option("--tar", "tar_path", type=click.Path(path_type=Path), default=None)
def main(
    out_dir: Path,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
    tar_path: Path | None,
) -> None:
    """Génère les splits synthétiques (train/val/test_ood) et l'archive Colab optionnelle."""
    counts = build_synthetic_dataset(
        out_dir=out_dir,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        seed=seed,
        tar_path=tar_path,
    )
    click.echo(f"Dataset généré dans {out_dir} : {counts}")
    if tar_path is not None:
        click.echo(f"Archive Colab créée : {tar_path} (+ manifeste .sha256)")


if __name__ == "__main__":
    main()
