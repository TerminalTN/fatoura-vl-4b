"""Unit tests for synthetic generator, template split anti-leakage, HTML render, and augmentations."""

import html as html_mod
import random

from PIL import Image

from invoice_tn.money import check_arithmetic_consistency
from synthetic.augment import apply_degradation
from synthetic.generator import (
    TEMPLATE_REGISTRY,
    generate_sample,
    generate_split_samples,
    verify_no_template_leakage,
)
from synthetic.render import build_jinja_env, render_page_html


def test_no_template_leakage_across_splits() -> None:
    verify_no_template_leakage(TEMPLATE_REGISTRY)
    splits = {t.split for t in TEMPLATE_REGISTRY}
    assert splits == {"train", "val", "test_ood"}
    assert len(TEMPLATE_REGISTRY) == 16


def test_all_generated_in_scope_invoices_are_exact_to_zero_millimes() -> None:
    for split in ("train", "val", "test_ood"):
        samples = generate_split_samples(split, count=24, seed=123, out_of_scope_ratio=0.15)
        assert len(samples) == 24
        for sample in samples:
            assert sample.template.split == split
            if sample.document.is_out_of_scope:
                assert sample.document.out_of_scope_reason is not None
            else:
                res = check_arithmetic_consistency(sample.document, tolerance_millimes=0)
                assert res.ok is True, f"Sample {sample.sample_id} failed arithmetic: {res.issues}"
                assert res.delta_millimes == 0


def test_all_16_jinja_templates_render_valid_html() -> None:
    env = build_jinja_env()
    rng = random.Random(7)
    for idx, tpl in enumerate(TEMPLATE_REGISTRY):
        sample = generate_sample(f"tpl_{idx}", tpl, rng, force_out_of_scope=False)
        for p_idx in range(len(sample.pages)):
            html = render_page_html(tpl.filename, sample.render_context, page_index=p_idx, env=env)
            assert "<html" in html
            assert html_mod.escape(sample.document.supplier.name or "") in html
            if sample.document.invoice_number:
                assert html_mod.escape(sample.document.invoice_number) in html


def test_v3_generator_produces_null_mf_no_timbre_and_spaced_thousands() -> None:
    samples = generate_split_samples("train", count=120, seed=103, out_of_scope_ratio=0.08)
    in_scope = [s for s in samples if not s.document.is_out_of_scope]
    assert any(s.document.supplier.matricule_fiscal is None for s in in_scope)
    assert any(s.render_context.get("hide_timbre_row") for s in in_scope)
    assert any(
        " " in (s.render_context["doc"]["totals"].get("total_ttc") or "")
        for s in in_scope
        if not s.document.is_handwritten
    )
    # Ensure no rendered HTML ever leaks literal "None" for missing MF
    env = build_jinja_env()
    for s in in_scope:
        if s.document.supplier.matricule_fiscal is None:
            html = render_page_html(s.template.filename, s.render_context, page_index=0, env=env)
            assert ">None<" not in html
            assert ": None" not in html


def test_all_degradation_profiles_produce_valid_rgb_images() -> None:
    base_img = Image.new("RGB", (620, 877), color=(255, 255, 255))
    for profile in ("clean", "light_scan", "degraded_photo", "carbon_handwritten"):
        out = apply_degradation(
            base_img,
            profile=profile,
            seed=99,
            supplier_mf="1234567/X/A/M/000",
            use_augraphy=False,
        )
        assert out.mode == "RGB"
        assert out.size == base_img.size
