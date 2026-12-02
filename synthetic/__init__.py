"""Synthetic Tunisian invoice dataset generator (HTML/Playwright + degradations)."""

from synthetic.generator import (
    TEMPLATE_REGISTRY,
    SyntheticSample,
    TemplateSpec,
    generate_sample,
    generate_split_samples,
    verify_no_template_leakage,
)

__all__ = [
    "TEMPLATE_REGISTRY",
    "SyntheticSample",
    "TemplateSpec",
    "generate_sample",
    "generate_split_samples",
    "verify_no_template_leakage",
]
