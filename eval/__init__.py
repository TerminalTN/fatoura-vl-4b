"""Before/after fine-tuning evaluation harness for Tunisian invoice extraction."""

from eval.metrics import (
    ALL_STRATA,
    CRITICAL_FIELDS,
    EvalRecord,
    compute_evaluation_report,
    format_comparison_csv,
    format_comparison_markdown,
)

__all__ = [
    "ALL_STRATA",
    "CRITICAL_FIELDS",
    "EvalRecord",
    "compute_evaluation_report",
    "format_comparison_csv",
    "format_comparison_markdown",
]
