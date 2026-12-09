"""Core package for Tunisian invoice VLM extraction and DuckDB analytics."""

from invoice_tn.money import (
    ArithmeticCheckResult,
    ComputedTotals,
    check_arithmetic_consistency,
    compute_invoice_totals,
    compute_line_ht,
    format_millimes,
    millimes_to_decimal,
    parse_millimes,
)
from invoice_tn.schema import (
    DocumentClass,
    InvoiceLine,
    InvoiceTN,
    InvoiceTotals,
    OutOfScopeReason,
    PartyInfo,
    TvaBreakdownItem,
    aggregate_pages,
    normalize_mf,
    parse_invoice_month,
)

__all__ = [
    "ArithmeticCheckResult",
    "ComputedTotals",
    "DocumentClass",
    "InvoiceLine",
    "InvoiceTN",
    "InvoiceTotals",
    "OutOfScopeReason",
    "PartyInfo",
    "TvaBreakdownItem",
    "aggregate_pages",
    "check_arithmetic_consistency",
    "compute_invoice_totals",
    "compute_line_ht",
    "format_millimes",
    "millimes_to_decimal",
    "normalize_mf",
    "parse_invoice_month",
    "parse_millimes",
]
