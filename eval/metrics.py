"""Exact-match, arithmetic consistency, and silent-error metrics by stratum.

Invariants (from AGENTS.md):
- Zero floats for monetary comparison (exact integer millimes equality).
- Always stratify metrics across the 5 strata: fr_clean, fr_ar, degraded_photo,
  multipage, handwritten.
- Always track silent error rate (wrong extracted amount vs ground truth that still
  passes the ±5 millimes arithmetic consistency checks).
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Sequence

from invoice_tn.money import (
    DEFAULT_TOLERANCE_MILLIMES,
    check_arithmetic_consistency,
    parse_decimal_exact,
    parse_millimes,
)
from invoice_tn.schema import InvoiceTN, _FR_MONTHS, _NULL_STRINGS, normalize_mf

ALL_STRATA: tuple[str, ...] = (
    "fr_clean",
    "fr_ar",
    "degraded_photo",
    "multipage",
    "handwritten",
)

MONETARY_CRITICAL_FIELDS: tuple[str, ...] = (
    "total_ht_net",
    "total_fodec",
    "total_tva",
    "timbre_fiscal",
    "total_ttc",
    "tva_breakdown",
)

CRITICAL_FIELDS: tuple[str, ...] = (
    "supplier_mf",
    "invoice_number",
    "invoice_date",
    *MONETARY_CRITICAL_FIELDS,
)


@dataclass(frozen=True)
class EvalRecord:
    sample_id: str
    stratum: str
    ground_truth: InvoiceTN
    prediction: InvoiceTN | None
    json_valid: bool


def _norm_text(val: str | None) -> str | None:
    if val is None:
        return None
    cleaned = re.sub(r"\s+", " ", val.strip()).upper()
    return cleaned or None


def _norm_invoice_number(val: str | None) -> str | None:
    cleaned = _norm_text(val)
    if cleaned is None:
        return None
    # Collapse spaces around common Tunisian invoice number separators ("2025 / 0042" == "2025/0042")
    return re.sub(r"\s*([/\-])\s*", r"\1", cleaned)


_DATE_CITY_PREFIX_RE = re.compile(
    r"^(?:[A-ZÀ-Ÿ][A-ZÀ-Ÿ\s\-']{1,30},?\s+)?LE\s+",
    flags=re.IGNORECASE,
)


def _norm_date(val: str | None) -> str | None:
    if not val or not val.strip():
        return None
    text = _DATE_CITY_PREFIX_RE.sub("", val.strip()).strip()
    m_iso = re.search(r"\b(20\d{2}|19\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", text)
    if m_iso:
        return f"{int(m_iso.group(1)):04d}-{int(m_iso.group(2)):02d}-{int(m_iso.group(3)):02d}"
    m_dmy = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](20\d{2}|19\d{2})\b", text)
    if m_dmy:
        return f"{int(m_dmy.group(3)):04d}-{int(m_dmy.group(2)):02d}-{int(m_dmy.group(1)):02d}"
    m_dmy_short = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2})\b", text)
    if m_dmy_short:
        yy = int(m_dmy_short.group(3))
        year = 2000 + yy if yy <= 69 else 1900 + yy
        return f"{year:04d}-{int(m_dmy_short.group(2)):02d}-{int(m_dmy_short.group(1)):02d}"
    m_fr = re.search(r"\b(\d{1,2})\.?\s+([a-zàâéèêîôûç\.]+)\s+(20\d{2}|19\d{2})\b", text.lower())
    if m_fr:
        month_key = m_fr.group(2).rstrip(".")
        if month_key in _FR_MONTHS:
            return f"{int(m_fr.group(3)):04d}-{_FR_MONTHS[month_key]}-{int(m_fr.group(1)):02d}"
    return _norm_text(text)


def _safe_millimes(val: str | None) -> int | None:
    if val is None:
        return None
    try:
        return parse_millimes(val)
    except (ValueError, TypeError):
        return None


def _norm_tva_breakdown(inv: InvoiceTN) -> tuple[tuple[Decimal, int, int], ...]:
    rows: list[tuple[Decimal, int, int]] = []
    for row in inv.tva_breakdown:
        try:
            rate = parse_decimal_exact(row.tva_rate)
            base = parse_millimes(row.base_ht)
            tva = parse_millimes(row.tva_amount)
        except (ValueError, TypeError):
            return ()
        if rate is None or base is None or tva is None:
            return ()
        rows.append((rate.normalize(), base, tva))
    return tuple(sorted(rows))


def _tva_breakdown_match(gt: InvoiceTN, pred: InvoiceTN) -> bool:
    gt_norm = _norm_tva_breakdown(gt)
    pred_norm = _norm_tva_breakdown(pred)
    if gt_norm == pred_norm:
        return True
    # For 0%-VAT invoices (e.g. VAT suspension), an explicit 0% row with 0.000 VAT
    # is fiscally equivalent to an empty breakdown [] when total_tva == 0.
    gt_tva = _safe_millimes(gt.totals.total_tva) or 0
    pred_tva = _safe_millimes(pred.totals.total_tva) or 0
    if gt_tva == 0 and pred_tva == 0:
        gt_nonzero = tuple(r for r in gt_norm if not (r[0] == Decimal("0") and r[2] == 0))
        pred_nonzero = tuple(r for r in pred_norm if not (r[0] == Decimal("0") and r[2] == 0))
        if gt_nonzero == () and pred_nonzero == ():
            return True
    return False


def _is_missing_raw(val: str | None) -> bool:
    if val is None:
        return True
    stripped = val.strip()
    return not stripped or stripped.lower() in _NULL_STRINGS


def _supplier_mf_match(gt_raw: str | None, pred_raw: str | None) -> bool:
    """Compare supplier MF without rewarding non-MF hallucinations cleaned to None."""
    if _is_missing_raw(gt_raw):
        return _is_missing_raw(pred_raw)
    if _is_missing_raw(pred_raw):
        return False
    gt_norm = normalize_mf(gt_raw)
    pred_norm = normalize_mf(pred_raw)
    return gt_norm is not None and gt_norm == pred_norm


def compare_fields(gt: InvoiceTN, pred: InvoiceTN | None) -> dict[str, bool]:
    """Compare critical fields between ground truth and prediction in exact millimes."""
    if pred is None:
        return {f: False for f in CRITICAL_FIELDS}

    return {
        "supplier_mf": _supplier_mf_match(
            gt.supplier.matricule_fiscal,
            pred.supplier.matricule_fiscal,
        ),
        "invoice_number": _norm_invoice_number(gt.invoice_number)
        == _norm_invoice_number(pred.invoice_number),
        "invoice_date": _norm_date(gt.invoice_date) == _norm_date(pred.invoice_date),
        "total_ht_net": _safe_millimes(gt.totals.total_ht_net)
        == _safe_millimes(pred.totals.total_ht_net),
        "total_fodec": (_safe_millimes(gt.totals.total_fodec) or 0)
        == (_safe_millimes(pred.totals.total_fodec) or 0),
        "total_tva": (_safe_millimes(gt.totals.total_tva) or 0)
        == (_safe_millimes(pred.totals.total_tva) or 0),
        "timbre_fiscal": (_safe_millimes(gt.totals.timbre_fiscal) or 0)
        == (_safe_millimes(pred.totals.timbre_fiscal) or 0),
        "total_ttc": _safe_millimes(gt.totals.total_ttc)
        == _safe_millimes(pred.totals.total_ttc),
        "tva_breakdown": _tva_breakdown_match(gt, pred),
    }


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _compute_subset_metrics(
    records: Sequence[EvalRecord],
    *,
    tolerance_millimes: int = DEFAULT_TOLERANCE_MILLIMES,
) -> dict[str, Any]:
    n_total = len(records)
    if n_total == 0:
        return {
            "count": 0,
            "in_scope_count": 0,
            "json_valid_rate": 0.0,
            "out_of_scope": {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
            "field_exact_match": {f: 0.0 for f in CRITICAL_FIELDS},
            "document_exact_match": 0.0,
            "arithmetic_consistency_rate": 0.0,
            "silent_error_rate": 0.0,
            "critical_silent_error_rate": 0.0,
            "detail_silent_error_rate": 0.0,
        }

    json_valid_count = sum(1 for r in records if r.json_valid)

    # OUT_OF_SCOPE binary classification metrics
    tp = fp = fn = tn = 0
    for r in records:
        gt_oos = r.ground_truth.is_out_of_scope
        pred_oos = r.prediction.is_out_of_scope if r.prediction is not None else False
        if gt_oos and pred_oos:
            tp += 1
        elif (not gt_oos) and pred_oos:
            fp += 1
        elif gt_oos and (not pred_oos):
            fn += 1
        else:
            tn += 1

    oos_acc = _rate(tp + tn, n_total)
    oos_prec = _rate(tp, tp + fp)
    oos_rec = _rate(tp, tp + fn)
    oos_f1 = (
        round(2 * oos_prec * oos_rec / (oos_prec + oos_rec), 4)
        if (oos_prec + oos_rec) > 0
        else 0.0
    )

    in_scope = [r for r in records if not r.ground_truth.is_out_of_scope]
    n_in = len(in_scope)
    field_hits = {f: 0 for f in CRITICAL_FIELDS}
    doc_exact_hits = 0
    arith_ok_hits = 0
    silent_error_hits = 0
    critical_silent_error_hits = 0
    detail_silent_error_hits = 0

    for r in in_scope:
        pred = r.prediction if (r.prediction is not None and not r.prediction.is_out_of_scope) else None
        matches = compare_fields(r.ground_truth, pred)
        for f, hit in matches.items():
            if hit:
                field_hits[f] += 1
        if all(matches.values()):
            doc_exact_hits += 1

        if pred is not None:
            arith = check_arithmetic_consistency(pred, tolerance_millimes=tolerance_millimes)
            if arith.ok is True:
                arith_ok_hits += 1
                has_monetary_error = any(not matches[mf] for mf in MONETARY_CRITICAL_FIELDS)
                if has_monetary_error:
                    silent_error_hits += 1
                    if not matches["total_ttc"]:
                        critical_silent_error_hits += 1
                    else:
                        detail_silent_error_hits += 1

    return {
        "count": n_total,
        "in_scope_count": n_in,
        "json_valid_rate": _rate(json_valid_count, n_total),
        "out_of_scope": {
            "accuracy": oos_acc,
            "precision": oos_prec,
            "recall": oos_rec,
            "f1": oos_f1,
        },
        "field_exact_match": {f: _rate(field_hits[f], n_in) for f in CRITICAL_FIELDS},
        "document_exact_match": _rate(doc_exact_hits, n_in),
        "arithmetic_consistency_rate": _rate(arith_ok_hits, n_in),
        "silent_error_rate": _rate(silent_error_hits, n_in),
        "critical_silent_error_rate": _rate(critical_silent_error_hits, n_in),
        "detail_silent_error_rate": _rate(detail_silent_error_hits, n_in),
    }


def compute_evaluation_report(
    records: Sequence[EvalRecord],
    *,
    model_version: str,
    tolerance_millimes: int = DEFAULT_TOLERANCE_MILLIMES,
) -> dict[str, Any]:
    """Compute full overall + 5-stratum evaluation report for one model checkpoint."""
    overall = _compute_subset_metrics(records, tolerance_millimes=tolerance_millimes)
    by_stratum: dict[str, Any] = {}
    for stratum in ALL_STRATA:
        subset = [r for r in records if r.stratum == stratum]
        by_stratum[stratum] = _compute_subset_metrics(subset, tolerance_millimes=tolerance_millimes)

    # Also capture any custom stratum name not in ALL_STRATA
    for stratum in sorted({r.stratum for r in records} - set(ALL_STRATA)):
        subset = [r for r in records if r.stratum == stratum]
        by_stratum[stratum] = _compute_subset_metrics(subset, tolerance_millimes=tolerance_millimes)

    return {
        "model_version": model_version,
        "tolerance_millimes": tolerance_millimes,
        "overall": overall,
        "by_stratum": by_stratum,
    }


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _delta_pct(val: float, base: float) -> str:
    diff = (val - base) * 100
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f}pp"


def format_comparison_markdown(reports: Sequence[dict[str, Any]]) -> str:
    """Format a Markdown comparison table across Base, Fine-tuned BF16, and GGUF reports."""
    if not reports:
        return "No reports to compare."

    base = reports[0]
    lines: list[str] = [
        "# Rapport comparatif d'évaluation (`InvoiceTN`)",
        "",
        "## 1. Métriques globales",
        "",
        "| Modèle | N | JSON Valid | Doc Exact Match | Δ vs Base | Arith. OK (±5m) | Sil. Crit. (TTC) | Sil. Détail | OOS F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    base_doc = base["overall"]["document_exact_match"]
    for rep in reports:
        ov = rep["overall"]
        delta = "—" if rep is base else _delta_pct(ov["document_exact_match"], base_doc)
        crit_sil = ov.get("critical_silent_error_rate", ov["silent_error_rate"])
        det_sil = ov.get("detail_silent_error_rate", 0.0)
        lines.append(
            f"| `{rep['model_version']}` | {ov['count']} | {_pct(ov['json_valid_rate'])} "
            f"| {_pct(ov['document_exact_match'])} | {delta} "
            f"| {_pct(ov['arithmetic_consistency_rate'])} | {_pct(crit_sil)} | {_pct(det_sil)} "
            f"| {_pct(ov['out_of_scope']['f1'])} |"
        )

    lines.extend(["", "## 2. Exact Match par champ critique", ""])
    header = "| Champ | " + " | ".join(f"`{r['model_version']}`" for r in reports) + " |"
    sep = "|---|" + "|".join("---:" for _ in reports) + "|"
    lines.extend([header, sep])
    for field in CRITICAL_FIELDS:
        vals = " | ".join(_pct(r["overall"]["field_exact_match"][field]) for r in reports)
        lines.append(f"| `{field}` | {vals} |")

    lines.extend(["", "## 3. Document Exact Match & Erreurs silencieuses par strate", ""])
    s_header = (
        "| Strate | "
        + " | ".join(f"`{r['model_version']}` (Doc / Sil.)" for r in reports)
        + " |"
    )
    s_sep = "|---|" + "|".join("---:" for _ in reports) + "|"
    lines.extend([s_header, s_sep])
    for stratum in ALL_STRATA:
        cells = []
        for r in reports:
            st = r["by_stratum"].get(stratum)
            if not st or st["count"] == 0:
                cells.append("n/a")
            else:
                cells.append(f"{_pct(st['document_exact_match'])} / {_pct(st['silent_error_rate'])}")
        lines.append(f"| `{stratum}` | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def format_comparison_csv(reports: Sequence[dict[str, Any]]) -> str:
    """Format flat CSV comparison table across model versions and strata."""
    buf = io.StringIO()
    fieldnames = [
        "model_version",
        "scope",
        "count",
        "in_scope_count",
        "json_valid_rate",
        "document_exact_match",
        "arithmetic_consistency_rate",
        "silent_error_rate",
        "critical_silent_error_rate",
        "detail_silent_error_rate",
        "oos_f1",
        *[f"em_{f}" for f in CRITICAL_FIELDS],
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for rep in reports:
        scopes = [("overall", rep["overall"]), *rep["by_stratum"].items()]
        for scope_name, metrics in scopes:
            row = {
                "model_version": rep["model_version"],
                "scope": scope_name,
                "count": metrics["count"],
                "in_scope_count": metrics["in_scope_count"],
                "json_valid_rate": metrics["json_valid_rate"],
                "document_exact_match": metrics["document_exact_match"],
                "arithmetic_consistency_rate": metrics["arithmetic_consistency_rate"],
                "silent_error_rate": metrics["silent_error_rate"],
                "critical_silent_error_rate": metrics.get("critical_silent_error_rate", 0.0),
                "detail_silent_error_rate": metrics.get("detail_silent_error_rate", 0.0),
                "oos_f1": metrics["out_of_scope"]["f1"],
            }
            for f in CRITICAL_FIELDS:
                row[f"em_{f}"] = metrics["field_exact_match"][f]
            writer.writerow(row)
    return buf.getvalue()
