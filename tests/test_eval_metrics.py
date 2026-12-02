"""Unit tests for evaluation metrics, 5-stratum breakdown, and silent error detection."""

from eval.metrics import (
    EvalRecord,
    compare_fields,
    compute_evaluation_report,
    format_comparison_csv,
    format_comparison_markdown,
)
from invoice_tn.schema import (
    DocumentClass,
    InvoiceTN,
    InvoiceTotals,
    PartyInfo,
    TvaBreakdownItem,
)


def _gt_invoice(inv_num: str = "FA-2026-100") -> InvoiceTN:
    return InvoiceTN(
        supplier=PartyInfo(name="STE BETA", matricule_fiscal="1234567/X/A/M/000"),
        invoice_number=inv_num,
        invoice_date="15/03/2026",
        tva_breakdown=[TvaBreakdownItem(tva_rate="19", base_ht="1000.000", tva_amount="190.000")],
        totals=InvoiceTotals(
            total_ht_brut="1000.000",
            remise_globale="0.000",
            total_ht_net="1000.000",
            total_fodec="0.000",
            total_tva="190.000",
            timbre_fiscal="1.000",
            total_ttc="1191.000",
        ),
    )


def test_silent_error_and_stratified_metrics() -> None:
    gt1 = _gt_invoice("FA-1")
    # Exact match (even with different MF spacing and date style)
    pred1 = gt1.model_copy(
        update={
            "supplier": PartyInfo(name="STE BETA", matricule_fiscal="MF: 1234567X/A/M/000"),
            "invoice_date": "2026-03-15",
        }
    )

    # Silent error: VLM hallucinated 2000.000 HT + 380.000 TVA + 1.000 timbre = 2381.000 TTC
    # Arithmetically consistent, yet WRONG vs ground truth!
    gt2 = _gt_invoice("FA-2")
    pred2_silent = InvoiceTN(
        supplier=gt2.supplier,
        invoice_number=gt2.invoice_number,
        invoice_date=gt2.invoice_date,
        tva_breakdown=[TvaBreakdownItem(tva_rate="19", base_ht="2000.000", tva_amount="380.000")],
        totals=InvoiceTotals(
            total_ht_brut="2000.000",
            remise_globale="0.000",
            total_ht_net="2000.000",
            total_fodec="0.000",
            total_tva="380.000",
            timbre_fiscal="1.000",
            total_ttc="2381.000",
        ),
    )

    # Out-of-scope document correctly flagged
    gt3_oos = InvoiceTN(document_class=DocumentClass.DEVIS)
    pred3_oos = InvoiceTN(document_class=DocumentClass.DEVIS)

    records = [
        EvalRecord("s1", "fr_clean", gt1, pred1, True),
        EvalRecord("s2", "handwritten", gt2, pred2_silent, True),
        EvalRecord("s3", "fr_ar", gt3_oos, pred3_oos, True),
    ]

    rep = compute_evaluation_report(records, model_version="base")
    ov = rep["overall"]
    assert ov["count"] == 3
    assert ov["in_scope_count"] == 2
    assert ov["json_valid_rate"] == 1.0
    assert ov["document_exact_match"] == 0.5
    assert ov["arithmetic_consistency_rate"] == 1.0
    assert ov["silent_error_rate"] == 0.5
    assert ov["critical_silent_error_rate"] == 0.5
    assert ov["detail_silent_error_rate"] == 0.0
    assert ov["out_of_scope"]["f1"] == 1.0

    assert rep["by_stratum"]["fr_clean"]["document_exact_match"] == 1.0
    assert rep["by_stratum"]["handwritten"]["silent_error_rate"] == 1.0

    # Comparison Markdown & CSV
    rep_ft = compute_evaluation_report(
        [
            EvalRecord("s1", "fr_clean", gt1, pred1, True),
            EvalRecord("s2", "handwritten", gt2, gt2, True),
            EvalRecord("s3", "fr_ar", gt3_oos, pred3_oos, True),
        ],
        model_version="qlora-q8_0",
    )
    md = format_comparison_markdown([rep, rep_ft])
    assert "`base`" in md
    assert "`qlora-q8_0`" in md
    assert "+50.0pp" in md

    csv_out = format_comparison_csv([rep, rep_ft])
    assert "silent_error_rate" in csv_out
    assert "qlora-q8_0,handwritten" in csv_out


def test_compare_fields_normalizations_for_rc_dates_spaces_and_zero_vat() -> None:
    gt = InvoiceTN(
        supplier=PartyInfo(name="STFE", matricule_fiscal="1458923/A/A/M/000"),
        invoice_number="2025 / 0042",
        invoice_date="09/08",
        tva_breakdown=[],
        totals=InvoiceTotals(
            total_ht_brut="7915.000",
            remise_globale="0.000",
            total_ht_net="7915.000",
            total_fodec="0.000",
            total_tva="0.000",
            timbre_fiscal="1.000",
            total_ttc="7916.000",
        ),
    )
    pred = InvoiceTN(
        supplier=PartyInfo(name="STFE", matricule_fiscal="1458923/A/A/M/000 - R.C.: B0112452021"),
        invoice_number="2025/0042",
        invoice_date="TUNIS, LE 09/08",
        tva_breakdown=[TvaBreakdownItem(tva_rate="0", base_ht="7915.000", tva_amount="0.000")],
        totals=InvoiceTotals(
            total_ht_brut="7915.000",
            remise_globale="0.000",
            total_ht_net="7915.000",
            total_fodec="0.000",
            total_tva="0.000",
            timbre_fiscal="1.000",
            total_ttc="7916.000",
        ),
    )
    fields = compare_fields(gt, pred)
    assert all(fields.values()), f"Expected all fields True, got {fields}"

    # French month date normalization ("6. janvier 2026" == "6 janvier 2026")
    gt_fr = gt.model_copy(update={"invoice_date": "6. janvier 2026"})
    pred_fr = pred.model_copy(update={"invoice_date": "6 janvier 2026"})
    assert compare_fields(gt_fr, pred_fr)["invoice_date"] is True

    # Non-MF hallucination (cleaned to None by normalize_mf) must NOT match missing GT MF
    gt_no_mf = gt.model_copy(update={"supplier": PartyInfo(name="OLA", matricule_fiscal=None)})
    pred_halluc_mf = pred.model_copy(
        update={"supplier": PartyInfo(name="OLA", matricule_fiscal="SS OLA ENERGY EL MOROUJ")}
    )
    assert compare_fields(gt_no_mf, pred_halluc_mf)["supplier_mf"] is False
    pred_clean_none = pred.model_copy(update={"supplier": PartyInfo(name="OLA", matricule_fiscal=None)})
    assert compare_fields(gt_no_mf, pred_clean_none)["supplier_mf"] is True


def test_silent_error_split_critical_vs_detail() -> None:
    gt = _gt_invoice("FA-SPLIT")
    # Detail-only silent error: TTC is exact (1191.000), arith OK, only tva_breakdown differs
    pred_detail = gt.model_copy(update={"tva_breakdown": []})
    rep = compute_evaluation_report(
        [EvalRecord("s_det", "fr_clean", gt, pred_detail, True)],
        model_version="q8",
    )
    ov = rep["overall"]
    assert ov["silent_error_rate"] == 1.0
    assert ov["critical_silent_error_rate"] == 0.0
    assert ov["detail_silent_error_rate"] == 1.0
