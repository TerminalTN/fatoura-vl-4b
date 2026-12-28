"""Unit tests for InvoiceTN Pydantic v2 schema, MF normalization, and page aggregation."""

import pytest
from pydantic import ValidationError

from invoice_tn.schema import (
    DocumentClass,
    InvoiceLine,
    InvoiceTN,
    InvoiceTotals,
    OutOfScopeReason,
    PartyInfo,
    TvaBreakdownItem,
    aggregate_pages,
    check_mf_mod23,
    compute_mf_mod23_key,
    normalize_mf,
    parse_invoice_month,
)


def test_schema_rejects_float_amounts() -> None:
    with pytest.raises(ValidationError):
        InvoiceTotals(total_ttc=1191.0)  # type: ignore[arg-type]


def test_out_of_scope_auto_enforcement() -> None:
    avoir = InvoiceTN(document_class=DocumentClass.AVOIR)
    assert avoir.is_out_of_scope is True
    assert avoir.out_of_scope_reason == OutOfScopeReason.NON_INVOICE_DOCUMENT

    devis = InvoiceTN(document_class=DocumentClass.DEVIS)
    assert devis.is_out_of_scope is True
    assert devis.out_of_scope_reason == OutOfScopeReason.NON_INVOICE_DOCUMENT

    eur = InvoiceTN(document_class=DocumentClass.FACTURE, currency="EUR")
    assert eur.is_out_of_scope is True
    assert eur.out_of_scope_reason == OutOfScopeReason.NON_TND_CURRENCY

    long_doc = InvoiceTN(total_pages=4)
    assert long_doc.is_out_of_scope is True
    assert long_doc.out_of_scope_reason == OutOfScopeReason.PAGE_LIMIT_EXCEEDED

    # DT / Dinar aliases normalize cleanly to TND
    dt_inv = InvoiceTN(currency="DT")
    assert dt_inv.currency == "TND"
    assert dt_inv.is_out_of_scope is False


def test_normalize_mf_variants() -> None:
    assert normalize_mf("1234567/X/A/M/000") == "1234567/X/A/M/000"
    assert normalize_mf("MF: 1234567X/A/M/000") == "1234567/X/A/M/000"
    assert normalize_mf("Matricule Fiscal : 1234567 - X - A - M - 000") == "1234567/X/A/M/000"
    assert normalize_mf("1234567/X/A/M") == "1234567/X/A/M/000"
    assert normalize_mf("1234567/A/M/000") == "1234567/A/M/000"
    assert normalize_mf("IF : N° 341616 Z/A/M/000") == "0341616/Z/A/M/000"
    assert normalize_mf("MF1596486CAM000") == "1596486/C/A/M/000"
    assert normalize_mf("Code TVA 736202XAM000") == "0736202/X/A/M/000"
    assert normalize_mf("TVA: 1085195/B/B/M/000") == "1085195/B/B/M/000"
    assert normalize_mf("Code TVA : 1391338F/A/C000") == "1391338/F/A/C/000"
    assert normalize_mf("MF : 000MA1360534M /CD : 1360534M") == "1360534/M/A/M/000"
    assert normalize_mf("000/C/P/1606341/S") == "1606341/S/P/C/000"
    assert normalize_mf("MF :1188488GAM") == "1188488/G/A/M/000"
    assert normalize_mf("M.F : 1661483 SPM 0000") == "1661483/S/P/M/000"
    assert normalize_mf("TVA : 28 777 4E/A/M/000") == "0287774/E/A/M/000"
    assert normalize_mf("1428593/B/A/M/000 - R.C. : B0142852016") == "1428593/B/A/M/000"
    assert normalize_mf("1485962/A/M/000 - R.C.: B0112452021 - C.D.: 1485962A") == "1485962/A/M/000"
    assert normalize_mf("R.C. : B0112452012 / C.D. : 0741258/K/A/000") == "0741258KA000"
    assert normalize_mf("SIRET: 1493526/Y/B/M/0 R.C.S. : B0113352017") == "1493526YBM0"
    assert normalize_mf("Mat. Fiscal: 1604526/R/A/M/000") == "1604526/R/A/M/000"
    assert normalize_mf("1604526/R/A/M/000 Code en Douane") == "1604526/R/A/M/000"
    assert normalize_mf("TN 1421927Q/A/M/000") == "1421927/Q/A/M/000"
    assert normalize_mf("MF: 1700798E") == "1700798E"
    assert normalize_mf("MF 11111 AAM000") == "11111AAM000"
    # Non-MF text (company names, R.C. numbers, phone/RIB, null strings) must return None
    assert normalize_mf("SS OLA ENERGY EL MOROUJ STD OGHRI AL BARAKA") is None
    assert normalize_mf("B0123452018") is None
    assert normalize_mf("Tel 71 888 999") is None
    assert normalize_mf("08 003 0001234567890 22") is None
    assert normalize_mf("null") is None
    assert normalize_mf(None) is None


def test_schema_coerces_null_strings_exempt_tva_and_null_party() -> None:
    inv = InvoiceTN.model_validate(
        {
            "document_class": "FACTURE",
            "currency": "TND",
            "supplier": {"name": "KryptCom", "matricule_fiscal": "TN 1421927Q/A/M/000"},
            "customer": None,
            "lines": [
                {"description": "Fibre", "quantity": "10", "unit_price_ht": "4.000", "tva_rate": "null", "line_total_ht": "40.000"},
                {"description": "Pose", "quantity": "1", "unit_price_ht": "10.000", "tva_rate": "EXH", "line_total_ht": "10.000"},
            ],
            "totals": None,
        }
    )
    assert inv.customer.name is None
    assert inv.lines[0].tva_rate is None
    assert inv.lines[1].tva_rate == "0"
    assert inv.totals.total_ttc is None


def test_parse_invoice_month() -> None:
    assert parse_invoice_month("15/03/2026") == "2026-03"
    assert parse_invoice_month("2026-11-28") == "2026-11"
    assert parse_invoice_month("05.07.2025") == "2025-07"
    assert parse_invoice_month("06/11/17") == "2017-11"
    assert parse_invoice_month("12 mars 2026") == "2026-03"
    assert parse_invoice_month("6. janvier 2026") == "2026-01"
    assert parse_invoice_month(None) is None


def test_aggregate_multipage_invoice() -> None:
    p1 = InvoiceTN(
        page_number=1,
        total_pages=2,
        supplier=PartyInfo(name="STE ALPHA", matricule_fiscal="1234567/X/A/M/000"),
        invoice_number="FA-2026-01",
        invoice_date="15/03/2026",
        lines=[InvoiceLine(description="Ligne 1", quantity="1", unit_price_ht="100.000", line_total_ht="100.000")],
    )
    p2 = InvoiceTN(
        page_number=2,
        total_pages=2,
        is_handwritten=True,
        lines=[InvoiceLine(description="Ligne 2", quantity="2", unit_price_ht="50.000", line_total_ht="100.000")],
        tva_breakdown=[TvaBreakdownItem(tva_rate="19", base_ht="200.000", tva_amount="38.000")],
        totals=InvoiceTotals(
            total_ht_net="200.000",
            total_fodec="0.000",
            total_tva="38.000",
            timbre_fiscal="1.000",
            total_ttc="239.000",
        ),
    )
    agg = aggregate_pages([p2, p1])
    assert agg.total_pages == 2
    assert len(agg.lines) == 2
    assert agg.lines[0].description == "Ligne 1"
    assert agg.lines[1].description == "Ligne 2"
    assert agg.is_handwritten is True
    assert agg.totals.total_ttc == "239.000"
    assert agg.supplier.name == "STE ALPHA"

    # >3 pages rejected cleanly
    over = aggregate_pages([p1, p2, p1, p2])
    assert over.is_out_of_scope is True
    assert over.out_of_scope_reason == OutOfScopeReason.PAGE_LIMIT_EXCEEDED


def test_v0_2_json_key_order_totals_before_lines() -> None:
    inv = InvoiceTN(
        totals=InvoiceTotals(
            total_ht_net="100.000",
            total_tva="7.000",
            other_taxes="2.539",
            previous_balance="-0.065",
            timbre_fiscal="1.000",
            total_ttc="110.474",
        ),
        lines=[InvoiceLine(description="Forfait", line_total_ht="100.000")],
    )
    keys = list(inv.model_dump().keys())
    assert keys.index("totals") < keys.index("tva_breakdown") < keys.index("lines")
    raw_json = inv.model_dump_json()
    assert raw_json.index('"totals"') < raw_json.index('"tva_breakdown"') < raw_json.index('"lines"')


def test_v0_2_normalize_mf_ocr_noise_prefix_and_4digit_sonede() -> None:
    # Trailing OCR noise after separator (e.g. RC misread as BC)
    assert normalize_mf("789012/H/M/A/000-BC-B 117632002") == "0789012/H/M/A/000"
    assert normalize_mf("789012/H/M/A/000") == "0789012/H/M/A/000"
    assert normalize_mf("1234567/X/A/M/000 - NOISE 999") == "1234567/X/A/M/000"
    # 4-digit legacy SONEDE MF
    assert normalize_mf("1455J/A/M/000") == "0001455/J/A/M/000"
    assert normalize_mf("0001455/J/A/M/000") == "0001455/J/A/M/000"


def test_v0_2_tva_breakdown_drops_null_rate_and_aggregate_blocks_avoir_contamination() -> None:
    inv = InvoiceTN.model_validate(
        {
            "document_class": "FACTURE",
            "tva_breakdown": [
                {"tva_rate": "null", "base_ht": "0.000", "tva_amount": "0.000"},
                {"tva_rate": None, "base_ht": "10.000", "tva_amount": "0.000"},
                {"tva_rate": "7", "base_ht": "100.000", "tva_amount": "7.000"},
            ],
        }
    )
    assert len(inv.tva_breakdown) == 1
    assert inv.tva_breakdown[0].tva_rate == "7"

    # Page 1 FACTURE + Page 2 misclassified AVOIR (due to negative advance line) -> must stay FACTURE!
    p1 = InvoiceTN(
        page_number=1,
        total_pages=2,
        document_class=DocumentClass.FACTURE,
        totals=InvoiceTotals(
            total_ht_net="50.000",
            total_tva="3.500",
            timbre_fiscal="1.000",
            previous_balance="-0.065",
            total_ttc="54.435",
        ),
    )
    p2_bad_avoir = InvoiceTN(
        page_number=2,
        total_pages=2,
        document_class=DocumentClass.AVOIR,
        is_out_of_scope=True,
        out_of_scope_reason=OutOfScopeReason.NON_INVOICE_DOCUMENT,
    )
    agg = aggregate_pages([p1, p2_bad_avoir])
    assert agg.document_class == DocumentClass.FACTURE
    assert agg.is_out_of_scope is False
    assert agg.out_of_scope_reason is None
    assert agg.totals.previous_balance == "-0.065"
    assert agg.totals.total_ttc == "54.435"


def test_v0_3_mf_mod23_validation_and_rtl_o_normalization() -> None:
    key = compute_mf_mod23_key("1234567")
    res_ok = check_mf_mod23(f"1234567/{key}/A/M/000")
    assert res_ok.valid is True
    assert res_ok.expected_key == key

    wrong_key = "A" if key != "A" else "B"
    res_bad = check_mf_mod23(f"1234567/{wrong_key}/A/M/000")
    assert res_bad.valid is False
    assert res_bad.expected_key == key
    assert res_bad.actual_key == wrong_key

    # Short 7-digit+key and RTL OOO prefix tolerance
    short_key = compute_mf_mod23_key("1739051")
    assert normalize_mf(f"1739051{short_key}") == f"1739051{short_key}"
    assert check_mf_mod23(f"1739051{short_key}").valid is True
    assert normalize_mf("OOOMA1360534M") == "1360534/M/A/M/000"
    assert check_mf_mod23(None).valid is None
    assert check_mf_mod23("08 123 12345678901 22").valid is None
