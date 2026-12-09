"""Unit tests for exact Tunisian millimes arithmetic and FODEC -> TVA cascade."""

from decimal import Decimal

import pytest

from invoice_tn.money import (
    LineCalculationInput,
    check_arithmetic_consistency,
    compute_invoice_totals,
    compute_line_ht,
    format_millimes,
    millimes_to_decimal,
    parse_millimes,
)
from invoice_tn.schema import InvoiceLine, InvoiceTN, InvoiceTotals, TvaBreakdownItem


def test_parse_millimes_formats_and_rejects_float() -> None:
    assert parse_millimes("1191.000") == 1_191_000
    assert parse_millimes("1 191,000 DT") == 1_191_000
    assert parse_millimes("1.191,250 TND") == 1_191_250
    assert parse_millimes("1,191.5") == 1_191_500
    assert parse_millimes("120,0000") == 120_000
    assert parse_millimes("49,3000") == 49_300
    assert parse_millimes("0.600") == 600
    assert parse_millimes(Decimal("12.345")) == 12_345
    assert parse_millimes(1000) == 1000
    assert parse_millimes("١١٩١٫٠٠٠ د.ت") == 1_191_000
    assert parse_millimes(None) is None

    with pytest.raises(TypeError):
        parse_millimes(1191.0)  # type: ignore[arg-type]


def test_format_and_decimal_conversion() -> None:
    assert format_millimes(1_191_000) == "1191.000"
    assert format_millimes(600) == "0.600"
    assert format_millimes(-500) == "-0.500"
    assert millimes_to_decimal(1_191_250) == Decimal("1191.250")


def test_fodec_cascades_into_tva_base() -> None:
    # 1000.000 DT HT + 1% FODEC (10.000 DT) = 1010.000 DT TVA base
    # 19% TVA on 1010.000 DT = 191.900 DT (NOT 190.000 DT!)
    # + 1.000 DT timbre = 1202.900 DT TTC
    lines = [
        LineCalculationInput(
            quantity=Decimal("2"),
            unit_price_millimes=500_000,
            discount_millimes=0,
            fodec_applicable=True,
            tva_rate_pct=Decimal("19"),
        )
    ]
    totals = compute_invoice_totals(lines, remise_globale_millimes=0, timbre_millimes=1000)
    assert totals.total_ht_brut == 1_000_000
    assert totals.total_ht_net == 1_000_000
    assert totals.total_fodec == 10_000
    assert totals.total_tva == 191_900
    assert totals.timbre_fiscal == 1_000
    assert totals.total_ttc == 1_202_900


def test_multi_tva_discounts_and_timbre_variations() -> None:
    lines = [
        LineCalculationInput(
            quantity=Decimal("2"),
            unit_price_millimes=250_000,
            discount_millimes=50_000,  # 450.000 DT at 19% + FODEC
            fodec_applicable=True,
            tva_rate_pct=Decimal("19"),
        ),
        LineCalculationInput(
            quantity=Decimal("1"),
            unit_price_millimes=200_000,  # 200.000 DT at 7% no FODEC
            discount_millimes=0,
            fodec_applicable=False,
            tva_rate_pct=Decimal("7"),
        ),
        LineCalculationInput(
            quantity=Decimal("1"),
            unit_price_millimes=100_000,  # 100.000 DT at 0%
            discount_millimes=0,
            fodec_applicable=False,
            tva_rate_pct=Decimal("0"),
        ),
    ]
    assert compute_line_ht(Decimal("2"), 250_000, 50_000) == 450_000
    totals = compute_invoice_totals(lines, remise_globale_millimes=75_000, timbre_millimes=600)
    assert totals.total_ht_brut == 750_000
    assert totals.total_ht_net == 675_000
    assert totals.timbre_fiscal == 600
    assert totals.total_ttc == totals.total_ht_net + totals.total_fodec + totals.total_tva + 600
    assert len(totals.tva_breakdown) == 3


def test_arithmetic_consistency_tolerance_boundary() -> None:
    base_kwargs = dict(
        lines=[
            InvoiceLine(
                description="Article",
                quantity="1",
                unit_price_ht="1000.000",
                discount="0.000",
                fodec_applicable=True,
                tva_rate="19",
                line_total_ht="1000.000",
            )
        ],
        tva_breakdown=[TvaBreakdownItem(tva_rate="19", base_ht="1000.000", tva_amount="191.900")],
    )

    # Exact match -> OK
    inv_exact = InvoiceTN(
        **base_kwargs,
        totals=InvoiceTotals(
            total_ht_brut="1000.000",
            remise_globale="0.000",
            total_ht_net="1000.000",
            total_fodec="10.000",
            total_tva="191.900",
            timbre_fiscal="1.000",
            total_ttc="1202.900",
        ),
    )
    res_exact = check_arithmetic_consistency(inv_exact)
    assert res_exact.ok is True
    assert res_exact.delta_millimes == 0

    # +5 millimes difference -> still OK (tolerance ±5)
    inv_5m = inv_exact.model_copy(
        update={"totals": inv_exact.totals.model_copy(update={"total_ttc": "1202.905"})}
    )
    res_5m = check_arithmetic_consistency(inv_5m)
    assert res_5m.ok is True
    assert res_5m.delta_millimes == -5

    # +6 millimes difference -> FAIL
    inv_6m = inv_exact.model_copy(
        update={"totals": inv_exact.totals.model_copy(update={"total_ttc": "1202.906"})}
    )
    res_6m = check_arithmetic_consistency(inv_6m)
    assert res_6m.ok is False
    assert res_6m.delta_millimes == -6


def test_ttc_only_handwritten_facturette() -> None:
    inv = InvoiceTN(
        is_handwritten=True,
        lines=[InvoiceLine(description="SSP", line_total_ht="60,000")],
        totals=InvoiceTotals(total_ttc="60,000"),
    )
    res = check_arithmetic_consistency(inv)
    assert res.ok is True
    assert res.delta_millimes == 0

    # Zero or negative TTC on an in-scope invoice must fail arithmetic check
    inv_zero = InvoiceTN(
        is_handwritten=True,
        lines=[InvoiceLine(description="SSP", line_total_ht="0.000")],
        totals=InvoiceTotals(total_ttc="0.000"),
    )
    res_zero = check_arithmetic_consistency(inv_zero)
    assert res_zero.ok is False
    assert any("Non-positive" in issue for issue in res_zero.issues)


def test_v0_2_sector_taxes_and_previous_balance_arithmetic() -> None:
    # Tunisie Telecom style: HT + TVA + telecom stamp (other_taxes) + invoice timbre == TTC
    lines_tt = [
        LineCalculationInput(Decimal("1"), 100_000, 0, False, Decimal("19")),
        LineCalculationInput(Decimal("1"), 50_000, 0, False, Decimal("7")),
    ]
    comp_tt = compute_invoice_totals(
        lines_tt,
        timbre_millimes=1000,
        other_taxes_millimes=2539,
    )
    assert comp_tt.other_taxes == 2539
    assert comp_tt.total_ttc == 150_000 + 19_000 + 3_500 + 1_000 + 2_539

    # Orange / STEG / SONEDE style with negative advance/carry-over + sector taxes
    inv_util = InvoiceTN(
        tva_breakdown=[TvaBreakdownItem(tva_rate="7", base_ht="100.000", tva_amount="7.000")],
        totals=InvoiceTotals(
            total_ht_net="100.000",
            total_fodec="0.000",
            total_tva="7.000",
            timbre_fiscal="1.000",
            other_taxes="2.539",
            previous_balance="-0.065",
            total_ttc="110.474",
        ),
    )
    res = check_arithmetic_consistency(inv_util, tolerance_millimes=0)
    assert res.ok is True
    assert res.delta_millimes == 0

    with pytest.raises(TypeError):
        compute_invoice_totals(lines_tt, other_taxes_millimes=2.539)  # type: ignore[arg-type]
