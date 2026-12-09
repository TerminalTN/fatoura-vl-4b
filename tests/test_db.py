"""Unit tests for DuckDB storage (DECIMAL(12,3), idempotent upsert, predefined queries)."""

import json
from decimal import Decimal
from pathlib import Path

from invoice_tn.db import InvoiceDB
from invoice_tn.schema import (
    DocumentClass,
    InvoiceLine,
    InvoiceTN,
    InvoiceTotals,
    PartyInfo,
    TvaBreakdownItem,
)


def _sample_invoice(*, inv_num: str, ttc: str, tva: str = "190.000", mf: str = "1234567/X/A/M/000") -> InvoiceTN:
    return InvoiceTN(
        supplier=PartyInfo(name="STE DELTA SARL", matricule_fiscal=mf),
        customer=PartyInfo(name="CLIENT BETA SA", matricule_fiscal="7654321/B/A/M/000"),
        invoice_number=inv_num,
        invoice_date="15/03/2026",
        lines=[
            InvoiceLine(
                description="Service A",
                quantity="2",
                unit_price_ht="500.000",
                discount="0.000",
                fodec_applicable=False,
                tva_rate="19",
                line_total_ht="1000.000",
            )
        ],
        tva_breakdown=[TvaBreakdownItem(tva_rate="19", base_ht="1000.000", tva_amount=tva)],
        totals=InvoiceTotals(
            total_ht_brut="1000.000",
            remise_globale="0.000",
            total_ht_net="1000.000",
            total_fodec="0.000",
            total_tva=tva,
            timbre_fiscal="1.000",
            total_ttc=ttc,
        ),
    )


def test_duckdb_uses_exact_decimal_12_3_and_json_column(tmp_path: Path) -> None:
    db_file = tmp_path / "invoices.duckdb"
    with InvoiceDB(db_file) as db:
        cols = db.conn.execute(
            """
            SELECT table_name, column_name, data_type, numeric_precision, numeric_scale
            FROM information_schema.columns
            WHERE table_name IN ('invoices', 'invoice_lines')
            """
        ).fetchall()
        col_map = {(t, c): (dt, p, s) for t, c, dt, p, s in cols}

        for money_col in [
            "total_ht_brut",
            "remise_globale",
            "total_ht_net",
            "total_fodec",
            "total_tva",
            "timbre_fiscal",
            "other_taxes",
            "previous_balance",
            "total_ttc",
        ]:
            dt, p, s = col_map[("invoices", money_col)]
            assert dt.startswith("DECIMAL"), f"{money_col} must be DECIMAL, got {dt}"
            assert (p, s) == (12, 3)

        for line_col in ["quantity", "unit_price_ht", "discount", "line_total_ht"]:
            dt, p, s = col_map[("invoice_lines", line_col)]
            assert dt.startswith("DECIMAL")
            assert (p, s) == (12, 3)

        assert col_map[("invoices", "raw_json")][0] == "JSON"


def test_idempotent_upsert_and_atomic_line_replacement(tmp_path: Path) -> None:
    db_file = tmp_path / "invoices.duckdb"
    inv1 = _sample_invoice(inv_num="FA-001", ttc="1191.000")
    inv1_updated = inv1.model_copy(
        update={
            "lines": [
                InvoiceLine(description="Updated L1", quantity="1", unit_price_ht="600.000", line_total_ht="600.000"),
                InvoiceLine(description="Updated L2", quantity="1", unit_price_ht="400.000", line_total_ht="400.000"),
            ]
        }
    )

    with InvoiceDB(db_file) as db:
        db.upsert_invoice(
            file_hash="hash_a",
            model_version="qwen3-vl-4b-q8_0",
            invoice=inv1,
            raw_json={"raw_marker": "first_pass"},
            source_path="a.png",
        )
        # Re-upsert same (file_hash, model_version) -> must remain 1 invoice row and replace lines atomically
        db.upsert_invoice(
            file_hash="hash_a",
            model_version="qwen3-vl-4b-q8_0",
            invoice=inv1_updated,
            raw_json={"raw_marker": "second_pass"},
            source_path="a.png",
        )

        inv_count = db.conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
        assert inv_count == 1

        line_descs = [
            r[0]
            for r in db.conn.execute(
                "SELECT description FROM invoice_lines ORDER BY line_index"
            ).fetchall()
        ]
        assert line_descs == ["Updated L1", "Updated L2"]

        raw_val = db.conn.execute("SELECT raw_json FROM invoices").fetchone()[0]
        assert json.loads(raw_val)["raw_marker"] == "second_pass"


def test_predefined_queries_supplier_anomalies_and_model_comparison(tmp_path: Path) -> None:
    db_file = tmp_path / "invoices.duckdb"
    valid_inv = _sample_invoice(inv_num="FA-001", ttc="1191.000")
    bad_inv = _sample_invoice(inv_num="FA-002", ttc="1250.000")  # 59.000 DT mismatch!
    fixed_inv = _sample_invoice(inv_num="FA-002", ttc="1191.000")
    oos_inv = InvoiceTN(document_class=DocumentClass.DEVIS)

    with InvoiceDB(db_file) as db:
        # Version 1 (base): 1 valid, 1 anomaly, 1 out-of-scope
        db.upsert_invoice(file_hash="h1", model_version="base", invoice=valid_inv, source_path="f1.png")
        db.upsert_invoice(file_hash="h2", model_version="base", invoice=bad_inv, source_path="f2.png")
        db.upsert_invoice(file_hash="h3", model_version="base", invoice=oos_inv, source_path="f3.png")

        # Version 2 (finetuned): fixes f2 anomaly
        db.upsert_invoice(file_hash="h1", model_version="qlora-q8", invoice=valid_inv, source_path="f1.png")
        db.upsert_invoice(file_hash="h2", model_version="qlora-q8", invoice=fixed_inv, source_path="f2.png")
        db.upsert_invoice(file_hash="h3", model_version="qlora-q8", invoice=oos_inv, source_path="f3.png")

        # 1) by-supplier-month (exact Decimal sums, excludes OUT_OF_SCOPE)
        by_sup = db.query_by_supplier_month("qlora-q8")
        assert len(by_sup) == 1
        assert by_sup[0]["invoice_count"] == 2
        assert by_sup[0]["sum_ttc"] == Decimal("2382.000")
        assert isinstance(by_sup[0]["sum_ttc"], Decimal)

        # 2) anomalies
        base_anom = db.query_anomalies("base")
        assert len(base_anom) == 1
        assert base_anom[0]["invoice_number"] == "FA-002"
        assert base_anom[0]["arithmetic_delta_millimes"] == -59_000
        assert db.query_anomalies("qlora-q8") == []

        # 3) compare-models
        cmp = db.query_compare_models("base", "qlora-q8")
        assert cmp.summary["shared_files"] == 3
        assert cmp.summary["v1_anomalies"] == 1
        assert cmp.summary["v2_anomalies"] == 0
        assert len(cmp.divergences) == 1
        assert cmp.divergences[0]["file_hash"] == "h2"
        assert cmp.divergences[0]["ttc_diff"] == Decimal("-59.000")


def test_large_int64_arithmetic_delta_does_not_overflow(tmp_path) -> None:
    """Ensure VLM magnitude hallucinations (>2^31 millimes delta) fit in BIGINT."""
    inv = _sample_invoice(inv_num="FA-BIG", ttc="3618719.000")
    with InvoiceDB(tmp_path / "big_delta.duckdb") as db:
        check = db.upsert_invoice(file_hash="hbig", model_version="v2", invoice=inv, source_path="big.jpg")
        assert check.ok is False
        assert abs(check.delta_millimes) > 2_147_483_647
        anoms = db.query_anomalies("v2")
        assert len(anoms) == 1
        assert anoms[0]["arithmetic_delta_millimes"] == check.delta_millimes


def test_by_supplier_month_sorts_unknown_last_and_cleans_invalid_mf(tmp_path: Path) -> None:
    """Dated months must sort descending before 'UNKNOWN', and non-MF text becomes UNKNOWN."""
    dated_jan = _sample_invoice(inv_num="FA-JAN", ttc="1191.000")
    dated_jan.invoice_date = "15/01/2025"
    dated_mar = _sample_invoice(inv_num="FA-MAR", ttc="1191.000")
    dated_mar.invoice_date = "20/03/2026"
    undated_bad_mf = _sample_invoice(
        inv_num="FA-UNK",
        ttc="1191.000",
        mf="SS OLA ENERGY EL MOROUJ STD OGHRI AL BARAKA",
    )
    undated_bad_mf.invoice_date = None

    with InvoiceDB(tmp_path / "sort_order.duckdb") as db:
        db.upsert_invoice(file_hash="h_unk", model_version="q8", invoice=undated_bad_mf, source_path="u.png")
        db.upsert_invoice(file_hash="h_jan", model_version="q8", invoice=dated_jan, source_path="j.png")
        db.upsert_invoice(file_hash="h_mar", model_version="q8", invoice=dated_mar, source_path="m.png")

        rows = db.query_by_supplier_month("q8")
        assert [r["invoice_month"] for r in rows] == ["2026-03", "2025-01", "UNKNOWN"]
        assert rows[-1]["supplier_mf"] == "UNKNOWN"


def test_v0_2_other_taxes_and_previous_balance_storage_and_migration(tmp_path: Path) -> None:
    inv_util = InvoiceTN(
        supplier=PartyInfo(name="TELECOM TN", matricule_fiscal="1455J/A/M/000"),
        invoice_number="UT-2026-10",
        invoice_date="10/04/2026",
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
    db_path = tmp_path / "v02.duckdb"
    with InvoiceDB(db_path) as db:
        chk = db.upsert_invoice(file_hash="hu1", model_version="v0.2", invoice=inv_util, source_path="u.pdf")
        assert chk.ok is True
        assert chk.delta_millimes == 0
        rows = db.query_by_supplier_month("v0.2")
        assert len(rows) == 1
        assert rows[0]["supplier_mf"] == "0001455/J/A/M/000"
        assert rows[0]["sum_other_taxes"] == Decimal("2.539")
        assert rows[0]["sum_previous_balance"] == Decimal("-0.065")
        assert rows[0]["sum_ttc"] == Decimal("110.474")
        assert db.query_anomalies("v0.2") == []
