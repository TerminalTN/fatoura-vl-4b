"""Local DuckDB analytical storage for extracted Tunisian invoices.

Invariants (from AGENTS.md):
- Single local file `data/invoices.duckdb` (zero external server, hors-Git).
- Every monetary amount uses exact `DECIMAL(12,3)` (never FLOAT/DOUBLE).
- Composite primary key `(file_hash, model_version)` guarantees idempotent upserts
  and enables direct SQL comparisons across model versions.
- Raw VLM JSON output is archived verbatim in `raw_json JSON`.
- `invoice_lines` is replaced atomically per `(file_hash, model_version)`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import duckdb

from invoice_tn.money import (
    ArithmeticCheckResult,
    DEFAULT_TOLERANCE_MILLIMES,
    check_arithmetic_consistency,
    millimes_to_decimal,
    parse_decimal_exact,
    parse_millimes,
)
from invoice_tn.schema import InvoiceTN, normalize_mf, parse_invoice_month

DEFAULT_DB_PATH = Path("data/invoices.duckdb")

_DDL_INVOICES = """
CREATE TABLE IF NOT EXISTS invoices (
    file_hash VARCHAR NOT NULL,
    model_version VARCHAR NOT NULL,
    source_path VARCHAR,
    extracted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    document_class VARCHAR,
    currency VARCHAR,
    is_handwritten BOOLEAN,
    is_out_of_scope BOOLEAN NOT NULL DEFAULT FALSE,
    out_of_scope_reason VARCHAR,
    supplier_name VARCHAR,
    supplier_mf VARCHAR,
    customer_name VARCHAR,
    customer_mf VARCHAR,
    invoice_number VARCHAR,
    invoice_date VARCHAR,
    invoice_month VARCHAR,
    total_ht_brut DECIMAL(12,3),
    remise_globale DECIMAL(12,3),
    total_ht_net DECIMAL(12,3),
    total_fodec DECIMAL(12,3),
    total_tva DECIMAL(12,3),
    timbre_fiscal DECIMAL(12,3),
    other_taxes DECIMAL(12,3),
    previous_balance DECIMAL(12,3),
    total_ttc DECIMAL(12,3),
    arithmetic_ok BOOLEAN,
    arithmetic_delta_millimes BIGINT,
    raw_json JSON NOT NULL,
    PRIMARY KEY (file_hash, model_version)
);
"""

_DDL_INVOICE_LINES = """
CREATE TABLE IF NOT EXISTS invoice_lines (
    file_hash VARCHAR NOT NULL,
    model_version VARCHAR NOT NULL,
    line_index INTEGER NOT NULL,
    description VARCHAR,
    quantity DECIMAL(12,3),
    unit_price_ht DECIMAL(12,3),
    discount DECIMAL(12,3),
    fodec_applicable BOOLEAN,
    tva_rate DECIMAL(5,2),
    line_total_ht DECIMAL(12,3),
    PRIMARY KEY (file_hash, model_version, line_index)
);
"""


def _str_money_to_decimal(val: str | None) -> Decimal | None:
    if val is None:
        return None
    return millimes_to_decimal(parse_millimes(val))


def _str_qty_to_decimal(val: str | None) -> Decimal | None:
    dec = parse_decimal_exact(val)
    if dec is None:
        return None
    return dec.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def _str_rate_to_decimal(val: str | None) -> Decimal | None:
    dec = parse_decimal_exact(val)
    if dec is None:
        return None
    return dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _rows_to_dicts(cursor: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


@dataclass(frozen=True)
class ModelComparisonResult:
    v1: str
    v2: str
    summary: dict[str, Any]
    divergences: list[dict[str, Any]]


class InvoiceDB:
    """Embedded DuckDB storage manager for Tunisian invoice extractions."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.execute(_DDL_INVOICES)
        self.conn.execute(_DDL_INVOICE_LINES)
        # Migrate legacy INT32 delta column on existing DuckDB files to INT64 (BIGINT)
        self.conn.execute("ALTER TABLE invoices ALTER COLUMN arithmetic_delta_millimes TYPE BIGINT")
        # Migrate v0.1 DuckDB files to include v0.2 sector taxes & carry-over columns (DECIMAL(12,3))
        self.conn.execute("ALTER TABLE invoices ADD COLUMN IF NOT EXISTS other_taxes DECIMAL(12,3)")
        self.conn.execute("ALTER TABLE invoices ADD COLUMN IF NOT EXISTS previous_balance DECIMAL(12,3)")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> InvoiceDB:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def upsert_invoice(
        self,
        *,
        file_hash: str,
        model_version: str,
        invoice: InvoiceTN,
        raw_json: str | dict[str, Any] | None = None,
        source_path: str | Path | None = None,
        arithmetic_check: ArithmeticCheckResult | None = None,
    ) -> ArithmeticCheckResult:
        """Idempotently upsert one extracted invoice and atomically replace its lines."""
        check = arithmetic_check or check_arithmetic_consistency(invoice)

        if raw_json is None:
            raw_json_str = invoice.model_dump_json()
        elif isinstance(raw_json, dict):
            raw_json_str = json.dumps(raw_json, ensure_ascii=False)
        else:
            # Ensure valid JSON string for DuckDB JSON column
            try:
                json.loads(raw_json)
                raw_json_str = raw_json
            except json.JSONDecodeError:
                raw_json_str = json.dumps({"raw_text": raw_json}, ensure_ascii=False)

        totals = invoice.totals
        supplier_mf_norm = normalize_mf(invoice.supplier.matricule_fiscal)
        customer_mf_norm = normalize_mf(invoice.customer.matricule_fiscal)
        invoice_month = parse_invoice_month(invoice.invoice_date)

        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO invoices (
                    file_hash,
                    model_version,
                    source_path,
                    document_class,
                    currency,
                    is_handwritten,
                    is_out_of_scope,
                    out_of_scope_reason,
                    supplier_name,
                    supplier_mf,
                    customer_name,
                    customer_mf,
                    invoice_number,
                    invoice_date,
                    invoice_month,
                    total_ht_brut,
                    remise_globale,
                    total_ht_net,
                    total_fodec,
                    total_tva,
                    timbre_fiscal,
                    other_taxes,
                    previous_balance,
                    total_ttc,
                    arithmetic_ok,
                    arithmetic_delta_millimes,
                    raw_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CAST(? AS JSON)
                )
                """,
                [
                    file_hash,
                    model_version,
                    str(source_path) if source_path is not None else None,
                    invoice.document_class.value,
                    invoice.currency,
                    invoice.is_handwritten,
                    invoice.is_out_of_scope,
                    invoice.out_of_scope_reason.value if invoice.out_of_scope_reason else None,
                    invoice.supplier.name,
                    supplier_mf_norm,
                    invoice.customer.name,
                    customer_mf_norm,
                    invoice.invoice_number,
                    invoice.invoice_date,
                    invoice_month,
                    _str_money_to_decimal(totals.total_ht_brut),
                    _str_money_to_decimal(totals.remise_globale),
                    _str_money_to_decimal(totals.total_ht_net),
                    _str_money_to_decimal(totals.total_fodec),
                    _str_money_to_decimal(totals.total_tva),
                    _str_money_to_decimal(totals.timbre_fiscal),
                    _str_money_to_decimal(totals.other_taxes),
                    _str_money_to_decimal(totals.previous_balance),
                    _str_money_to_decimal(totals.total_ttc),
                    check.ok,
                    check.delta_millimes,
                    raw_json_str,
                ],
            )

            self.conn.execute(
                "DELETE FROM invoice_lines WHERE file_hash = ? AND model_version = ?",
                [file_hash, model_version],
            )

            if invoice.lines:
                line_rows = [
                    [
                        file_hash,
                        model_version,
                        idx,
                        line.description,
                        _str_qty_to_decimal(line.quantity),
                        _str_money_to_decimal(line.unit_price_ht),
                        _str_money_to_decimal(line.discount),
                        line.fodec_applicable,
                        _str_rate_to_decimal(line.tva_rate),
                        _str_money_to_decimal(line.line_total_ht),
                    ]
                    for idx, line in enumerate(invoice.lines)
                ]
                self.conn.executemany(
                    """
                    INSERT INTO invoice_lines (
                        file_hash,
                        model_version,
                        line_index,
                        description,
                        quantity,
                        unit_price_ht,
                        discount,
                        fodec_applicable,
                        tva_rate,
                        line_total_ht
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    line_rows,
                )

            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

        return check

    def query_by_supplier_month(self, model_version: str) -> list[dict[str, Any]]:
        """Aggregate exact DECIMAL totals by supplier and month for one model version."""
        cur = self.conn.execute(
            """
            SELECT
                COALESCE(supplier_mf, 'UNKNOWN') AS supplier_mf,
                COALESCE(ANY_VALUE(supplier_name), 'UNKNOWN') AS supplier_name,
                COALESCE(invoice_month, 'UNKNOWN') AS invoice_month,
                COUNT(*) AS invoice_count,
                CAST(SUM(COALESCE(total_ht_net, 0)) AS DECIMAL(14,3)) AS sum_ht_net,
                CAST(SUM(COALESCE(total_fodec, 0)) AS DECIMAL(14,3)) AS sum_fodec,
                CAST(SUM(COALESCE(total_tva, 0)) AS DECIMAL(14,3)) AS sum_tva,
                CAST(SUM(COALESCE(timbre_fiscal, 0)) AS DECIMAL(14,3)) AS sum_timbre,
                CAST(SUM(COALESCE(other_taxes, 0)) AS DECIMAL(14,3)) AS sum_other_taxes,
                CAST(SUM(COALESCE(previous_balance, 0)) AS DECIMAL(14,3)) AS sum_previous_balance,
                CAST(SUM(COALESCE(total_ttc, 0)) AS DECIMAL(14,3)) AS sum_ttc
            FROM invoices
            WHERE model_version = ?
              AND is_out_of_scope = FALSE
            GROUP BY 1, 3
            ORDER BY
                CASE WHEN COALESCE(invoice_month, 'UNKNOWN') = 'UNKNOWN' THEN 1 ELSE 0 END ASC,
                invoice_month DESC,
                sum_ttc DESC
            """,
            [model_version],
        )
        return _rows_to_dicts(cur)

    def query_anomalies(
        self,
        model_version: str,
        tolerance_millimes: int = DEFAULT_TOLERANCE_MILLIMES,
    ) -> list[dict[str, Any]]:
        """Return in-scope invoices failing arithmetic consistency."""
        cur = self.conn.execute(
            """
            SELECT
                file_hash,
                source_path,
                supplier_mf,
                supplier_name,
                invoice_number,
                invoice_date,
                total_ht_net,
                total_fodec,
                total_tva,
                timbre_fiscal,
                other_taxes,
                previous_balance,
                total_ttc,
                arithmetic_ok,
                arithmetic_delta_millimes
            FROM invoices
            WHERE model_version = ?
              AND is_out_of_scope = FALSE
              AND (
                  arithmetic_ok IS FALSE
                  OR ABS(COALESCE(arithmetic_delta_millimes, 0)) > ?
              )
            ORDER BY ABS(COALESCE(arithmetic_delta_millimes, 999999999)) DESC, source_path
            """,
            [model_version, tolerance_millimes],
        )
        return _rows_to_dicts(cur)

    def query_compare_models(self, v1: str, v2: str) -> ModelComparisonResult:
        """Compare two model versions in SQL across their shared `file_hash` documents."""
        summary_cur = self.conn.execute(
            """
            WITH paired AS (
                SELECT
                    a.file_hash,
                    a.is_out_of_scope AS v1_oos,
                    b.is_out_of_scope AS v2_oos,
                    a.supplier_mf AS v1_mf,
                    b.supplier_mf AS v2_mf,
                    a.invoice_number AS v1_num,
                    b.invoice_number AS v2_num,
                    a.total_ttc AS v1_ttc,
                    b.total_ttc AS v2_ttc,
                    a.arithmetic_ok AS v1_arith_ok,
                    b.arithmetic_ok AS v2_arith_ok
                FROM invoices a
                INNER JOIN invoices b
                    ON a.file_hash = b.file_hash
                WHERE a.model_version = ?
                  AND b.model_version = ?
            )
            SELECT
                COUNT(*) AS shared_files,
                SUM(CASE WHEN v1_mf IS NOT DISTINCT FROM v2_mf THEN 1 ELSE 0 END) AS mf_matches,
                SUM(CASE WHEN v1_num IS NOT DISTINCT FROM v2_num THEN 1 ELSE 0 END) AS invoice_number_matches,
                SUM(CASE WHEN v1_ttc IS NOT DISTINCT FROM v2_ttc THEN 1 ELSE 0 END) AS ttc_matches,
                SUM(CASE WHEN v1_oos = FALSE AND v1_arith_ok IS FALSE THEN 1 ELSE 0 END) AS v1_anomalies,
                SUM(CASE WHEN v2_oos = FALSE AND v2_arith_ok IS FALSE THEN 1 ELSE 0 END) AS v2_anomalies,
                SUM(CASE WHEN v1_oos THEN 1 ELSE 0 END) AS v1_out_of_scope,
                SUM(CASE WHEN v2_oos THEN 1 ELSE 0 END) AS v2_out_of_scope
            FROM paired
            """,
            [v1, v2],
        )
        summary_rows = _rows_to_dicts(summary_cur)
        summary = summary_rows[0] if summary_rows else {"shared_files": 0}
        shared = summary.get("shared_files") or 0
        if shared > 0:
            summary["mf_agreement_pct"] = round(100.0 * summary["mf_matches"] / shared, 2)
            summary["invoice_number_agreement_pct"] = round(
                100.0 * summary["invoice_number_matches"] / shared, 2
            )
            summary["ttc_agreement_pct"] = round(100.0 * summary["ttc_matches"] / shared, 2)
        else:
            summary["mf_agreement_pct"] = 0.0
            summary["invoice_number_agreement_pct"] = 0.0
            summary["ttc_agreement_pct"] = 0.0

        div_cur = self.conn.execute(
            """
            SELECT
                a.file_hash,
                COALESCE(a.source_path, b.source_path) AS source_path,
                a.supplier_mf AS v1_mf,
                b.supplier_mf AS v2_mf,
                a.invoice_number AS v1_num,
                b.invoice_number AS v2_num,
                a.total_ttc AS v1_ttc,
                b.total_ttc AS v2_ttc,
                CAST(COALESCE(b.total_ttc, 0) - COALESCE(a.total_ttc, 0) AS DECIMAL(12,3)) AS ttc_diff,
                a.arithmetic_ok AS v1_arith_ok,
                b.arithmetic_ok AS v2_arith_ok
            FROM invoices a
            INNER JOIN invoices b
                ON a.file_hash = b.file_hash
            WHERE a.model_version = ?
              AND b.model_version = ?
              AND (
                  a.supplier_mf IS DISTINCT FROM b.supplier_mf
                  OR a.invoice_number IS DISTINCT FROM b.invoice_number
                  OR a.total_ttc IS DISTINCT FROM b.total_ttc
                  OR a.is_out_of_scope IS DISTINCT FROM b.is_out_of_scope
              )
            ORDER BY source_path, a.file_hash
            """,
            [v1, v2],
        )
        divergences = _rows_to_dicts(div_cur)
        return ModelComparisonResult(v1=v1, v2=v2, summary=summary, divergences=divergences)
