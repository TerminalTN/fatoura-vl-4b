"""Exact Tunisian Dinar (millimes) arithmetic without floating-point numbers.

Invariants (from AGENTS.md):
- Zero `float` for monetary amounts: only integer millimes (1 TND = 1000 millimes)
  or `Decimal` quantized to `Decimal("0.001")`.
- FODEC (1%) cascades into the TVA tax base: `TVA = (HT_net + FODEC) * tva_rate`.
- Default fiscal stamp (`timbre_fiscal`): 1000 millimes (`1.000 DT`).
- ERP arithmetic tolerance: ±5 millimes.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import TYPE_CHECKING, Iterable, Sequence

if TYPE_CHECKING:
    from invoice_tn.schema import InvoiceTN

MILLIME_QUANTUM = Decimal("0.001")
MILLIMES_PER_DINAR = Decimal("1000")
DEFAULT_FODEC_RATE_PCT = Decimal("1")
DEFAULT_TIMBRE_MILLIMES = 1000
DEFAULT_TOLERANCE_MILLIMES = 5

_CURRENCY_NOISE_RE = re.compile(
    r"(?:TND|DT|D\.T\.?|DINARS?|د\.?\s*ت\.?|دينار|%)",
    flags=re.IGNORECASE,
)
_SPACE_RE = re.compile(r"[\s\u00a0\u202f]+")

# Arabic-Indic digits to Western digits mapping
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _reject_float(value: object) -> None:
    if isinstance(value, float):
        raise TypeError(
            "Floating-point numbers are forbidden for monetary/tax values. "
            "Use str, Decimal, or int millimes instead."
        )


def _clean_numeric_string(raw: str) -> str:
    text = raw.translate(_ARABIC_DIGITS)
    text = _CURRENCY_NOISE_RE.sub("", text)
    text = _SPACE_RE.sub("", text).strip()
    if not text:
        raise ValueError(f"Empty numeric string after cleaning: {raw!r}")

    # Handle mixed thousand/decimal separators: e.g. "1.234,500" or "1,234.500"
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            # European/Tunisian style: "." is thousands, "," is decimal
            text = text.replace(".", "").replace(",", ".")
        else:
            # US style: "," is thousands, "." is decimal
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts) == 2:
            # Single comma in Tunisian invoices is a decimal separator (including 4-decimal unit prices like "120,0000")
            text = f"{parts[0]}.{parts[1]}"
        else:
            # Multiple commas -> thousand separators
            text = "".join(parts)
    elif text.count(".") > 1:
        parts = text.split(".")
        if len(parts[-1]) <= 3:
            text = "".join(parts[:-1]) + "." + parts[-1]
        else:
            text = "".join(parts)

    return text


def parse_decimal_exact(value: str | Decimal | int | None) -> Decimal | None:
    """Parse a non-float numeric representation into an exact Decimal."""
    if value is None:
        return None
    _reject_float(value)
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("Boolean is not a valid numeric value.")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        cleaned = _clean_numeric_string(stripped)
        try:
            return Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"Cannot parse decimal value: {value!r}") from exc
    raise TypeError(f"Unsupported type for exact decimal parsing: {type(value).__name__}")


def parse_millimes(value: str | Decimal | int | None) -> int | None:
    """Parse a dinar string/Decimal (or integer millimes if int is passed) into int millimes.

    Notes:
    - `str` and `Decimal` are interpreted in TND (e.g. `"1191.000"` -> `1191000`).
    - `int` is already interpreted as exact millimes (e.g. `1000` -> `1000`).
    - `float` raises `TypeError`.
    """
    if value is None:
        return None
    _reject_float(value)
    if isinstance(value, bool):
        raise TypeError("Boolean is not a valid millimes value.")
    if isinstance(value, int):
        return value
    dec = parse_decimal_exact(value)
    if dec is None:
        return None
    quantized = dec.quantize(MILLIME_QUANTUM, rounding=ROUND_HALF_UP)
    return int((quantized * MILLIMES_PER_DINAR).to_integral_value(rounding=ROUND_HALF_UP))


def round_millimes(value: Decimal) -> int:
    """Round a Decimal already expressed in millimes to the nearest integer millime."""
    _reject_float(value)
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def millimes_to_decimal(millimes: int | None) -> Decimal | None:
    """Convert integer millimes to an exact 3-decimal Decimal (e.g. 1191000 -> Decimal('1191.000'))."""
    if millimes is None:
        return None
    if isinstance(millimes, bool) or not isinstance(millimes, int):
        raise TypeError(f"Expected int millimes, got {type(millimes).__name__}")
    return (Decimal(millimes) / MILLIMES_PER_DINAR).quantize(MILLIME_QUANTUM)


def format_millimes(millimes: int | None) -> str | None:
    """Format integer millimes as an exact 3-decimal TND string (e.g. '1191.000')."""
    if millimes is None:
        return None
    dec = millimes_to_decimal(millimes)
    return f"{dec:.3f}"


def compute_line_ht(
    quantity: Decimal | str | int,
    unit_price_millimes: int,
    discount_millimes: int = 0,
) -> int:
    """Compute net HT for one line in exact integer millimes."""
    _reject_float(quantity)
    _reject_float(unit_price_millimes)
    _reject_float(discount_millimes)
    qty = parse_decimal_exact(quantity)
    if qty is None:
        raise ValueError("Line quantity cannot be None")
    gross = round_millimes(qty * Decimal(unit_price_millimes))
    return gross - discount_millimes


@dataclass(frozen=True)
class LineCalculationInput:
    """Exact millimes input for invoice totals computation."""

    quantity: Decimal
    unit_price_millimes: int
    discount_millimes: int = 0
    fodec_applicable: bool = False
    tva_rate_pct: Decimal = Decimal("19")

    @property
    def line_ht_millimes(self) -> int:
        return compute_line_ht(self.quantity, self.unit_price_millimes, self.discount_millimes)


@dataclass(frozen=True)
class ComputedTvaRow:
    tva_rate_pct: Decimal
    base_ht_millimes: int
    fodec_millimes: int
    tva_amount_millimes: int


@dataclass(frozen=True)
class ComputedTotals:
    total_ht_brut: int
    remise_globale: int
    total_ht_net: int
    total_fodec: int
    total_tva: int
    timbre_fiscal: int
    total_ttc: int
    tva_breakdown: tuple[ComputedTvaRow, ...]
    other_taxes: int = 0
    previous_balance: int = 0


def compute_invoice_totals(
    lines: Sequence[LineCalculationInput],
    remise_globale_millimes: int = 0,
    timbre_millimes: int = DEFAULT_TIMBRE_MILLIMES,
    fodec_rate_pct: Decimal = DEFAULT_FODEC_RATE_PCT,
    other_taxes_millimes: int = 0,
    previous_balance_millimes: int = 0,
) -> ComputedTotals:
    """Compute exact Tunisian invoice totals in integer millimes.

    Applies:
    1. Line HT = quantity * unit_price - line_discount
    2. Global discount distributed proportionally across lines (exact sum preserved)
    3. FODEC (1%) on eligible net HT lines
    4. TVA (0/7/13/19%) on `HT_net + FODEC` (mandatory FODEC -> TVA cascade)
    5. Fiscal stamp (`timbre_fiscal`), sector taxes (`other_taxes`), and carry-over
       / advances (`previous_balance`, signed) added to TTC
    """
    _reject_float(remise_globale_millimes)
    _reject_float(timbre_millimes)
    _reject_float(fodec_rate_pct)
    _reject_float(other_taxes_millimes)
    _reject_float(previous_balance_millimes)

    line_hts = [line.line_ht_millimes for line in lines]
    total_ht_brut = sum(line_hts)

    # Distribute global discount proportionally while preserving exact integer sum
    net_line_hts = list(line_hts)
    if remise_globale_millimes and total_ht_brut > 0:
        allocated: list[int] = []
        for ht in line_hts:
            share = round_millimes(
                Decimal(remise_globale_millimes) * Decimal(ht) / Decimal(total_ht_brut)
            )
            allocated.append(share)
        remainder = remise_globale_millimes - sum(allocated)
        if remainder != 0 and allocated:
            max_idx = max(range(len(line_hts)), key=lambda idx: line_hts[idx])
            allocated[max_idx] += remainder
        net_line_hts = [ht - disc for ht, disc in zip(line_hts, allocated)]

    total_ht_net = sum(net_line_hts)

    # Accumulate HT_net and FODEC per TVA rate
    ht_by_rate: dict[Decimal, int] = defaultdict(int)
    fodec_by_rate: dict[Decimal, int] = defaultdict(int)

    for line, net_ht in zip(lines, net_line_hts):
        rate = line.tva_rate_pct
        ht_by_rate[rate] += net_ht
        if line.fodec_applicable:
            line_fodec = round_millimes(Decimal(net_ht) * fodec_rate_pct / Decimal("100"))
            fodec_by_rate[rate] += line_fodec
        else:
            fodec_by_rate.setdefault(rate, 0)

    breakdown_rows: list[ComputedTvaRow] = []
    total_fodec = 0
    total_tva = 0

    for rate in sorted(ht_by_rate.keys()):
        base_ht = ht_by_rate[rate]
        fodec = fodec_by_rate[rate]
        # Mandatory Tunisian fiscal rule: TVA applies to (HT_net + FODEC)
        tva_base = base_ht + fodec
        tva_amt = round_millimes(Decimal(tva_base) * rate / Decimal("100"))
        total_fodec += fodec
        total_tva += tva_amt
        breakdown_rows.append(
            ComputedTvaRow(
                tva_rate_pct=rate,
                base_ht_millimes=base_ht,
                fodec_millimes=fodec,
                tva_amount_millimes=tva_amt,
            )
        )

    total_ttc = (
        total_ht_net
        + total_fodec
        + total_tva
        + timbre_millimes
        + other_taxes_millimes
        + previous_balance_millimes
    )

    return ComputedTotals(
        total_ht_brut=total_ht_brut,
        remise_globale=remise_globale_millimes,
        total_ht_net=total_ht_net,
        total_fodec=total_fodec,
        total_tva=total_tva,
        timbre_fiscal=timbre_millimes,
        total_ttc=total_ttc,
        tva_breakdown=tuple(breakdown_rows),
        other_taxes=other_taxes_millimes,
        previous_balance=previous_balance_millimes,
    )


@dataclass(frozen=True)
class ArithmeticCheckResult:
    """Result of arithmetic consistency checks on an extracted InvoiceTN."""

    ok: bool | None
    delta_millimes: int | None
    max_delta_millimes: int | None
    issues: tuple[str, ...] = field(default_factory=tuple)


def _safe_parse_millimes(val: str | None) -> int | None:
    if val is None:
        return None
    try:
        return parse_millimes(val)
    except (ValueError, TypeError):
        return None


def check_arithmetic_consistency(
    invoice: InvoiceTN,
    tolerance_millimes: int = DEFAULT_TOLERANCE_MILLIMES,
) -> ArithmeticCheckResult:
    """Verify simple Tunisian arithmetic consistency in exact integer millimes.

    Checks:
    1. Global equation: |(HT_net + FODEC + TVA + timbre) - TTC| <= tolerance
    2. Breakdown totals: |sum(base_ht) - HT_net| <= tolerance (also tolerating HT_net + FODEC
       if the invoice prints FODEC-inclusive TVA bases) and |sum(tva_amount) - TVA| <= tolerance
    3. Per-tranche TVA calculation (accounting for FODEC cascade when FODEC > 0)
    """
    if invoice.is_out_of_scope:
        return ArithmeticCheckResult(ok=None, delta_millimes=None, max_delta_millimes=None)

    totals = invoice.totals
    ht_net = _safe_parse_millimes(totals.total_ht_net)
    ttc = _safe_parse_millimes(totals.total_ttc)

    if ttc is None:
        return ArithmeticCheckResult(
            ok=False,
            delta_millimes=None,
            max_delta_millimes=None,
            issues=("Missing total_ttc for arithmetic check",),
        )

    if ttc <= 0:
        return ArithmeticCheckResult(
            ok=False,
            delta_millimes=None,
            max_delta_millimes=None,
            issues=(f"Non-positive total_ttc ({format_millimes(ttc)}) for an in-scope invoice",),
        )

    fodec = _safe_parse_millimes(totals.total_fodec) or 0
    tva = _safe_parse_millimes(totals.total_tva) or 0
    timbre = _safe_parse_millimes(totals.timbre_fiscal) or 0
    other_taxes = _safe_parse_millimes(totals.other_taxes) or 0
    previous_balance = _safe_parse_millimes(totals.previous_balance) or 0

    # TTC-only invoices (e.g. Tunisian gas-station handwritten "facturettes" / forfaitaires)
    # print only a final TTC total with no HT/TVA split.
    if ht_net is None:
        if totals.total_tva is None and totals.total_fodec is None:
            line_amounts = [_safe_parse_millimes(l.line_total_ht) for l in invoice.lines]
            valid_line_amounts = [a for a in line_amounts if a is not None]
            if valid_line_amounts:
                line_delta = sum(valid_line_amounts) + other_taxes + previous_balance - ttc
                is_ok = abs(line_delta) <= tolerance_millimes
                issues_ttc = (
                    ()
                    if is_ok
                    else (
                        f"TTC-only lines mismatch: sum={format_millimes(sum(valid_line_amounts))} "
                        f"vs total_ttc={format_millimes(ttc)} (delta={line_delta} millimes)",
                    )
                )
                return ArithmeticCheckResult(
                    ok=is_ok,
                    delta_millimes=line_delta,
                    max_delta_millimes=abs(line_delta),
                    issues=issues_ttc,
                )
            return ArithmeticCheckResult(ok=None, delta_millimes=None, max_delta_millimes=None)
        return ArithmeticCheckResult(
            ok=False,
            delta_millimes=None,
            max_delta_millimes=None,
            issues=("Missing total_ht_net for arithmetic check",),
        )

    issues: list[str] = []

    expected_ttc = ht_net + fodec + tva + timbre + other_taxes + previous_balance
    global_delta = expected_ttc - ttc
    deltas: list[int] = [abs(global_delta)]

    if abs(global_delta) > tolerance_millimes:
        issues.append(
            f"Global TTC mismatch: expected {format_millimes(expected_ttc)} "
            f"vs printed {format_millimes(ttc)} (delta={global_delta} millimes)"
        )

    # Optional HT brut - remise globale == HT net check if both printed
    ht_brut = _safe_parse_millimes(totals.total_ht_brut)
    remise_globale = _safe_parse_millimes(totals.remise_globale)
    if ht_brut is not None and remise_globale is not None:
        ht_delta = (ht_brut - remise_globale) - ht_net
        deltas.append(abs(ht_delta))
        if abs(ht_delta) > tolerance_millimes:
            issues.append(
                f"HT net mismatch: brut - remise = {format_millimes(ht_brut - remise_globale)} "
                f"vs net {format_millimes(ht_net)} (delta={ht_delta} millimes)"
            )

    # Breakdown consistency
    if invoice.tva_breakdown:
        parsed_rows: list[tuple[Decimal, int, int]] = []
        parse_failed = False
        for row in invoice.tva_breakdown:
            try:
                rate = parse_decimal_exact(row.tva_rate)
            except (ValueError, TypeError):
                rate = None
            base = _safe_parse_millimes(row.base_ht)
            tva_amt = _safe_parse_millimes(row.tva_amount)
            if rate is None or base is None or tva_amt is None:
                parse_failed = True
                issues.append(f"Unparseable tva_breakdown row: {row}")
            else:
                parsed_rows.append((rate, base, tva_amt))

        if parsed_rows and not parse_failed:
            sum_base = sum(r[1] for r in parsed_rows)
            sum_tva = sum(r[2] for r in parsed_rows)

            # Invoices may print TVA base as HT_net or as (HT_net + FODEC)
            base_delta_ht = abs(sum_base - ht_net)
            base_delta_with_fodec = abs(sum_base - (ht_net + fodec))
            base_delta = min(base_delta_ht, base_delta_with_fodec)
            bases_include_fodec = fodec > 0 and base_delta_with_fodec < base_delta_ht
            deltas.append(base_delta)
            if base_delta > tolerance_millimes:
                issues.append(
                    f"TVA breakdown base sum mismatch: sum={format_millimes(sum_base)} "
                    f"vs ht_net={format_millimes(ht_net)} (delta={base_delta} millimes)"
                )

            tva_sum_delta = abs(sum_tva - tva)
            deltas.append(tva_sum_delta)
            if tva_sum_delta > tolerance_millimes:
                issues.append(
                    f"TVA breakdown sum mismatch: sum={format_millimes(sum_tva)} "
                    f"vs total_tva={format_millimes(tva)} (delta={tva_sum_delta} millimes)"
                )

            # Per-tranche TVA calculation check
            # If FODEC > 0 and printed base is HT_net, cascade FODEC into the TVA base.
            fodec_by_rate_from_lines: dict[Decimal, int] = defaultdict(int)
            if invoice.lines and fodec > 0 and not bases_include_fodec:
                parsed_lines: list[tuple[int, Decimal, bool]] = []
                for line in invoice.lines:
                    l_ht = _safe_parse_millimes(line.line_total_ht)
                    try:
                        l_rate = parse_decimal_exact(line.tva_rate)
                    except (ValueError, TypeError):
                        l_rate = None
                    if l_ht is not None and l_rate is not None:
                        parsed_lines.append((l_ht, l_rate, line.fodec_applicable))

                raw_lines_sum = sum(item[0] for item in parsed_lines)
                rem_g = remise_globale or 0
                net_hts = [item[0] for item in parsed_lines]
                if rem_g and raw_lines_sum > 0:
                    alloc = [
                        round_millimes(Decimal(rem_g) * Decimal(ht) / Decimal(raw_lines_sum))
                        for ht in net_hts
                    ]
                    rem = rem_g - sum(alloc)
                    if rem != 0 and alloc:
                        max_idx = max(range(len(net_hts)), key=lambda idx: net_hts[idx])
                        alloc[max_idx] += rem
                    net_hts = [ht - d for ht, d in zip(net_hts, alloc)]

                for (_, l_rate, l_fodec), l_net_ht in zip(parsed_lines, net_hts):
                    if l_fodec:
                        fodec_by_rate_from_lines[l_rate] += round_millimes(
                            Decimal(l_net_ht) * DEFAULT_FODEC_RATE_PCT / Decimal("100")
                        )

            fodec_lines_complete = (
                bool(fodec_by_rate_from_lines)
                and abs(sum(fodec_by_rate_from_lines.values()) - fodec) <= max(tolerance_millimes, 5)
            )
            for rate, base, tva_amt in parsed_rows:
                expected_plain = round_millimes(Decimal(base) * rate / Decimal("100"))
                candidates = [abs(expected_plain - tva_amt)]
                if fodec > 0 and not bases_include_fodec:
                    if fodec_lines_complete and rate in fodec_by_rate_from_lines:
                        tranche_fodec = fodec_by_rate_from_lines[rate]
                        expected_cascade = round_millimes(
                            Decimal(base + tranche_fodec) * rate / Decimal("100")
                        )
                        candidates.append(abs(expected_cascade - tva_amt))
                    elif len(parsed_rows) == 1:
                        expected_cascade = round_millimes(
                            Decimal(base + fodec) * rate / Decimal("100")
                        )
                        candidates.append(abs(expected_cascade - tva_amt))
                    else:
                        # Without line-level FODEC flags, the tranche's FODEC share lies in
                        # [0, min(total_fodec, round(base * 1%) + 5)] (allowing per-line FODEC rounding).
                        max_tranche_fodec = min(
                            fodec,
                            round_millimes(Decimal(base) * DEFAULT_FODEC_RATE_PCT / Decimal("100")) + 5,
                        )
                        expected_max = round_millimes(
                            Decimal(base + max_tranche_fodec) * rate / Decimal("100")
                        )
                        if expected_plain <= tva_amt <= expected_max:
                            candidates.append(0)
                        else:
                            candidates.append(abs(expected_max - tva_amt))
                tranche_delta = min(candidates)
                deltas.append(tranche_delta)
                if tranche_delta > tolerance_millimes:
                    issues.append(
                        f"TVA tranche {rate}% mismatch: base={format_millimes(base)}, "
                        f"printed_tva={format_millimes(tva_amt)} (delta={tranche_delta} millimes)"
                    )

    max_delta = max(deltas) if deltas else abs(global_delta)
    return ArithmeticCheckResult(
        ok=len(issues) == 0,
        delta_millimes=global_delta,
        max_delta_millimes=max_delta,
        issues=tuple(issues),
    )


def sum_millimes(values: Iterable[int | None]) -> int:
    """Sum non-null integer millimes."""
    return sum(v for v in values if v is not None)
