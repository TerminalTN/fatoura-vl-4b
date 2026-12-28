"""Pydantic v2 extraction schema (InvoiceTN) and lightweight normalization helpers.

Invariants (from AGENTS.md):
- Pure extraction: the VLM copies visible fields as exact strings (3-decimal amounts),
  never calculating totals or fixing printed arithmetic errors.
- Monetary fields reject float inputs strictly.
- Out-of-scope documents (Avoir, Devis, BL, thermal receipts, >3 pages, non-TND,
  unsupported taxes) are flagged cleanly via `is_out_of_scope` + `out_of_scope_reason`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from invoice_tn.money import parse_decimal_exact, parse_millimes

MAX_SUPPORTED_PAGES = 3

_MF_ALPHA = "ABCDEFGHJKLMNPQRSTVWXYZ"
_MF_WEIGHTS = (7, 6, 5, 4, 3, 2, 1)

_MF_PREFIX_RE = re.compile(
    r"^(?:(?:M\.?\s*F\.?|I\.?\s*F\.?|CODE\s+T\.?\s*V\.?\s*A\.?|C\.?\s*T\.?\s*V\.?\s*A\.?|T\.?\s*V\.?\s*A\.?|MATRICULE\s+FISCAL|MAT\.?\s*FISCAL|IDENTIFIANT\s+FISCAL|SIRET|TN|المعرف\s+الجبائي|أ\.?\s*ج\.?\s*م\.?)\s*[:\-]?\s*)+(?:N[°o\.]\s*[:\-]?\s*)?",
    flags=re.IGNORECASE,
)
_MF_LEADING_RC_RE = re.compile(
    r"^R\.?\s*C\.?\s*S?\.?\s*[:\-]?\s*[A-Z0-9\-\s]+?(?:/|\||\-)+\s*(?:C\.?\s*D\.?|M\.?\s*F\.?|CODE\s+T\.?\s*V\.?\s*A\.?)\s*[:\-]?\s*",
    flags=re.IGNORECASE,
)
_MF_TRAILING_META_RE = re.compile(
    r"(?:/|\s|\||\-)+(?:(?:C\.?\s*D\.?|R\.?\s*C\.?\s*S?\.?|CAPITAL|R\.?\s*I\.?\s*B\.?)\s*[:\-].*|CODE\s+(?:EN\s+)?DOUANE(?:\s*[:\-].*)?)$",
    flags=re.IGNORECASE,
)
_MF_FULL_RE = re.compile(r"^(\d{6,7})([A-Z])(?:([APBDN])([MPCNE])|([MPCNE])([APBDN]))(\d{3,4})$")
_MF_SHORT4_FULL_RE = re.compile(r"^(\d{4})([A-Z])(?:([APBDN])([MPCNE])|([MPCNE])([APBDN]))(\d{3})$")
_MF_NO_KEY_RE = re.compile(r"^(\d{6,7})([APBDN])([MPCNE])(\d{3})$")
_MF_NO_EST_RE = re.compile(r"^(\d{6,7})([A-Z])([APBDN])([MPCNE])$")
# Generic prefix extractor when valid MF is followed by a separator and trailing OCR noise
# (e.g. "789012/H/M/A/000-BC-B 117632002" where "RC" was misread as "BC")
_MF_LEADING_FULL_PREFIX_RE = re.compile(
    r"^(\d{4,7})[\s/\-]*([A-Z])[\s/\-]*(?:([APBDN])[\s/\-]*([MPCNE])|([MPCNE])[\s/\-]*([APBDN]))[\s/\-]*(\d{3})(?=[\s/\-|,;]+.+)"
)
_MF_LEADING_NO_KEY_PREFIX_RE = re.compile(
    r"^(\d{6,7})[\s/\-]*([APBDN])[\s/\-]*([MPCNE])[\s/\-]*(\d{3})(?=[\s/\-|,;]+.+)"
)
# Reversed RTL order common in Tunisian ERPs: EEE / Cat / TVA / NNNNNNN / Key (e.g. "000/C/P/1606341/S" or "OOOMA1360534M")
_MF_REVERSED_FULL_RE = re.compile(r"^([0-9O]{3})([MPCNE])([APBDN])(\d{6,7})([A-Z])$")
_MF_REVERSED_NO_KEY_RE = re.compile(r"^([0-9O]{3})([MPCNE])([APBDN])(\d{6,7})$")
# Short official 7-digit + alpha check-key format (e.g. "1739051W")
_MF_SHORT_KEY_RE = re.compile(r"^(\d{7})([A-Z])$")
# Plausible fallback MF shape (short 7-digit+key like "1700798E", legacy 5-digit "11111AAM000", or minor typos)
# Rejects non-MF text such as company names, addresses, R.C. numbers ("B0123452018"), phone numbers, or RIBs.
_MF_PLAUSIBLE_FALLBACK_RE = re.compile(
    r"^(?:\d{5,7}[A-Z]{1,3}\d{0,4}|\d{3}[A-Z]{1,3}\d{5,7}[A-Z]?)$"
)

_FR_MONTHS = {
    "janvier": "01",
    "janv": "01",
    "jan": "01",
    "février": "02",
    "fevrier": "02",
    "févr": "02",
    "fevr": "02",
    "fev": "02",
    "mars": "03",
    "mar": "03",
    "avril": "04",
    "avr": "04",
    "mai": "05",
    "juin": "06",
    "juillet": "07",
    "juil": "07",
    "août": "08",
    "aout": "08",
    "septembre": "09",
    "sept": "09",
    "sep": "09",
    "octobre": "10",
    "oct": "10",
    "novembre": "11",
    "nov": "11",
    "décembre": "12",
    "decembre": "12",
    "déc": "12",
    "dec": "12",
}


class DocumentClass(str, Enum):
    FACTURE = "FACTURE"
    AVOIR = "AVOIR"
    DEVIS = "DEVIS"
    BON_LIVRAISON = "BON_LIVRAISON"
    TICKET = "TICKET"
    AUTRE = "AUTRE"


class OutOfScopeReason(str, Enum):
    NON_INVOICE_DOCUMENT = "NON_INVOICE_DOCUMENT"
    NON_TND_CURRENCY = "NON_TND_CURRENCY"
    PAGE_LIMIT_EXCEEDED = "PAGE_LIMIT_EXCEEDED"
    UNSUPPORTED_TAX = "UNSUPPORTED_TAX"


_NULL_STRINGS = frozenset({"null", "none", "n/a", "na", "-", "--"})
_EXEMPT_TVA_STRINGS = frozenset({"exh", "exo", "exonere", "exonéré", "exoneree", "exonérée", "exempt", "ht"})


def _validate_money_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        raise ValueError("Float amounts are forbidden in InvoiceTN; use exact decimal strings.")
    if not isinstance(value, str):
        raise ValueError(f"Monetary field must be a string or null, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped or stripped.lower() in _NULL_STRINGS:
        return None
    # Verify parseability in millimes without altering the verbatim extracted string
    parse_millimes(stripped)
    return stripped


def _validate_numeric_str(value: Any, *, allow_exempt_zero: bool = False) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        raise ValueError("Float numeric strings are forbidden in InvoiceTN; use exact strings.")
    if not isinstance(value, str):
        raise ValueError(f"Numeric field must be a string or null, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped or stripped.lower() in _NULL_STRINGS:
        return None
    if allow_exempt_zero and stripped.lower() in _EXEMPT_TVA_STRINGS:
        return "0"
    parse_decimal_exact(stripped)
    return stripped


class PartyInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    matricule_fiscal: str | None = None


class InvoiceLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    quantity: str | None = None
    unit_price_ht: str | None = None
    discount: str | None = None
    fodec_applicable: bool = False
    tva_rate: str | None = None
    line_total_ht: str | None = None

    @field_validator("quantity", mode="before")
    @classmethod
    def _check_quantity_field(cls, value: Any) -> str | None:
        return _validate_numeric_str(value)

    @field_validator("tva_rate", mode="before")
    @classmethod
    def _check_tva_rate_field(cls, value: Any) -> str | None:
        return _validate_numeric_str(value, allow_exempt_zero=True)

    @field_validator("unit_price_ht", "discount", "line_total_ht", mode="before")
    @classmethod
    def _check_money_fields(cls, value: Any) -> str | None:
        return _validate_money_str(value)


class TvaBreakdownItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tva_rate: str
    base_ht: str
    tva_amount: str

    @field_validator("tva_rate", mode="before")
    @classmethod
    def _check_rate(cls, value: Any) -> str:
        res = _validate_numeric_str(value)
        if res is None:
            raise ValueError("tva_rate cannot be empty")
        return res

    @field_validator("base_ht", "tva_amount", mode="before")
    @classmethod
    def _check_amounts(cls, value: Any) -> str:
        res = _validate_money_str(value)
        if res is None:
            raise ValueError("TVA breakdown amount cannot be empty")
        return res


class InvoiceTotals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_ht_brut: str | None = None
    remise_globale: str | None = None
    total_ht_net: str | None = None
    total_fodec: str | None = None
    total_tva: str | None = None
    timbre_fiscal: str | None = None
    other_taxes: str | None = None
    previous_balance: str | None = None
    total_ttc: str | None = None

    @field_validator(
        "total_ht_brut",
        "remise_globale",
        "total_ht_net",
        "total_fodec",
        "total_tva",
        "timbre_fiscal",
        "other_taxes",
        "previous_balance",
        "total_ttc",
        mode="before",
    )
    @classmethod
    def _check_totals(cls, value: Any) -> str | None:
        return _validate_money_str(value)


class InvoiceTN(BaseModel):
    """Minimal pure-extraction JSON schema for a Tunisian invoice (1 to 3 pages).

    Field order places `totals` and `tva_breakdown` BEFORE `lines` so autoregressive
    VLM decoding emits summary amounts first without contamination from detail rows.
    """

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(default=1, ge=1)
    total_pages: int = Field(default=1, ge=1)
    document_class: DocumentClass = DocumentClass.FACTURE
    currency: str = "TND"
    is_handwritten: bool = False
    is_out_of_scope: bool = False
    out_of_scope_reason: OutOfScopeReason | None = None
    supplier: PartyInfo = Field(default_factory=PartyInfo)
    customer: PartyInfo = Field(default_factory=PartyInfo)
    invoice_number: str | None = None
    invoice_date: str | None = None
    totals: InvoiceTotals = Field(default_factory=InvoiceTotals)
    tva_breakdown: list[TvaBreakdownItem] = Field(default_factory=list)
    lines: list[InvoiceLine] = Field(default_factory=list)
    tva_suspension_ref: str | None = None

    @field_validator("supplier", "customer", mode="before")
    @classmethod
    def _coerce_null_party(cls, value: Any) -> Any:
        return PartyInfo() if value is None else value

    @field_validator("totals", mode="before")
    @classmethod
    def _coerce_null_totals(cls, value: Any) -> Any:
        return InvoiceTotals() if value is None else value

    @field_validator("lines", mode="before")
    @classmethod
    def _coerce_null_lines(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("tva_breakdown", mode="before")
    @classmethod
    def _coerce_and_clean_tva_breakdown(cls, value: Any) -> Any:
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        cleaned: list[Any] = []
        for item in value:
            if isinstance(item, dict):
                raw_rate = item.get("tva_rate")
                if raw_rate is None:
                    continue
                if isinstance(raw_rate, str) and (
                    not raw_rate.strip() or raw_rate.strip().lower() in _NULL_STRINGS
                ):
                    continue
            cleaned.append(item)
        return cleaned

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            return "TND"
        cleaned = str(value).strip().upper()
        if cleaned in {"DT", "D.T", "D.T.", "DINAR", "DINARS", "DINAR TUNISIEN", "د.ت", "دت"}:
            return "TND"
        return cleaned

    @model_validator(mode="after")
    def _enforce_scope_flags(self) -> InvoiceTN:
        if self.total_pages > MAX_SUPPORTED_PAGES:
            self.is_out_of_scope = True
            if self.out_of_scope_reason is None:
                self.out_of_scope_reason = OutOfScopeReason.PAGE_LIMIT_EXCEEDED
        elif self.document_class != DocumentClass.FACTURE:
            self.is_out_of_scope = True
            if self.out_of_scope_reason is None:
                self.out_of_scope_reason = OutOfScopeReason.NON_INVOICE_DOCUMENT
        elif self.currency != "TND":
            self.is_out_of_scope = True
            if self.out_of_scope_reason is None:
                self.out_of_scope_reason = OutOfScopeReason.NON_TND_CURRENCY
        elif self.out_of_scope_reason is not None:
            self.is_out_of_scope = True
        return self

    @classmethod
    def make_out_of_scope(
        cls,
        reason: OutOfScopeReason,
        *,
        document_class: DocumentClass = DocumentClass.AUTRE,
        currency: str = "TND",
        total_pages: int = 1,
    ) -> InvoiceTN:
        return cls(
            page_number=1,
            total_pages=total_pages,
            document_class=document_class,
            currency=currency,
            is_out_of_scope=True,
            out_of_scope_reason=reason,
        )


def normalize_mf(raw: str | None) -> str | None:
    """Normalize a Tunisian Matricule Fiscal string for comparison/storage.

    Examples:
    - 'MF: 1234567 A/M/000' -> '1234567/A/M/000'
    - '1234567A / A / M / 000' -> '1234567/A/A/M/000'
    - '1234567-X-A-M-000' -> '1234567/X/A/M/000'
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text or text.lower() in _NULL_STRINGS:
        return None
    text = _MF_LEADING_RC_RE.sub("", text)
    text = _MF_TRAILING_META_RE.sub("", text)
    text = _MF_PREFIX_RE.sub("", text).upper()
    compact = re.sub(r"[^A-Z0-9]", "", text)
    if not compact:
        return None

    m_full = _MF_FULL_RE.match(compact)
    if m_full:
        digits, key, tva1, cat1, cat2, tva2, est = m_full.groups()
        l1, l2 = (tva1, cat1) if tva1 is not None else (cat2, tva2)
        if est == "0000":
            est = "000"
        if len(est) == 3:
            return "/".join([digits.zfill(7), key, l1, l2, est])

    m_short4 = _MF_SHORT4_FULL_RE.match(compact)
    if m_short4:
        digits, key, tva1, cat1, cat2, tva2, est = m_short4.groups()
        l1, l2 = (tva1, cat1) if tva1 is not None else (cat2, tva2)
        return "/".join([digits.zfill(7), key, l1, l2, est])

    m_rev_full = _MF_REVERSED_FULL_RE.match(compact)
    if m_rev_full:
        est, cat, tva, digits, key = m_rev_full.groups()
        est = est.replace("O", "0")
        return "/".join([digits.zfill(7), key, tva, cat, est])

    m_no_key = _MF_NO_KEY_RE.match(compact)
    if m_no_key:
        digits, *rest = m_no_key.groups()
        return "/".join([digits.zfill(7), *rest])

    m_rev_no_key = _MF_REVERSED_NO_KEY_RE.match(compact)
    if m_rev_no_key:
        est, cat, tva, digits = m_rev_no_key.groups()
        est = est.replace("O", "0")
        return "/".join([digits.zfill(7), tva, cat, est])

    m_no_est = _MF_NO_EST_RE.match(compact)
    if m_no_est:
        digits, *rest = m_no_est.groups()
        return "/".join([digits.zfill(7), *rest]) + "/000"

    # Generic leading-prefix extraction when followed by a separator and OCR noise
    # (e.g. "789012/H/M/A/000-BC-B 117632002" where "RC" was misread as "BC")
    m_lead_full = _MF_LEADING_FULL_PREFIX_RE.match(text.strip())
    if m_lead_full:
        digits, key, tva1, cat1, cat2, tva2, est = m_lead_full.groups()
        l1, l2 = (tva1, cat1) if tva1 is not None else (cat2, tva2)
        return "/".join([digits.zfill(7), key, l1, l2, est])

    m_lead_no_key = _MF_LEADING_NO_KEY_PREFIX_RE.match(text.strip())
    if m_lead_no_key:
        digits, tva, cat, est = m_lead_no_key.groups()
        return "/".join([digits.zfill(7), tva, cat, est])

    if _MF_PLAUSIBLE_FALLBACK_RE.match(compact):
        return compact
    return None


def compute_mf_mod23_key(digits: str) -> str:
    """Compute the official Tunisian Matricule Fiscal Modulo 23 check letter."""
    cleaned = digits.strip()
    if not cleaned.isdigit() or len(cleaned) > 7:
        raise ValueError(f"Expected 1 to 7 digits for Tunisian MF Mod23 key, got {digits!r}")
    padded = cleaned.zfill(7)
    total = sum(int(d) * w for d, w in zip(padded, _MF_WEIGHTS, strict=True))
    return _MF_ALPHA[total % 23]


@dataclass(frozen=True)
class Mod23CheckResult:
    valid: bool | None
    normalized: str | None
    expected_key: str | None
    actual_key: str | None
    message: str


def check_mf_mod23(raw_mf: str | None) -> Mod23CheckResult:
    """Verify the Tunisian Matricule Fiscal Modulo 23 check letter."""
    norm = normalize_mf(raw_mf)
    if not norm:
        return Mod23CheckResult(
            valid=None,
            normalized=norm,
            expected_key=None,
            actual_key=None,
            message="absent ou non standard",
        )
    digits_part: str | None = None
    actual: str | None = None
    if "/" in norm:
        parts = norm.split("/")
        if len(parts) >= 2 and len(parts[0]) == 7 and parts[0].isdigit() and len(parts[1]) == 1 and parts[1].isalpha():
            digits_part, actual = parts[0], parts[1]
    else:
        m_short = _MF_SHORT_KEY_RE.match(norm)
        if m_short:
            digits_part, actual = m_short.groups()
    if digits_part is None or actual is None:
        return Mod23CheckResult(
            valid=None,
            normalized=norm,
            expected_key=None,
            actual_key=None,
            message=f"format incomplet ({norm})",
        )
    expected = compute_mf_mod23_key(digits_part)
    if actual == expected:
        return Mod23CheckResult(
            valid=True,
            normalized=norm,
            expected_key=expected,
            actual_key=actual,
            message=f"OK (clé {expected})",
        )
    return Mod23CheckResult(
        valid=False,
        normalized=norm,
        expected_key=expected,
        actual_key=actual,
        message=f"ALERTE clé invalide (lu {actual}, attendu {expected} pour {digits_part})",
    )


def parse_invoice_month(raw_date: str | None) -> str | None:
    """Extract 'YYYY-MM' from common Tunisian invoice date formats."""
    if not raw_date or not raw_date.strip():
        return None
    text = raw_date.strip().lower()

    # ISO: YYYY-MM-DD or YYYY/MM/DD
    m_iso = re.search(r"\b(20\d{2}|19\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", text)
    if m_iso:
        year, month = int(m_iso.group(1)), int(m_iso.group(2))
        if 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"

    # DMY: DD/MM/YYYY or DD-MM-YYYY or DD.MM.YYYY
    m_dmy = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](20\d{2}|19\d{2})\b", text)
    if m_dmy:
        month, year = int(m_dmy.group(2)), int(m_dmy.group(3))
        if 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"

    # Short DMY with 2-digit year: DD/MM/YY (e.g. "06/11/17" -> "2017-11")
    m_dmy_short = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2})\b", text)
    if m_dmy_short:
        month, yy = int(m_dmy_short.group(2)), int(m_dmy_short.group(3))
        year = 2000 + yy if yy <= 69 else 1900 + yy
        if 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"

    # French month name: "15 mars 2026" or "6. janvier 2026"
    m_fr = re.search(r"\b\d{1,2}\.?\s+([a-zàâéèêîôûç\.]+)\s+(20\d{2}|19\d{2})\b", text)
    if m_fr:
        month_key = m_fr.group(1).rstrip(".")
        if month_key in _FR_MONTHS:
            return f"{int(m_fr.group(2)):04d}-{_FR_MONTHS[month_key]}"

    return None


def _pick_first(*values: str | None) -> str | None:
    for v in values:
        if v is not None and v.strip():
            return v
    return None


def _pick_last(*values: str | None) -> str | None:
    for v in reversed(values):
        if v is not None and v.strip():
            return v
    return None


def aggregate_pages(pages: list[InvoiceTN]) -> InvoiceTN:
    """Deterministically aggregate 1 to 3 per-page InvoiceTN extractions into one document."""
    if not pages:
        raise ValueError("Cannot aggregate an empty list of pages.")
    if len(pages) > MAX_SUPPORTED_PAGES:
        return InvoiceTN.make_out_of_scope(
            OutOfScopeReason.PAGE_LIMIT_EXCEEDED,
            total_pages=len(pages),
        )
    if len(pages) == 1:
        return pages[0]

    ordered = sorted(pages, key=lambda p: p.page_number)
    first = ordered[0]

    all_lines: list[InvoiceLine] = []
    for p in ordered:
        all_lines.extend(p.lines)

    # Prefer TVA breakdown from the last page that has one
    tva_breakdown: list[TvaBreakdownItem] = []
    for p in reversed(ordered):
        if p.tva_breakdown:
            tva_breakdown = list(p.tva_breakdown)
            break

    totals = InvoiceTotals(
        total_ht_brut=_pick_last(*(p.totals.total_ht_brut for p in ordered)),
        remise_globale=_pick_last(*(p.totals.remise_globale for p in ordered)),
        total_ht_net=_pick_last(*(p.totals.total_ht_net for p in ordered)),
        total_fodec=_pick_last(*(p.totals.total_fodec for p in ordered)),
        total_tva=_pick_last(*(p.totals.total_tva for p in ordered)),
        timbre_fiscal=_pick_last(*(p.totals.timbre_fiscal for p in ordered)),
        other_taxes=_pick_last(*(p.totals.other_taxes for p in ordered)),
        previous_balance=_pick_last(*(p.totals.previous_balance for p in ordered)),
        total_ttc=_pick_last(*(p.totals.total_ttc for p in ordered)),
    )

    # Prevent a subsequent detail page (e.g. page 2/3 with a negative advance line
    # misclassified as AVOIR / NON_INVOICE_DOCUMENT) from contaminating a page 1
    # already classified as an in-scope FACTURE.
    page1_is_invoice = (
        first.document_class == DocumentClass.FACTURE and not first.is_out_of_scope
    )
    if page1_is_invoice:
        non_doc_class_reasons = [
            p.out_of_scope_reason
            for p in ordered[1:]
            if p.out_of_scope_reason is not None
            and p.out_of_scope_reason != OutOfScopeReason.NON_INVOICE_DOCUMENT
        ]
        out_of_scope_reason = non_doc_class_reasons[0] if non_doc_class_reasons else None
        is_out_of_scope = out_of_scope_reason is not None
    else:
        out_of_scope_reason = next(
            (p.out_of_scope_reason for p in ordered if p.out_of_scope_reason is not None),
            None,
        )
        is_out_of_scope = any(p.is_out_of_scope for p in ordered)

    return InvoiceTN(
        page_number=1,
        total_pages=max(len(ordered), *(p.total_pages for p in ordered)),
        document_class=first.document_class,
        currency=first.currency,
        is_handwritten=any(p.is_handwritten for p in ordered),
        is_out_of_scope=is_out_of_scope,
        out_of_scope_reason=out_of_scope_reason,
        supplier=PartyInfo(
            name=_pick_first(*(p.supplier.name for p in ordered)),
            matricule_fiscal=_pick_first(*(p.supplier.matricule_fiscal for p in ordered)),
        ),
        customer=PartyInfo(
            name=_pick_first(*(p.customer.name for p in ordered)),
            matricule_fiscal=_pick_first(*(p.customer.matricule_fiscal for p in ordered)),
        ),
        invoice_number=_pick_first(*(p.invoice_number for p in ordered)),
        invoice_date=_pick_first(*(p.invoice_date for p in ordered)),
        totals=totals,
        tva_breakdown=tva_breakdown,
        lines=all_lines,
        tva_suspension_ref=_pick_first(*(p.tva_suspension_ref for p in ordered)),
    )
