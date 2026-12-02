"""Ground-truth synthetic Tunisian invoice data generator in exact millimes.

Invariants (from AGENTS.md):
- All monetary amounts computed exclusively via `invoice_tn.money` (zero floats).
- Strict train / val / test_ood split BY VISUAL TEMPLATE (zero template overlap).
- Covers FR printed, bilingual FR/AR RTL, degraded photo, multipage (2-3p),
  handwritten pre-printed books, and controlled OUT_OF_SCOPE examples.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from invoice_tn.money import (
    LineCalculationInput,
    compute_invoice_totals,
    format_millimes,
)
from invoice_tn.schema import (
    DocumentClass,
    InvoiceLine,
    InvoiceTN,
    InvoiceTotals,
    OutOfScopeReason,
    PartyInfo,
    TvaBreakdownItem,
)

SplitName = Literal["train", "val", "test_ood"]
StratumName = Literal["fr_clean", "fr_ar", "degraded_photo", "multipage", "handwritten"]


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    filename: str
    split: SplitName
    stratum: StratumName
    bilingual_ar: bool = False
    handwritten: bool = False
    multipage_capable: bool = False
    degradation_profile: str = "light_scan"
    supports_out_of_scope: bool = False


# 16 distinct visual templates strictly partitioned across train (11), val (2), test_ood (3)
TEMPLATE_REGISTRY: tuple[TemplateSpec, ...] = (
    # --- TRAIN (11 templates) ---
    TemplateSpec("tr_fr_erp_classic", "tr_fr_erp_classic.html", "train", "fr_clean", degradation_profile="clean"),
    TemplateSpec("tr_fr_sage_grid", "tr_fr_sage_grid.html", "train", "fr_clean", degradation_profile="light_scan"),
    TemplateSpec("tr_fr_modern_blue", "tr_fr_modern_blue.html", "train", "degraded_photo", degradation_profile="degraded_photo"),
    TemplateSpec("tr_fr_industrial_fodec", "tr_fr_industrial_fodec.html", "train", "degraded_photo", degradation_profile="degraded_photo"),
    TemplateSpec("tr_fr_minimal_excel", "tr_fr_minimal_excel.html", "train", "fr_clean", degradation_profile="light_scan"),
    TemplateSpec("tr_ar_bilingual_header", "tr_ar_bilingual_header.html", "train", "fr_ar", bilingual_ar=True, degradation_profile="light_scan"),
    TemplateSpec("tr_ar_rtl_classic", "tr_ar_rtl_classic.html", "train", "fr_ar", bilingual_ar=True, degradation_profile="degraded_photo"),
    TemplateSpec("tr_multi_erp_long", "tr_multi_erp_long.html", "train", "multipage", multipage_capable=True, degradation_profile="light_scan"),
    TemplateSpec("tr_multi_bilingual", "tr_multi_bilingual.html", "train", "multipage", bilingual_ar=True, multipage_capable=True, degradation_profile="degraded_photo"),
    TemplateSpec("tr_handwritten_carnet_blue", "tr_handwritten_carnet_blue.html", "train", "handwritten", handwritten=True, degradation_profile="carbon_handwritten"),
    TemplateSpec("tr_handwritten_carnet_ar", "tr_handwritten_carnet_ar.html", "train", "handwritten", bilingual_ar=True, handwritten=True, degradation_profile="carbon_handwritten"),
    # --- VAL (2 unseen templates) ---
    TemplateSpec("val_bilingual_boxed", "val_bilingual_boxed.html", "val", "fr_ar", bilingual_ar=True, multipage_capable=True, degradation_profile="degraded_photo"),
    TemplateSpec("val_handwritten_souche", "val_handwritten_souche.html", "val", "handwritten", handwritten=True, degradation_profile="carbon_handwritten"),
    # --- TEST_OOD (3 unseen templates) ---
    TemplateSpec("test_fr_corporate_oos", "test_fr_corporate_oos.html", "test_ood", "fr_clean", multipage_capable=True, degradation_profile="light_scan", supports_out_of_scope=True),
    TemplateSpec("test_ar_modern_degraded", "test_ar_modern_degraded.html", "test_ood", "fr_ar", bilingual_ar=True, degradation_profile="degraded_photo", supports_out_of_scope=True),
    TemplateSpec("test_handwritten_carbon", "test_handwritten_carbon.html", "test_ood", "handwritten", handwritten=True, degradation_profile="carbon_handwritten"),
)


_SUPPLIERS_FR = [
    ("STE TUNISIENNE DE DISTRIBUTION INDUSTRIELLE SARL", "Zone Industrielle Ben Arous, 2013"),
    ("MAGHREB EQUIPEMENTS & SERVICES SA", "Rue du Lac Léman, Les Berges du Lac, Tunis 1053"),
    ("CARTHAGE INFORMATIQUE & RESEAUX SUARL", "Avenue Habib Bourguiba, Sfax 3000"),
    ("ATLAS MATERIAUX DE CONSTRUCTION SARL", "Route de Tunis Km 4, Sousse 4000"),
    ("MEDITERRANEE LOGISTIQUE & TRANSIT SA", "Port de Radès, 2040 Ben Arous"),
    ("DELTA BUREAUTIQUE & FOURNITURES SARL", "Centre Urbain Nord, 1082 Tunis"),
    ("EL BADR ELECTRO-MECANIQUE SARL", "Zone Industrielle Charguia II, 2035 Ariana"),
    ("NORD-SUD MAINTENANCE & CLIMATISATION SUARL", "Avenue de la Liberté, Bizerte 7000"),
    ("SOLAIRE ENERGIE TUNISIE SA", "Technopole El Ghazala, 2088 Ariana"),
    ("COMPTOIR GENERAL DE QUINCAILLERIE SARL", "Route de Gabès Km 2, Sfax 3003"),
]

_SUPPLIERS_AR = [
    ("شركة قرطاج للتوزيع والتجارة ش.ذ.م.م", "المنطقة الصناعية بن عروس 2013 تونس"),
    ("شركة المنار للتجهيزات المكتبية والمعلوماتية", "شارع الحبيب بورقيبة، صفاقس 3000"),
    ("شركة المتوسط لمواد البناء والأشغال العامة", "طريق تونس كلم 5، سوسة 4000"),
    ("شركة النور للصيانة الصناعية والكهرباء", "المنطقة الصناعية الشرقية 2، أريانة 2035"),
    ("مؤسسة الأمل لتوريد قطع الغيار والتجهيزات", "نهج الجمهورية، نابل 8000"),
]

_CUSTOMERS_FR = [
    ("GROUPE ALFA SERVICES SARL", "Les Berges du Lac II, Tunis"),
    ("STE HORIZON TEXTILE SA", "Zone Industrielle Monastir 5000"),
    ("CABINET MERIDIEN INGENIERIE SUARL", "Montplaisir, 1073 Tunis"),
    ("ETABLISSEMENT SAHEL AGROALIMENTAIRE SA", "Akouda, 4022 Sousse"),
    ("STE PHENIX PACKAGING SARL", "Route de Gremda, 3022 Sfax"),
]

_ITEMS_FR = [
    ("Câble électrique blindé 3x2.5mm² (bobine 100m)", True, Decimal("19")),
    ("Maintenance préventive parc serveurs", False, Decimal("19")),
    ("Fournitures de bureau assorties (lot)", False, Decimal("19")),
    ("Cartouche toner laser haute capacité", False, Decimal("19")),
    ("Transport routier marchandises Tunis-Sfax", False, Decimal("7")),
    ("Consultation technique & audit énergétique", False, Decimal("13")),
    ("Pièces détachées hydrauliques industrielles", True, Decimal("19")),
    ("Profilé aluminium anodisé 6m", True, Decimal("19")),
    ("Formation professionnelle sécurité industrielle", False, Decimal("7")),
    ("Hébergement cloud et sauvegarde annuelle", False, Decimal("19")),
    ("Emballage carton renforcé (palette 500u)", True, Decimal("19")),
    ("Produit agricole conditionné (sac 25kg)", False, Decimal("7")),
    ("Installation climatiseur inverter 18000 BTU", False, Decimal("19")),
    ("Peinture acrylique façade (seau 20kg)", True, Decimal("19")),
    ("Location engin de manutention (journée)", False, Decimal("13")),
]

_ITEMS_AR = [
    ("توريد وتركيب معدات شبكات ومعلوماتية", False, Decimal("19")),
    ("قطع غيار صناعية ومستلزمات صيانة", True, Decimal("19")),
    ("خدمات نقل بري للبضائع بين الولايات", False, Decimal("7")),
    ("لوازم مكتبية وورق طباعة عالي الجودة", False, Decimal("19")),
    ("مواد بناء وأسلاك كهربائية معزولة", True, Decimal("19")),
    ("أشغال صيانة وتهيئة كهربائية", False, Decimal("13")),
]

_MF_KEY_LETTERS = "ABCDEFGHJKLMNPQRSTVWXYZ"
_MF_TVA_CODES = ["A", "A", "A", "A", "B", "D", "N", "P"]
_MF_CAT_CODES = ["M", "M", "M", "P", "C"]


def _generate_mf(
    rng: random.Random,
    *,
    non_assujetti: bool = False,
    allow_reversed: bool = True,
    handwritten_pad: bool = False,
) -> str:
    # Include legacy 6-digit MFs (e.g. 341616, 736202) as well as 7-digit MFs
    is_six_digit = rng.random() < 0.20
    digits = f"{rng.randint(100000, 999999)}" if is_six_digit else f"{rng.randint(1000000, 1999999)}"
    key = rng.choice(_MF_KEY_LETTERS)
    tva_code = rng.choice(["N", "P"]) if non_assujetti else rng.choice(["A", "A", "A", "B", "D"])
    cat_code = rng.choice(_MF_CAT_CODES)
    est = "0000" if (handwritten_pad and rng.random() < 0.15) else rng.choice(["000", "000", "000", "001", "002"])

    variants = ["slash", "compact_key", "spaced", "dash", "no_est", "glued", "code_tva", "if_num", "tva_prefix"]
    if allow_reversed and est != "0000":
        variants.extend(["reversed_slash", "reversed_glued_cd"])
    variant = rng.choice(variants)

    if variant == "slash":
        return f"{digits}/{key}/{tva_code}/{cat_code}/{est}"
    if variant == "compact_key":
        return f"{digits}{key}/{tva_code}/{cat_code}/{est}"
    if variant == "spaced":
        return f"{digits} {key} {tva_code} {cat_code} {est}"
    if variant == "dash":
        return f"{digits}-{key}-{tva_code}-{cat_code}-{est}"
    if variant == "glued":
        return f"MF{digits}{key}{tva_code}{cat_code}{est}"
    if variant == "code_tva":
        return f"Code TVA {digits}{key}{tva_code}{cat_code}{est}"
    if variant == "if_num":
        return f"IF : N° {digits} {key}/{tva_code}/{cat_code}/{est}"
    if variant == "tva_prefix":
        return f"TVA: {digits}/{key}/{tva_code}/{cat_code}/{est}"
    if variant == "reversed_slash":
        return f"{est}/{cat_code}/{tva_code}/{digits}/{key}"
    if variant == "reversed_glued_cd":
        return f"MF : {est}{cat_code}{tva_code}{digits}{key} /CD : {digits}{key}"
    return f"{digits}/{key}/{tva_code}/{cat_code}"


def _format_date(rng: random.Random, year: int, month: int, day: int) -> str:
    style = rng.choice(["dmy_slash", "dmy_dash", "iso", "dmy_dot", "dmy_short", "dmy_time", "ymd_slash"])
    if style == "dmy_slash":
        return f"{day:02d}/{month:02d}/{year:04d}"
    if style == "dmy_dash":
        return f"{day:02d}-{month:02d}-{year:04d}"
    if style == "iso":
        return f"{year:04d}-{month:02d}-{day:02d}"
    if style == "dmy_short":
        return f"{day:02d}/{month:02d}/{year % 100:02d}"
    if style == "dmy_time":
        return f"{day:02d}/{month:02d}/{year:04d} {rng.randint(8,18):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}"
    if style == "ymd_slash":
        return f"{year:04d}/{month:02d}/{day:02d}"
    return f"{day:02d}.{month:02d}.{year:04d}"


@dataclass(frozen=True)
class SyntheticSample:
    sample_id: str
    split: SplitName
    stratum: StratumName
    template: TemplateSpec
    pages: tuple[InvoiceTN, ...]
    document: InvoiceTN
    render_context: dict


def verify_no_template_leakage(
    registry: tuple[TemplateSpec, ...] = TEMPLATE_REGISTRY,
) -> None:
    """Assert that train, val, and test_ood share zero template_ids."""
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test_ood": set()}
    for spec in registry:
        by_split[spec.split].add(spec.template_id)

    for a, b in [("train", "val"), ("train", "test_ood"), ("val", "test_ood")]:
        overlap = by_split[a] & by_split[b]
        if overlap:
            raise AssertionError(
                f"Template leakage detected between {a} and {b}: {sorted(overlap)}"
            )


def _generate_out_of_scope_sample(
    sample_id: str,
    template: TemplateSpec,
    rng: random.Random,
) -> SyntheticSample:
    kind = rng.choice(["DEVIS", "BON_LIVRAISON", "AVOIR", "EUR"])
    sup_name, sup_addr = rng.choice(_SUPPLIERS_FR)
    cust_name, cust_addr = rng.choice(_CUSTOMERS_FR)
    sup_mf = _generate_mf(rng)
    cust_mf = _generate_mf(rng)
    inv_date = _format_date(rng, rng.choice([2025, 2026]), rng.randint(1, 12), rng.randint(1, 28))

    if kind == "EUR":
        doc_class = DocumentClass.FACTURE
        currency = rng.choice(["EUR", "USD"])
        reason = OutOfScopeReason.NON_TND_CURRENCY
        title = "FACTURE EXPORT"
        inv_num = f"EXP-2026-{rng.randint(100, 999)}"
        sign = 1
    elif kind == "AVOIR":
        doc_class = DocumentClass.AVOIR
        currency = "TND"
        reason = OutOfScopeReason.NON_INVOICE_DOCUMENT
        title = "FACTURE D'AVOIR"
        inv_num = f"AV-2026-{rng.randint(100, 999)}"
        sign = -1
    elif kind == "DEVIS":
        doc_class = DocumentClass.DEVIS
        currency = "TND"
        reason = OutOfScopeReason.NON_INVOICE_DOCUMENT
        title = rng.choice(["DEVIS ESTIMATIF", "FACTURE PRO FORMA"])
        inv_num = f"{'PR' if 'PRO FORMA' in title else 'DV'}-2026-{rng.randint(100, 999)}"
        sign = 1
    else:
        doc_class = DocumentClass.BON_LIVRAISON
        currency = "TND"
        reason = OutOfScopeReason.NON_INVOICE_DOCUMENT
        title = "BON DE LIVRAISON"
        inv_num = f"BL-2026-{rng.randint(100, 999)}"
        sign = 1

    # Render realistic multi-line (4 to 16 lines) Pro Forma / Devis / BL / Avoir / EUR in HTML,
    # while the ground-truth InvoiceTN target leaves lines=[] / tva_breakdown=[] / totals=null
    # so the VLM learns instant OOS rejection without truncating on 30-line Pro Formas.
    n_visual_lines = rng.randint(6, 16) if kind in {"DEVIS", "BON_LIVRAISON"} else rng.randint(2, 6)
    visual_lines = []
    total_ht_m = 0
    total_tva_m = 0
    for _ in range(n_visual_lines):
        desc, _, rate = rng.choice(_ITEMS_FR)
        qty = Decimal(rng.randint(1, 10))
        pu = rng.randint(25, 400) * 1000
        line_ht = sign * int(qty) * pu
        tva_amt = sign * int(Decimal(abs(line_ht)) * rate / Decimal("100"))
        total_ht_m += line_ht
        total_tva_m += tva_amt
        visual_lines.append(
            {
                "description": desc,
                "quantity": str(qty),
                "unit_price_ht": format_millimes(pu),
                "discount": "0.000",
                "fodec_applicable": False,
                "tva_rate": str(rate),
                "line_total_ht": format_millimes(line_ht),
            }
        )
    ttc = total_ht_m + total_tva_m

    inv = InvoiceTN(
        page_number=1,
        total_pages=1,
        document_class=doc_class,
        currency=currency,
        is_handwritten=template.handwritten,
        is_out_of_scope=True,
        out_of_scope_reason=reason,
        supplier=PartyInfo(name=sup_name, matricule_fiscal=sup_mf),
        customer=PartyInfo(name=cust_name, matricule_fiscal=cust_mf),
        invoice_number=inv_num,
        invoice_date=inv_date,
        lines=[],
        tva_breakdown=[],
        totals=InvoiceTotals(),
    )

    visual_page = inv.model_dump()
    visual_page["lines"] = visual_lines
    visual_page["tva_breakdown"] = [
        {
            "tva_rate": "19",
            "base_ht": format_millimes(total_ht_m) or "0.000",
            "tva_amount": format_millimes(total_tva_m) or "0.000",
        }
    ]
    visual_page["totals"] = {
        "total_ht_brut": format_millimes(total_ht_m),
        "remise_globale": "0.000",
        "total_ht_net": format_millimes(total_ht_m),
        "total_fodec": "0.000",
        "total_tva": format_millimes(total_tva_m),
        "timbre_fiscal": "0.000",
        "total_ttc": format_millimes(ttc),
    }

    ctx = {
        "title": title,
        "currency_label": "DT" if currency == "TND" else currency,
        "supplier_address": sup_addr,
        "customer_address": cust_addr,
        "pages": [visual_page],
        "doc": visual_page,
        "is_bilingual": template.bilingual_ar,
        "is_handwritten": template.handwritten,
        "is_ttc_only": False,
        "blank_total_box": False,
        "discount_already_deducted": False,
        "bl_reference": None,
        "total_ttc_before_timbre": None,
    }
    return SyntheticSample(
        sample_id=sample_id,
        split=template.split,
        stratum=template.stratum,
        template=template,
        pages=(inv,),
        document=inv,
        render_context=ctx,
    )


def _generate_handwritten_ttc_only_sample(
    sample_id: str,
    template: TemplateSpec,
    rng: random.Random,
) -> SyntheticSample:
    """Generate a realistic Tunisian gas-station / forfaitaire TTC-only handwritten pad."""
    stations = [
        ("Station OLA Energy El Mourouj", "Av. des Martyrs, El Mourouj"),
        ("Station OLA Energy Jbel Ouest", "Route de Zaghouan, Jbel Ouest"),
        ("Station Agil Charguia II", "Z.I. Charguia II, 2035 Ariana"),
        ("Station TotalEnergies Akouda", "Route de Tunis Km 128, Akouda"),
        ("Station Shell Sfax Nord", "Route de Tunis Km 4, Sfax"),
    ]
    sup_name, sup_addr = rng.choice(stations)
    sup_mf = _generate_mf(rng, non_assujetti=True, allow_reversed=False, handwritten_pad=True)
    year = rng.choice([2024, 2025, 2026])
    inv_date = _format_date(rng, year, rng.randint(1, 12), rng.randint(1, 28))
    fuel = rng.choice(["Essence S.S.P", "SSP", "Gasoil 50", "Gasoil Sans Soufre", "Carburant SSP"])
    amount_m = rng.choice([20_000, 30_000, 40_000, 50_000, 60_000, 80_000, 100_000])
    amount_str = format_millimes(amount_m) or "20.000"
    # Simulate real Tunisian gas-station handwritten pads:
    # - 55% leave the bottom TOTAL cell blank (amount written only in the first row, like OLA Akouda)
    # - 25% write millimes without comma (e.g. "= 20000 =" like OLA El Mourouj)
    blank_total_box = rng.random() < 0.55
    printed_amount = (
        f"= {amount_m} ="
        if rng.random() < 0.25
        else amount_str.replace(".", ",")
    )

    inv = InvoiceTN(
        page_number=1,
        total_pages=1,
        document_class=DocumentClass.FACTURE,
        currency="TND",
        is_handwritten=True,
        is_out_of_scope=False,
        out_of_scope_reason=None,
        supplier=PartyInfo(name=sup_name, matricule_fiscal=sup_mf),
        customer=PartyInfo(name=None, matricule_fiscal=None),
        invoice_number=None,
        invoice_date=inv_date,
        lines=[
            InvoiceLine(
                description=fuel,
                quantity=None,
                unit_price_ht=None,
                discount=None,
                fodec_applicable=False,
                tva_rate=None,
                line_total_ht=amount_str,
            )
        ],
        tva_breakdown=[],
        totals=InvoiceTotals(total_ttc=amount_str),
        tva_suspension_ref=None,
    )
    visual_page = inv.model_dump()
    visual_page["lines"][0]["line_total_ht"] = printed_amount
    visual_page["totals"]["total_ttc"] = "" if blank_total_box else printed_amount
    ctx = {
        "title": rng.choice(["FACTURE", "FACTURETTE", "B.L / FACTURE"]),
        "currency_label": "DT",
        "supplier_address": sup_addr,
        "customer_address": "",
        "pages": [visual_page],
        "doc": visual_page,
        "is_bilingual": template.bilingual_ar,
        "is_handwritten": True,
        "is_ttc_only": True,
        "blank_total_box": blank_total_box,
        "discount_already_deducted": False,
        "bl_reference": None,
        "total_ttc_before_timbre": None,
    }
    return SyntheticSample(
        sample_id=sample_id,
        split=template.split,
        stratum=template.stratum,
        template=template,
        pages=(inv,),
        document=inv,
        render_context=ctx,
    )


_V3_DISTRACTOR_TEMPLATES: frozenset[str] = frozenset(
    {
        "tr_fr_erp_classic",
        "tr_fr_industrial_fodec",
        "tr_fr_modern_blue",
        "tr_fr_sage_grid",
        "tr_ar_bilingual_header",
        "val_bilingual_boxed",
        "test_fr_corporate_oos",
    }
)


def _format_visual_money(val: str | None, style: str, suffix: str = "") -> str | None:
    """Format an exact decimal string for realistic Tunisian HTML rendering only."""
    if val is None or not val.strip():
        return val
    s = val.strip()
    sign = ""
    if s.startswith("-"):
        sign = "-"
        s = s[1:]
    if "." in s:
        int_part, frac_part = s.split(".", 1)
    else:
        int_part, frac_part = s, ""
    if style in {"space_comma", "space_dot"} and int_part.isdigit() and len(int_part) > 3:
        rev = int_part[::-1]
        int_part = " ".join(rev[i : i + 3] for i in range(0, len(rev), 3))[::-1]
    dec_sep = "," if style in {"space_comma", "comma"} else "."
    formatted = f"{sign}{int_part}{dec_sep}{frac_part}" if frac_part else f"{sign}{int_part}"
    return f"{formatted}{suffix}" if suffix else formatted


def _format_visual_page_amounts(visual_page: dict, style: str, total_suffix: str) -> None:
    """Apply Tunisian visual number formatting (spaces/commas/DT) in-place to HTML context only."""
    for line in visual_page.get("lines", []):
        for k in ("unit_price_ht", "discount", "line_total_ht"):
            if line.get(k) is not None:
                line[k] = _format_visual_money(line[k], style)
    for row in visual_page.get("tva_breakdown", []):
        for k in ("base_ht", "tva_amount"):
            if row.get(k) is not None:
                row[k] = _format_visual_money(row[k], style)
    totals = visual_page.get("totals") or {}
    for k in (
        "total_ht_brut",
        "remise_globale",
        "total_ht_net",
        "total_fodec",
        "total_tva",
        "timbre_fiscal",
        "total_ttc",
    ):
        if totals.get(k) is not None:
            totals[k] = _format_visual_money(totals[k], style, suffix=total_suffix)


def _generate_tunisian_distractors(rng: random.Random) -> dict[str, str]:
    """Generate realistic Tunisian R.C., phone, and RIB strings (non-MF distractors)."""
    rc_city = rng.choice(["B01", "B02", "B11", "B14", "B24"])
    rc_num = f"{rc_city}{rng.randint(10000, 99999)}{rng.randint(2010, 2025)}"
    tel_prefix = rng.choice(["71", "72", "73", "74", "36"])
    tel = f"+216 {tel_prefix} {rng.randint(100, 999)} {rng.randint(100, 999)}"
    rib = f"{rng.choice(['08', '07', '10', '14', '20'])} {rng.randint(100, 999)} {rng.randint(10000000000, 99999999999)} {rng.randint(10, 99)}"
    return {"supplier_rc": rc_num, "supplier_tel": tel, "supplier_rib": rib}


def generate_sample(
    sample_id: str,
    template: TemplateSpec,
    rng: random.Random,
    *,
    force_out_of_scope: bool = False,
) -> SyntheticSample:
    """Generate one exact-millimes synthetic invoice (1 to 3 pages) for a given template."""
    if force_out_of_scope:
        return _generate_out_of_scope_sample(sample_id, template, rng)

    if template.handwritten and rng.random() < 0.65:
        return _generate_handwritten_ttc_only_sample(sample_id, template, rng)

    # Pick supplier/customer
    if template.bilingual_ar and rng.random() < 0.7:
        sup_name, sup_addr = rng.choice(_SUPPLIERS_AR)
    else:
        sup_name, sup_addr = rng.choice(_SUPPLIERS_FR)
    cust_name, cust_addr = rng.choice(_CUSTOMERS_FR)

    is_suspended = rng.random() < 0.14
    supports_v3 = template.template_id in _V3_DISTRACTOR_TEMPLATES
    # ~22% of v3-capable invoices deliberately omit supplier MF while displaying RIB/R.C./Tel
    # so the VLM learns to output null instead of hallucinating a RIB, phone, or R.C. as MF.
    sup_mf = None if (supports_v3 and rng.random() < 0.22) else _generate_mf(rng)
    cust_mf = None if (supports_v3 and rng.random() < 0.25) else _generate_mf(rng)
    distractors = _generate_tunisian_distractors(rng)
    show_rc_beside_mf = supports_v3 and (sup_mf is not None) and (rng.random() < 0.45)

    year = rng.choice([2024, 2025, 2026])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    inv_date = _format_date(rng, year, month, day)
    prefix = rng.choice(["FA", "FACT", "FC", "F", "#FA"])
    inv_num = (
        f"{prefix}{rng.randint(100000, 999999)}"
        if prefix == "#FA"
        else f"{prefix}-{year}-{rng.randint(1, 9999):04d}"
    )

    # Decide page count (1 to 3 pages)
    if template.multipage_capable and rng.random() < 0.75:
        total_pages = rng.choice([2, 3])
        n_lines = rng.randint(10, 18) if total_pages == 2 else rng.randint(16, 24)
    else:
        total_pages = 1
        n_lines = rng.randint(2, 5) if template.handwritten else rng.randint(2, 7)

    item_pool = _ITEMS_AR + _ITEMS_FR if template.bilingual_ar else _ITEMS_FR

    calc_inputs: list[LineCalculationInput] = []
    schema_lines: list[InvoiceLine] = []
    # 45% high-value B2B invoices (> 1 000 DT up to ~25 000 DT) to heavily drill thousand separators
    high_value = (not template.handwritten) and (rng.random() < 0.45)

    for _ in range(n_lines):
        desc, default_fodec, default_tva = rng.choice(item_pool)
        qty = Decimal(rng.choice(["1", "2", "3", "4", "5", "10", "1.5", "2.5"]))
        # Unit prices in realistic Tunisian millimes (including fractional millimes like .250, .500, .750)
        pu_dinars = rng.randint(180, 2400) if high_value else rng.randint(12, 850)
        pu_sub = rng.choice([0, 0, 0, 250, 500, 750, 125, 350, 625])
        pu_millimes = pu_dinars * 1000 + pu_sub

        gross = int((qty * Decimal(pu_millimes)).to_integral_value())
        has_line_disc = (not template.handwritten) and (rng.random() < 0.2)
        disc_millimes = (gross // 20 // 100) * 100 if has_line_disc else 0  # ~5% rounded to 100m

        fodec_applicable = default_fodec and (not template.handwritten) and (rng.random() < 0.75)
        tva_rate = Decimal("0") if is_suspended else default_tva

        inp = LineCalculationInput(
            quantity=qty,
            unit_price_millimes=pu_millimes,
            discount_millimes=disc_millimes,
            fodec_applicable=fodec_applicable,
            tva_rate_pct=tva_rate,
        )
        calc_inputs.append(inp)
        use_4_dec_pu = (not template.handwritten) and (rng.random() < 0.15)
        pu_str = f"{format_millimes(pu_millimes)}0" if use_4_dec_pu else format_millimes(pu_millimes)
        schema_lines.append(
            InvoiceLine(
                description=desc,
                quantity=str(qty),
                unit_price_ht=pu_str,
                discount=format_millimes(disc_millimes),
                fodec_applicable=fodec_applicable,
                tva_rate=str(tva_rate),
                line_total_ht=format_millimes(inp.line_ht_millimes),
            )
        )

    raw_ht_brut = sum(inp.line_ht_millimes for inp in calc_inputs)
    has_global_disc = (not template.handwritten) and (rng.random() < 0.2)
    remise_globale = (raw_ht_brut // 50 // 100) * 100 if has_global_disc else 0

    # ~25% of printed invoices have 0.000 timbre (often hiding the Timbre row completely, like e-commerce/OXTEK)
    timbre_millimes = (
        rng.choice([1000, 1000, 1000, 1000, 600, 0, 0])
        if not is_suspended
        else rng.choice([1000, 1000, 0])
    )
    hide_timbre_row = supports_v3 and timbre_millimes == 0 and (rng.random() < 0.80)
    computed = compute_invoice_totals(
        calc_inputs,
        remise_globale_millimes=remise_globale,
        timbre_millimes=timbre_millimes,
    )

    breakdown = [
        TvaBreakdownItem(
            tva_rate=str(row.tva_rate_pct),
            base_ht=format_millimes(row.base_ht_millimes) or "0.000",
            tva_amount=format_millimes(row.tva_amount_millimes) or "0.000",
        )
        for row in computed.tva_breakdown
    ]
    totals = InvoiceTotals(
        total_ht_brut=format_millimes(computed.total_ht_brut),
        remise_globale=format_millimes(computed.remise_globale),
        total_ht_net=format_millimes(computed.total_ht_net),
        total_fodec=format_millimes(computed.total_fodec),
        total_tva=format_millimes(computed.total_tva),
        timbre_fiscal=format_millimes(computed.timbre_fiscal),
        total_ttc=format_millimes(computed.total_ttc),
    )
    suspension_ref = (
        f"Attestation N° {rng.randint(1000, 9999)}/{year} - BC Visé N° {rng.randint(100, 999)}"
        if is_suspended
        else None
    )

    full_doc = InvoiceTN(
        page_number=1,
        total_pages=total_pages,
        document_class=DocumentClass.FACTURE,
        currency="TND",
        is_handwritten=template.handwritten,
        is_out_of_scope=False,
        out_of_scope_reason=None,
        supplier=PartyInfo(name=sup_name, matricule_fiscal=sup_mf),
        customer=PartyInfo(name=cust_name, matricule_fiscal=cust_mf),
        invoice_number=inv_num,
        invoice_date=inv_date,
        lines=schema_lines,
        tva_breakdown=breakdown,
        totals=totals,
        tva_suspension_ref=suspension_ref,
    )

    # Split lines evenly across pages (intermediate pages carry null totals)
    per_page_models: list[InvoiceTN] = []
    chunk_size = max(1, (len(schema_lines) + total_pages - 1) // total_pages)
    for page_idx in range(total_pages):
        start = page_idx * chunk_size
        end = len(schema_lines) if page_idx == total_pages - 1 else (page_idx + 1) * chunk_size
        page_lines = schema_lines[start:end]
        is_last = page_idx == total_pages - 1
        per_page_models.append(
            InvoiceTN(
                page_number=page_idx + 1,
                total_pages=total_pages,
                document_class=DocumentClass.FACTURE,
                currency="TND",
                is_handwritten=template.handwritten,
                is_out_of_scope=False,
                out_of_scope_reason=None,
                supplier=full_doc.supplier,
                customer=full_doc.customer,
                invoice_number=inv_num,
                invoice_date=inv_date,
                lines=page_lines,
                tva_breakdown=breakdown if is_last else [],
                totals=totals if is_last else InvoiceTotals(),
                tva_suspension_ref=suspension_ref if is_last else None,
            )
        )

    if template.bilingual_ar:
        title = "فاتورة / FACTURE"
    else:
        title = rng.choice(["FACTURE", "FACTURE", "FACTURE", "BL/Facture", "B.L / FACTURE"])

    bl_reference = (
        f"BL N° BL{rng.randint(100000, 999999)} DU {inv_date}"
        if (not template.handwritten and rng.random() < 0.30)
        else None
    )
    line_disc_sum = sum(inp.discount_millimes for inp in calc_inputs)
    # 25% of invoices with line discounts display the already-deducted discount recap in footer
    # (like "Les Pépinières": Total HT = already net, Remise = recap, Net à payer = total_ttc)
    discount_already_deducted = (
        line_disc_sum > 0 and remise_globale == 0 and (not template.handwritten) and rng.random() < 0.30
    )
    visual_pages = [p.model_dump() for p in per_page_models]
    if discount_already_deducted and visual_pages:
        visual_pages[-1]["totals"]["remise_globale"] = format_millimes(line_disc_sum)

    # Apply realistic Tunisian visual number formatting (spaces + commas + optional DT suffix)
    # ONLY to HTML rendering while ground-truth JSON stays exact canonical "3618.719".
    money_style = rng.choices(
        ["space_comma", "space_dot", "comma", "dot"],
        weights=[50, 20, 15, 15],
        k=1,
    )[0]
    total_suffix = rng.choices(["", " DT", " TND"], weights=[65, 25, 10], k=1)[0]
    for vp in visual_pages:
        _format_visual_page_amounts(vp, money_style, total_suffix)

    ttc_before_timbre = _format_visual_money(
        format_millimes(computed.total_ttc - computed.timbre_fiscal),
        money_style,
        suffix=total_suffix,
    )
    fodec_base_imposable = (
        _format_visual_money(
            format_millimes(computed.total_ht_net + computed.total_fodec),
            money_style,
            suffix=total_suffix,
        )
        if computed.total_fodec > 0
        else None
    )
    show_tva_total_row = supports_v3 and len(computed.tva_breakdown) > 1 and (rng.random() < 0.60)
    tva_total_base = (
        _format_visual_money(
            format_millimes(sum(r.base_ht_millimes for r in computed.tva_breakdown)),
            money_style,
        )
        if show_tva_total_row
        else None
    )
    tva_total_amount = (
        _format_visual_money(
            format_millimes(sum(r.tva_amount_millimes for r in computed.tva_breakdown)),
            money_style,
        )
        if show_tva_total_row
        else None
    )
    ctx = {
        "title": title,
        "currency_label": "DT",
        "supplier_address": sup_addr,
        "customer_address": cust_addr,
        "pages": visual_pages,
        "doc": visual_pages[-1] if visual_pages else full_doc.model_dump(),
        "is_bilingual": template.bilingual_ar,
        "is_handwritten": template.handwritten,
        "is_ttc_only": False,
        "blank_total_box": False,
        "discount_already_deducted": discount_already_deducted,
        "bl_reference": bl_reference,
        "total_ttc_before_timbre": ttc_before_timbre,
        "hide_timbre_row": hide_timbre_row,
        "show_rc_beside_mf": show_rc_beside_mf,
        "fodec_base_imposable": fodec_base_imposable,
        "tva_total_base": tva_total_base,
        "tva_total_amount": tva_total_amount,
        **distractors,
    }

    return SyntheticSample(
        sample_id=sample_id,
        split=template.split,
        stratum=template.stratum,
        template=template,
        pages=tuple(per_page_models),
        document=full_doc,
        render_context=ctx,
    )


def generate_split_samples(
    split: SplitName,
    count: int,
    *,
    seed: int = 42,
    out_of_scope_ratio: float = 0.08,
) -> list[SyntheticSample]:
    """Generate `count` samples strictly using templates belonging to `split`."""
    verify_no_template_leakage()
    templates = [t for t in TEMPLATE_REGISTRY if t.split == split]
    if not templates:
        raise ValueError(f"No templates registered for split={split!r}")

    rng = random.Random(seed)
    samples: list[SyntheticSample] = []
    for idx in range(count):
        template = templates[idx % len(templates)]
        force_oos = (not template.handwritten) and (rng.random() < out_of_scope_ratio)
        sample_id = f"{split}_{idx:05d}"
        samples.append(
            generate_sample(sample_id, template, rng, force_out_of_scope=force_oos)
        )
    return samples
