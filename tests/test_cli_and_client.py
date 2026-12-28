"""Integration tests for VLMClient and CLI ingest/query."""

import json
from pathlib import Path

import httpx
from click.testing import CliRunner
from PIL import Image

from invoice_tn.cli import ingest_directory, main as cli_main
from invoice_tn.db import InvoiceDB
from invoice_tn.preprocess import load_document_pages
from invoice_tn.schema import DocumentClass, InvoiceLine, InvoiceTN, InvoiceTotals, PartyInfo, TvaBreakdownItem
from invoice_tn.vlm_client import SYSTEM_PROMPT, VLMClient, build_self_cascade_prompt, extract_json_payload


def _make_mock_transport(response_content: str, *, fail_first_400: bool = False) -> httpx.MockTransport:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if fail_first_400 and calls["count"] == 1:
            return httpx.Response(400, json={"error": "json_schema unsupported"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": response_content}}]},
        )

    return httpx.MockTransport(handler)


def test_vlm_client_extracts_fenced_json_and_handles_400_fallback() -> None:
    inv = InvoiceTN(
        supplier=PartyInfo(name="STE TEST", matricule_fiscal="1234567/X/A/M/000"),
        invoice_number="FA-2026-99",
        invoice_date="20/04/2026",
        tva_breakdown=[TvaBreakdownItem(tva_rate="19", base_ht="100.000", tva_amount="19.000")],
        totals=InvoiceTotals(
            total_ht_net="100.000",
            total_fodec="0.000",
            total_tva="19.000",
            timbre_fiscal="1.000",
            total_ttc="120.000",
        ),
    )
    fenced = f"```json\n{inv.model_dump_json()}\n```"
    transport = _make_mock_transport(fenced, fail_first_400=True)

    with VLMClient(transport=transport) as client:
        res = client.extract_page(b"fake-png-bytes", page_number=1, total_pages=1)

    assert res.is_valid is True
    assert res.parsed is not None
    assert res.parsed.invoice_number == "FA-2026-99"
    assert res.parsed.totals.total_ttc == "120.000"


def test_vlm_client_image_first_ordering_and_clean_prompt() -> None:
    # Default v0.2 order is aligned to [image_url, text]
    with VLMClient() as c_default:
        p_default = c_default._build_payload(b"png", page_number=1, total_pages=1)
        assert [part["type"] for part in p_default["messages"][1]["content"]] == ["image_url", "text"]

    with VLMClient(image_first=False) as c_txt:
        p_txt = c_txt._build_payload(b"png", page_number=1, total_pages=1)
        assert [part["type"] for part in p_txt["messages"][1]["content"]] == ["text", "image_url"]

    # Clean v0.2 SYSTEM_PROMPT: no concrete numeric anchors, quoted decimal placeholders, totals before lines
    assert "1191.000" not in SYSTEM_PROMPT
    assert '"tva_rate": "19"' not in SYSTEM_PROMPT
    assert '"base_ht": "0.000"' not in SYSTEM_PROMPT
    assert '"<decimal_3dp>"' in SYSTEM_PROMPT
    assert ": <decimal_3dp" not in SYSTEM_PROMPT
    assert SYSTEM_PROMPT.index('"totals"') < SYSTEM_PROMPT.index('"tva_breakdown"') < SYSTEM_PROMPT.index('"lines"')

    # extract_json_payload strips <think> blocks and orphan </think> prefixes cleanly
    assert extract_json_payload('<think>let me check {bad}</think>\n```json\n{"a": "1"}\n```') == '{"a": "1"}'
    assert extract_json_payload('reasoning {draft}\n</think>\n{"a": "2"}') == '{"a": "2"}'


def test_preprocess_max_side_resize(tmp_path: Path) -> None:
    import io

    img_path = tmp_path / "large.png"
    Image.new("RGB", (2000, 1000), color=(255, 255, 255)).save(img_path)
    doc = load_document_pages(img_path, deskew=False, max_side=1280)
    with Image.open(io.BytesIO(doc.pages_png[0])) as out_img:
        assert out_img.size == (1280, 640)

    doc_raw = load_document_pages(img_path, deskew=False, max_side=None)
    with Image.open(io.BytesIO(doc_raw.pages_png[0])) as raw_img:
        assert raw_img.size == (2000, 1000)


def test_cli_ingest_and_query_end_to_end(tmp_path: Path) -> None:
    img_dir = tmp_path / "invoices"
    img_dir.mkdir()
    img_path = img_dir / "facture_01.png"
    Image.new("RGB", (300, 400), color=(255, 255, 255)).save(img_path)

    inv = InvoiceTN(
        supplier=PartyInfo(name="STE TEST CLI", matricule_fiscal="1234567/X/A/M/000"),
        invoice_number="FA-CLI-01",
        invoice_date="15/05/2026",
        tva_breakdown=[TvaBreakdownItem(tva_rate="19", base_ht="500.000", tva_amount="95.000")],
        totals=InvoiceTotals(
            total_ht_brut="500.000",
            remise_globale="0.000",
            total_ht_net="500.000",
            total_fodec="0.000",
            total_tva="95.000",
            timbre_fiscal="1.000",
            total_ttc="596.000",
        ),
    )
    db_path = tmp_path / "test_invoices.duckdb"
    transport = _make_mock_transport(inv.model_dump_json())

    with VLMClient(transport=transport) as client:
        summary = ingest_directory(
            img_dir,
            model_version="qlora-q8_0",
            db_path=db_path,
            vlm_client=client,
            deskew=False,
        )
    assert summary.total_files == 1
    assert summary.ingested == 1
    assert summary.failed == 0

    # Verify idempotency via CLI query
    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        ["query", "by-supplier-month", "--model-version", "qlora-q8_0", "--db", str(db_path), "--format", "json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert len(data) == 1
    assert data[0]["sum_ttc"] == "596.000"

    with InvoiceDB(db_path) as db:
        assert db.query_anomalies("qlora-q8_0") == []


def test_cli_ingest_fast_mode_sends_fast_prompt(tmp_path: Path) -> None:
    img_dir = tmp_path / "fast_invoices"
    img_dir.mkdir()
    Image.new("RGB", (200, 280), color="white").save(img_dir / "facture_fast.png")
    db_path = tmp_path / "fast.duckdb"
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        inv = InvoiceTN(
            supplier=PartyInfo(name="STE RAPIDE", matricule_fiscal="1234567/B/A/M/000"),
            invoice_date="20/02/2026",
            totals=InvoiceTotals(total_ht_net="500.000", total_tva="95.000", timbre_fiscal="1.000", total_ttc="596.000"),
            lines=[],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": inv.model_dump_json()}}]})

    with VLMClient(transport=httpx.MockTransport(handler)) as client:
        summary = ingest_directory(
            img_dir,
            model_version="fatoura-vl-4b-v0.4-q4_k_m",
            db_path=db_path,
            vlm_client=client,
            deskew=False,
            extract_lines=False,
        )
    assert summary.ingested == 1
    assert summary.failed == 0
    assert len(captured) == 1
    assert "MODE: RAPIDE" in captured[0]["messages"][1]["content"][1]["text"]

    runner = CliRunner()
    res_help = runner.invoke(cli_main, ["ingest", "--help"])
    assert res_help.exit_code == 0
    assert "--fast" in res_help.output


def test_fast_mode_and_self_cascade_payloads() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        inv = InvoiceTN(
            document_class=DocumentClass.FACTURE,
            totals=InvoiceTotals(total_ht_net="100.000", total_tva="19.000", timbre_fiscal="1.000", total_ttc="120.000"),
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": inv.model_dump_json()}}]})

    with VLMClient(transport=httpx.MockTransport(handler)) as client:
        assert client.max_tokens == 3072
        res_fast = client.extract_page(b"\x89PNG\r\n\x1a\n", page_number=1, total_pages=1, extract_lines=False)
        assert res_fast.is_valid is True
        res_p2 = client.extract_page_self_cascade(
            b"\x89PNG\r\n\x1a\n",
            draft_json='{"totals": {"total_ttc": "119.000"}}',
            diagnostics=["ARITH_MISMATCH: écart 1000m"],
            ocr_text="TOTAL HT 100.000\nTIMBRE 1.000\nNET A PAYER 120.000",
            extract_lines=False,
        )
        assert res_p2.is_valid is True

    assert len(captured) == 2
    fast_text = captured[0]["messages"][1]["content"][1]["text"]
    assert "MODE: RAPIDE" in fast_text
    assert '"lines": []' in fast_text
    p2_text = captured[1]["messages"][1]["content"][1]["text"]
    assert "MODE: SELF_CORRECTION" in p2_text
    assert "ARITH_MISMATCH" in p2_text
    assert "l'image fait toujours foi" in p2_text


def test_self_cascade_prompt_compacts_dense_draft_and_preserves_footer_ocr() -> None:
    dense_lines = [
        InvoiceLine(
            description=f"ARTICLE EXEMPLE REF-{i:03d} DESIGNATION STANDARD",
            quantity="2.000",
            unit_price_ht="50.000",
            discount="0.000",
            fodec_applicable=False,
            tva_rate="19%",
            line_total_ht="100.000",
        )
        for i in range(45)
    ]
    dense_inv = InvoiceTN(
        supplier=PartyInfo(name="STE EXEMPLE SARL", matricule_fiscal="1234567/B/A/M/000"),
        invoice_number="FA-2026-0001",
        invoice_date="15/01/2026",
        totals=InvoiceTotals(total_ht_net="4500.000", total_tva="855.000", timbre_fiscal="1.000", total_ttc="5356.000"),
        lines=dense_lines,
    )
    long_ocr = (
        "STE EXEMPLE SARL\nFACTURE N° FA-2026-0001\n"
        + ("LIGNE ARTICLE 100.000 DT\n" * 120)
        + "PIED DE PAGE MF: 1234567/B/A/M/000 TUNIS\n"
    )
    prompt = build_self_cascade_prompt(
        draft_json=dense_inv.model_dump_json(),
        diagnostics=["MF_MISSING: vérifie le pied de page"],
        ocr_text=long_ocr,
        page_number=1,
        total_pages=1,
        extract_lines=True,
    )
    assert '"total_ttc":"5356.000"' in prompt
    assert '"lines":[]' in prompt
    assert "STE EXEMPLE SARL" in prompt
    assert "1234567/B/A/M/000" in prompt
    assert "[...]" in prompt
    assert len(prompt) < 4800
