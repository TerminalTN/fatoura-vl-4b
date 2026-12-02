"""OpenAI-compatible VLM client for pure Tunisian invoice extraction.

Works identically with local `llama-server` (GGUF + mmproj) and `vLLM` (Safetensors).
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from invoice_tn.schema import InvoiceTN

SYSTEM_PROMPT = """Tu es un extracteur visuel strict de factures tunisiennes (FR, bilingue FR/AR, manuscrit).
Règles absolues :
1. Réponds UNIQUEMENT par un objet JSON valide conforme au schéma InvoiceTN exact ci-dessous, sans texte autour ni clé supplémentaire.
2. Recopie STRICTEMENT ce qui est visible sur l'image. Remplis TOUS les champs visibles (supplier.name, supplier.matricule_fiscal, customer, invoice_number, invoice_date, lines, tva_breakdown, totals). Ne calcule JAMAIS de totaux, ne corrige JAMAIS une erreur imprimée, et n'utilise null QUE si l'information est réellement absente, masquée ou physiquement illisible (n'invente jamais de chiffres).
3. Tous les montants doivent être des chaînes décimales exactes à 3 décimales (millimes TND, ex. "1191.000") ou null si absents sur cette page. Si la facture affiche un "Total TTC" avant timbre puis un "NET À PAYER" après timbre fiscal, renseigne totals.total_ttc avec le montant final timbre inclus ("NET À PAYER").
4. Si le document n'est pas une facture d'achat définitive en TND (Avoir/montants négatifs, Devis ou Facture Pro Forma, Bon de Livraison seul, ticket thermique, devise étrangère EUR/USD, taxe sectorielle non supportée, >3 pages), renseigne document_class, currency, is_out_of_scope=true et out_of_scope_reason, et laisse lines=[], tva_breakdown=[] et tous les champs de totals à null pour rejeter immédiatement sans extraire les lignes. Note : un document intitulé "BL/Facture" portant un total définitif arrêté est bien une FACTURE.

Schéma JSON exact attendu :
{
  "page_number": 1,
  "total_pages": 1,
  "document_class": "FACTURE|AVOIR|DEVIS|BON_LIVRAISON|TICKET|AUTRE",
  "currency": "TND",
  "is_handwritten": false,
  "is_out_of_scope": false,
  "out_of_scope_reason": null,
  "supplier": {"name": null, "matricule_fiscal": null},
  "customer": {"name": null, "matricule_fiscal": null},
  "invoice_number": null,
  "invoice_date": null,
  "lines": [{"description": "", "quantity": null, "unit_price_ht": null, "discount": null, "fodec_applicable": false, "tva_rate": null, "line_total_ht": null}],
  "tva_breakdown": [{"tva_rate": "19", "base_ht": "0.000", "tva_amount": "0.000"}],
  "totals": {"total_ht_brut": null, "remise_globale": null, "total_ht_net": null, "total_fodec": null, "total_tva": null, "timbre_fiscal": null, "total_ttc": null},
  "tva_suspension_ref": null
}"""

USER_PROMPT_TEMPLATE = (
    "Extrais en JSON InvoiceTN les champs imprimés/écrits sur cette page "
    "(page {page_number}/{total_pages}) de la facture tunisienne."
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ExtractionResult:
    raw_text: str
    raw_json_str: str
    parsed: InvoiceTN | None
    parse_error: str | None
    latency_ms: float

    @property
    def is_valid(self) -> bool:
        return self.parsed is not None and self.parse_error is None


def extract_json_payload(text: str) -> str:
    """Extract a JSON object string from raw VLM output (handling optional markdown fences)."""
    stripped = text.strip()
    m = _JSON_FENCE_RE.search(stripped)
    if m:
        return m.group(1).strip()

    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last != -1 and last > first:
        return stripped[first : last + 1]
    return stripped


class VLMClient:
    """HTTP client talking to any OpenAI-compatible VLM endpoint (llama-server / vLLM)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8080/v1",
        model: str = "qwen3-vl-4b",
        api_key: str = "not-needed",
        timeout_s: float = 180.0,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        use_json_schema: bool = True,
        reasoning_effort: str | None = "none",
        image_first: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_json_schema = use_json_schema
        self.reasoning_effort = reasoning_effort
        self.image_first = image_first
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> VLMClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _build_payload(
        self,
        image_png: bytes,
        *,
        page_number: int,
        total_pages: int,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(image_png).decode("ascii")
        text_part = {
            "type": "text",
            "text": USER_PROMPT_TEMPLATE.format(
                page_number=page_number,
                total_pages=total_pages,
            ),
        }
        image_part = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        }
        user_content = [image_part, text_part] if self.image_first else [text_part, image_part]
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "InvoiceTN",
                    "strict": True,
                    "schema": InvoiceTN.model_json_schema(),
                },
            }
        return payload

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post("/chat/completions", json=payload)
        if response.status_code == 400 and ("response_format" in payload or "reasoning_effort" in payload):
            # Graceful fallback if server doesn't support strict json_schema or reasoning_effort
            fallback = dict(payload)
            fallback.pop("response_format", None)
            fallback.pop("reasoning_effort", None)
            response = self._client.post("/chat/completions", json=fallback)
        response.raise_for_status()
        return response.json()

    def extract_page(
        self,
        image_png: bytes,
        *,
        page_number: int = 1,
        total_pages: int = 1,
    ) -> ExtractionResult:
        """Send one normalized PNG page to the VLM and validate against InvoiceTN."""
        t0 = time.perf_counter()
        payload = self._build_payload(
            image_png,
            page_number=page_number,
            total_pages=total_pages,
        )
        body = self._post_chat(payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = body["choices"][0]["message"]["content"]
        if isinstance(raw_text, list):
            # Some multimodal OpenAI servers return content parts
            raw_text = "".join(
                part.get("text", "") for part in raw_text if isinstance(part, dict)
            )
        raw_json_str = extract_json_payload(raw_text)

        try:
            data = json.loads(raw_json_str)
            parsed = InvoiceTN.model_validate(data)
            return ExtractionResult(
                raw_text=raw_text,
                raw_json_str=raw_json_str,
                parsed=parsed,
                parse_error=None,
                latency_ms=latency_ms,
            )
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            # Preserve valid JSON representation even on validation failure
            safe_raw_json = raw_json_str
            try:
                json.loads(safe_raw_json)
            except json.JSONDecodeError:
                safe_raw_json = json.dumps({"raw_text": raw_text, "error": str(exc)})
            return ExtractionResult(
                raw_text=raw_text,
                raw_json_str=safe_raw_json,
                parsed=None,
                parse_error=str(exc),
                latency_ms=latency_ms,
            )
