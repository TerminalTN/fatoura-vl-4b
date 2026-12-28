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

SYSTEM_PROMPT = """Tu es un extracteur visuel strict de factures tunisiennes (FR, bilingue FR/AR, manuscrit, opérateurs télécoms et services publics).
Règles absolues :
1. Réponds UNIQUEMENT par un objet JSON valide conforme au schéma InvoiceTN exact ci-dessous, dans l'ordre des clés indiqué (`totals` puis `tva_breakdown` avant `lines`), sans texte autour ni clé supplémentaire.
2. Recopie STRICTEMENT ce qui est visible sur l'image. Ne calcule JAMAIS de totaux, ne corrige JAMAIS une erreur imprimée, et n'utilise null QUE si l'information est réellement absente, masquée ou physiquement illisible (n'invente jamais de chiffres ni de lignes).
3. Tous les montants doivent être des chaînes JSON entre guillemets à trois décimales exactes en millimes TND (JAMAIS de nombre JSON brut ni de flottant, séparateur point, signe négatif autorisé pour un report/avance dans `previous_balance`), ou null si absents sur cette page. Si la facture affiche un sous-total TTC avant timbre/redevances/report puis un "NET À PAYER" final, renseigne `totals.total_ttc` avec le montant final net à payer.
4. Champs de `totals` : renseigne `other_taxes` pour les taxes/redevances sectorielles distinctes de la TVA, du FODEC et du timbre facture (redevance télécom, ONAS, CL/RTT/FTE), et `previous_balance` pour les reports, avances ou avoirs antérieurs (positifs ou négatifs).
5. Pages récapitulatives : si la page ne comporte pas de lignes d'articles détaillées, laisse `lines: []`. S'il n'y a pas de tableau de ventilation TVA imprimé, laisse `tva_breakdown: []`. N'invente jamais d'entrée fantôme.
6. Hors périmètre (`OUT_OF_SCOPE`) : si le document n'est pas une facture définitive en TND (document intitulé AVOIR / FACTURE D'AVOIR, Devis ou Pro Forma, Bon de Livraison seul, ticket thermique, devise étrangère EUR/USD, taxe sectorielle non supportée, >3 pages), renseigne `document_class`, `currency`, `is_out_of_scope=true`, `out_of_scope_reason`, et laisse `totals` à null, `tva_breakdown: []` et `lines: []`. Attention : une facture intitulée FACTURE contenant une simple ligne d'avance/report négative reste bien une `FACTURE` (`is_out_of_scope=false`), et un document "BL/Facture" arrêté définitivement est bien une `FACTURE`.

Schéma JSON exact attendu (tous les champs `<string>` et `<decimal_3dp>` sont obligatoirement entre guillemets ou `null`) :
{
  "page_number": <int>,
  "total_pages": <int>,
  "document_class": "FACTURE" | "AVOIR" | "DEVIS" | "BON_LIVRAISON" | "TICKET" | "AUTRE",
  "currency": "TND",
  "is_handwritten": <bool>,
  "is_out_of_scope": <bool>,
  "out_of_scope_reason": "NON_INVOICE_DOCUMENT" | "NON_TND_CURRENCY" | "PAGE_LIMIT_EXCEEDED" | "UNSUPPORTED_TAX" | null,
  "supplier": {"name": "<string>" | null, "matricule_fiscal": "<string>" | null},
  "customer": {"name": "<string>" | null, "matricule_fiscal": "<string>" | null},
  "invoice_number": "<string>" | null,
  "invoice_date": "<string>" | null,
  "totals": {
    "total_ht_brut": "<decimal_3dp>" | null,
    "remise_globale": "<decimal_3dp>" | null,
    "total_ht_net": "<decimal_3dp>" | null,
    "total_fodec": "<decimal_3dp>" | null,
    "total_tva": "<decimal_3dp>" | null,
    "timbre_fiscal": "<decimal_3dp>" | null,
    "other_taxes": "<decimal_3dp>" | null,
    "previous_balance": "<decimal_3dp>" | null,
    "total_ttc": "<decimal_3dp>" | null
  },
  "tva_breakdown": [{"tva_rate": "<string>", "base_ht": "<decimal_3dp>", "tva_amount": "<decimal_3dp>"}],
  "lines": [{"description": "<string>", "quantity": "<string>" | null, "unit_price_ht": "<decimal_3dp>" | null, "discount": "<decimal_3dp>" | null, "fodec_applicable": <bool>, "tva_rate": "<string>" | null, "line_total_ht": "<decimal_3dp>" | null}],
  "tva_suspension_ref": "<string>" | null
}"""

USER_PROMPT_TEMPLATE = (
    "Extrais en JSON InvoiceTN les champs imprimés/écrits sur cette page "
    "(page {page_number}/{total_pages}) de la facture tunisienne."
)

USER_PROMPT_FAST_TEMPLATE = (
    "MODE: RAPIDE (sans détail des lignes). "
    "Extrais en JSON InvoiceTN les en-têtes, `totals` et `tva_breakdown` sur cette page "
    "(page {page_number}/{total_pages}) de la facture tunisienne, "
    'et laisse strictement `"lines": []` sans extraire le détail des articles.'
)

USER_PROMPT_SELF_CASCADE_TEMPLATE = (
    "MODE: SELF_CORRECTION (Pass 2{mode_suffix}). "
    "Page {page_number}/{total_pages} de la facture tunisienne.\n"
    "Ta première extraction contient des anomalies détectées par le contrôle fiscal :\n"
    "{diagnostics}\n\n"
    "Brouillon Pass 1 :\n"
    "{draft_json}\n\n"
    "Indice OCR brut (peut contenir des erreurs — l'image fait toujours foi) :\n"
    "{ocr_text}\n\n"
    "Relis attentivement l'image à l'aide de ces indices et renvoie le JSON InvoiceTN exact "
    "sans jamais inventer ni recalculer un montant absent ou différent de l'image."
    "{fast_instruction}"
)


def build_user_prompt(
    *,
    page_number: int = 1,
    total_pages: int = 1,
    extract_lines: bool = True,
) -> str:
    """Build standard or fast-mode Pass 1 user prompt."""
    tpl = USER_PROMPT_TEMPLATE if extract_lines else USER_PROMPT_FAST_TEMPLATE
    return tpl.format(page_number=page_number, total_pages=total_pages)


def _clip_head_tail(text: str, max_chars: int = 2200) -> str:
    """Keep both document header (60%) and footer (40%) when clipping long OCR text."""
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) <= max_chars:
        return cleaned
    sep = "\n[...]\n"
    budget = max(0, max_chars - len(sep))
    head_len = int(budget * 0.60)
    tail_len = budget - head_len
    return f"{cleaned[:head_len].rstrip()}{sep}{cleaned[-tail_len:].lstrip()}"


def _compact_draft_json(
    draft_json: str,
    *,
    extract_lines: bool = True,
    max_chars: int = 1800,
) -> str:
    """Compact Pass 1 draft JSON so headers, totals, and tva_breakdown are never truncated away."""
    raw = (draft_json or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw[:max_chars]

    if isinstance(parsed, dict):
        has_lines = isinstance(parsed.get("lines"), list) and len(parsed["lines"]) > 0
        if has_lines and (not extract_lines or len(raw) > max_chars):
            parsed = {**parsed, "lines": []}
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))[:max_chars]
        if len(raw) > max_chars:
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))[:max_chars]
        return raw
    return raw[:max_chars]


def build_self_cascade_prompt(
    *,
    draft_json: str,
    diagnostics: list[str] | str,
    ocr_text: str,
    page_number: int = 1,
    total_pages: int = 1,
    extract_lines: bool = True,
) -> str:
    """Build Pass 2 Self-Cascade prompt combining draft JSON, Harness diagnostics, and OCR hint."""
    if isinstance(diagnostics, str):
        diag_block = diagnostics.strip() or "- ANOMALIE_GENERALE"
    else:
        diag_block = "\n".join(f"- {d}" for d in diagnostics if d.strip()) or "- ANOMALIE_GENERALE"
    ocr_clipped = _clip_head_tail(ocr_text, max_chars=2200) or "(aucun texte OCR disponible)"
    draft_compacted = _compact_draft_json(draft_json, extract_lines=extract_lines, max_chars=1800)
    mode_suffix = "" if extract_lines else " — RAPIDE sans lines"
    fast_instruction = (
        ""
        if extract_lines
        else ' Mode rapide : laisse strictement `"lines": []`.'
    )
    return USER_PROMPT_SELF_CASCADE_TEMPLATE.format(
        mode_suffix=mode_suffix,
        page_number=page_number,
        total_pages=total_pages,
        diagnostics=diag_block,
        draft_json=draft_compacted,
        ocr_text=ocr_clipped,
        fast_instruction=fast_instruction,
    )

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", flags=re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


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
    """Extract a JSON object string from raw VLM output (handling think tags & markdown fences)."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    stripped = cleaned.strip()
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
        max_tokens: int = 3072,
        use_json_schema: bool = True,
        reasoning_effort: str | None = "none",
        image_first: bool = True,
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
        extract_lines: bool = True,
        user_text_override: str | None = None,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(image_png).decode("ascii")
        text_part = {
            "type": "text",
            "text": (
                user_text_override
                if user_text_override is not None
                else build_user_prompt(
                    page_number=page_number,
                    total_pages=total_pages,
                    extract_lines=extract_lines,
                )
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
        extract_lines: bool = True,
    ) -> ExtractionResult:
        """Send one normalized PNG page to the VLM and validate against InvoiceTN."""
        payload = self._build_payload(
            image_png,
            page_number=page_number,
            total_pages=total_pages,
            extract_lines=extract_lines,
        )
        return self._execute_payload(payload)

    def extract_page_self_cascade(
        self,
        image_png: bytes,
        *,
        draft_json: str,
        diagnostics: list[str] | str,
        ocr_text: str,
        page_number: int = 1,
        total_pages: int = 1,
        extract_lines: bool = True,
    ) -> ExtractionResult:
        """Run Pass 2 Self-Cascade extraction on one page using Harness diagnostics + OCR hint."""
        prompt = build_self_cascade_prompt(
            draft_json=draft_json,
            diagnostics=diagnostics,
            ocr_text=ocr_text,
            page_number=page_number,
            total_pages=total_pages,
            extract_lines=extract_lines,
        )
        payload = self._build_payload(
            image_png,
            page_number=page_number,
            total_pages=total_pages,
            extract_lines=extract_lines,
            user_text_override=prompt,
        )
        return self._execute_payload(payload)

    def _execute_payload(self, payload: dict[str, Any]) -> ExtractionResult:
        t0 = time.perf_counter()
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
