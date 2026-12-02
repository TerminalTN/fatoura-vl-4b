---
license: apache-2.0
base_model: Qwen/Qwen3-VL-4B-Instruct
tags:
  - vision-language-model
  - document-extraction
  - invoice-extraction
  - tunisia
  - french
  - arabic
  - qlora
  - gguf
  - unsloth
language:
  - fr
  - ar
pipeline_tag: image-text-to-text
---

# `Fatoura-VL-4B v0.1` — Tunisian Invoice JSON Extractor (`InvoiceTN`)

> **Research Preview (`v0.1`) — Synthetic-only QLoRA Baseline. Not production-ready without human review.**

`Fatoura-VL-4B v0.1` is a QLoRA fine-tune (vision encoder + multimodal projector + LLM) of **`Qwen/Qwen3-VL-4B-Instruct`** trained exclusively on degraded synthetic Tunisian invoices (TND in exact millimes, French / bilingual FR-AR RTL / handwritten pads, FODEC 1% → TVA cascade, Timbre Fiscal, and `OUT_OF_SCOPE` rejection) to output a strict Pydantic JSON schema (`InvoiceTN`).

## Artifacts

| File | Format | Size | SHA-256 (prefix) | Recommendation |
|---|---|---:|---|---|
| `fatoura-vl-4b-v0.1-Q8_0.gguf` | GGUF `Q8_0` | 4 082.1 MB | `202791a311ff0311` | **Recommended default** (virtually lossless vs `F16`) |
| `fatoura-vl-4b-v0.1-Q4_K_M.gguf` | GGUF `Q4_K_M` | 2 381.6 MB | `a375e0ba04322cb5` | Compact / CPU-constrained fallback |
| `fatoura-vl-4b-v0.1-mmproj-f16.gguf` | Vision projector `F16` | 797.4 MB | `2310a30e6f7b24ea` | **Required** alongside any GGUF file |

## Quick Usage (`llama.cpp`)

```bash
llama-server \
  -m fatoura-vl-4b-v0.1-Q8_0.gguf \
  --mmproj fatoura-vl-4b-v0.1-mmproj-f16.gguf \
  --port 8080 --jinja -c 8192
```

- Always use **`-c 8192`** (or higher) so high-resolution A4 invoice images + up to `2048` output tokens fit comfortably.
- Use `temperature=0.0` and pure extraction (validate arithmetic externally in exact integer millimes, never `float`).

## Evaluation Summary

> **Methodological disclosures:**
> - **Training data:** 100% synthetic (16 HTML/CSS templates rendered via Playwright Chromium + visual degradations, strict template-level split). Zero real or private invoices were used in training.
> - **Real evaluation set (`N = 43`, `in_scope = 38`, `OOS = 5`):** served as a real-world diagnostic/validation set between `v2` and `v3`; it is **not** an unseen blind test.
> - **Google Flow stress-test (`N = 36`, `in_scope = 20`, `OOS = 16`):** AI-generated photorealistic invoices (`1024×576`, lower resolution than 200–300 DPI scans on small text).

### 1. Real Tunisian Invoices (`N = 43`, `in_scope = 38`, `OOS = 5`)

| Runtime / Model | JSON Valid (`k/43`) | Doc Exact Match (`k/38`, 95% CI) | Arith. OK ±5m | Critical Silent (Wrong TTC) | Detail Silent | OOS F1 | `supplier_mf` | `total_ttc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HF/Unsloth `base` (NF4, 1024 tok) | 30/43 (69.8%) | 1/38 (2.6%, `[0–13%]`) | 7/38 (18.4%) | 0/38 (0.0%) | 2/38 (5.3%) | 0.0% | 26.3% | 44.7% |
| HF/Unsloth `v3` (NF4, 1024 tok) | 38/43 (88.4%) | 8/38 (21.1%, `[11–36%]`) | 12/38 (31.6%) | 1/38 (2.6%) | 1/38 (2.6%) | 80.0% | 60.5% | 68.4% |
| `llama.cpp` `F16` (2048 tok) | 40/43 (93.0%) | 7/38 (18.4%, `[9–33%]`) | 15/38 (39.5%) | 3/38 (7.9%) | 1/38 (2.6%) | 80.0% | 52.6% | 71.1% |
| **`llama.cpp` `Q8_0` (2048 tok)** | **40/43 (93.0%)** | **7/38 (18.4%, `[9–33%]`)** | **14/38 (36.8%)** | **3/38 (7.9%)** | **1/38 (2.6%)** | **80.0%** | **52.6%** | **68.4%** |
| `llama.cpp` `Q4_K_M` (2048 tok) | 39/43 (90.7%) | 6/38 (15.8%, `[7–30%]`) | 12/38 (31.6%) | 2/38 (5.3%) | 1/38 (2.6%) | 66.7% | 47.4% | 65.8% |

### 2. Google Flow Photorealistic Stress-Test (`N = 36`, `in_scope = 20`, `OOS = 16`)

| Runtime / Model | JSON Valid (`k/36`) | Doc Exact Match (`k/20`, 95% CI) | Arith. OK ±5m | Critical Silent (Wrong TTC) | Detail Silent | OOS F1 | `supplier_mf` | `total_ttc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HF/Unsloth `base` | 23/36 (63.9%) | 0/20 (0.0%, `[0–16%]`) | 3/20 (15.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 22.2% | 25.0% | 60.0% |
| HF/Unsloth `v3` | 36/36 (100.0%) | 7/20 (35.0%, `[18–57%]`) | 11/20 (55.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 100.0% | 60.0% | 100.0% |
| `llama.cpp` `F16` | 36/36 (100.0%) | 7/20 (35.0%, `[18–57%]`) | 12/20 (60.0%) | 0/20 (0.0%) | 4/20 (20.0%) | 100.0% | 70.0% | 95.0% |
| **`llama.cpp` `Q8_0`** | **36/36 (100.0%)** | **6/20 (30.0%, `[15–52%]`)** | **12/20 (60.0%)** | **0/20 (0.0%)** | **4/20 (20.0%)** | **100.0%** | **65.0%** | **95.0%** |
| `llama.cpp` `Q4_K_M` | 36/36 (100.0%) | 4/20 (20.0%, `[8–42%]`) | 9/20 (45.0%) | 0/20 (0.0%) | 1/20 (5.0%) | 100.0% | 55.0% | 100.0% |

## Known Limitations

- **Not production-ready without human verification:** real-world `Doc Exact Match` is `7/38` (`18.4%`) in `Q8_0`, concentrated in clean printed French invoices (`fr_clean`: `6/20`, `30%`).
- **Unresolved real strata:** bilingual `FR/AR` (`0/4`), handwritten pads (`0/5`), heavily degraded photos (`1/8`), and multi-page invoices (`0/1`, under-sampled).
- **Prompt anchoring on unreadable scans:** on 1–2 severely degraded real photos, the model falls back to the system prompt's `"1191.000"` example and invents a self-consistent 19% VAT total (`1417.290`).
- **Dense invoices (30+ line items):** may exceed `2048` output tokens.

## License

Apache 2.0 (inherited from `Qwen/Qwen3-VL-4B-Instruct`).
