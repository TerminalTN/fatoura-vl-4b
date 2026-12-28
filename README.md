# `Fatoura-VL-4B v0.4` — Extraction JSON locale de factures tunisiennes & DuckDB

**Fatoura-VL-4B** est un outil 100 % local d'extraction structurée (**`InvoiceTN`**) de factures tunisiennes en **TND (millimes exacts)**, combinant un Vision-Language Model compact (`4B` paramètres, format GGUF via `llama-server`) et une base analytique embarquée **DuckDB** (`DECIMAL(12,3)`), sans API externe ni serveur de base de données.

- **Poids GGUF `v0.4` (recommandé) :** [`ABrini/fatoura-vl-4b-v0.4`](https://huggingface.co/ABrini/fatoura-vl-4b-v0.4) (`Q4_K_M` `2,6 Go` CPU-first, `Q8_0` `4,3 Go`, `mmproj-f16.gguf` `641 Mo`)
- **Archives précédentes :** [`ABrini/fatoura-vl-4b-v0.2`](https://huggingface.co/ABrini/fatoura-vl-4b-v0.2) · [`ABrini/fatoura-vl-4b-v0.1`](https://huggingface.co/ABrini/fatoura-vl-4b-v0.1)

---

## 1. Fonctionnalités du produit (`src/invoice_tn/`)

1. **Schéma `InvoiceTN` & contrôle Matricule Fiscal Modulo 23 ([`schema.py`](src/invoice_tn/schema.py)) :**
   - Extraction pure (Pydantic v2) : le modèle recopie strictement ce qui est imprimé/écrit (montants en chaînes décimales exactes à 3 décimales ou `null`), sans jamais recalculer ni corriger une facture.
   - Normalisation et vérification **clé Modulo 23** du Matricule Fiscal tunisien (`normalize_mf`, `compute_mf_mod23_key`, `check_mf_mod23`), y compris variantes RTL inversées (`000/M/A/...`) et formats courts 7 chiffres + clé.
   - Périmètre : factures tunisiennes A4/A5 en **TND**, 1 à 3 pages max (`1 fichier = 1 facture`), français, bilingue FR/AR RTL, photos dégradées, carnets manuscrits, factures PME/ERP et factures d'opérateurs télécoms/utilitaires.
   - Détection propre des documents hors périmètre (`is_out_of_scope` + `out_of_scope_reason` : devis, avoirs, BL, tickets, reçus, devises étrangères, taxes non supportées).
2. **Arithmétique fiscale tunisienne en millimes exacts ([`money.py`](src/invoice_tn/money.py)) :**
   - **Zéro `float` :** tous les montants sont manipulés en **millimes entiers (`int`, `1 TND = 1 000 millimes`)** ou `Decimal("0.001")`.
   - Remises ligne et remise globale, **cascade FODEC `1 %` → TVA (`0 %`, `7 %`, `13 %`, `19 %`) appliquée sur `HT_net + FODEC`**, droit de timbre fiscal (`1.000`, `0.600` ou `0.000 DT`), taxes sectorielles (`other_taxes`), reports/avances (`previous_balance` positif ou négatif), contrôle arithmétique ERP `±5` millimes.
3. **Prétraitement visuel unifié ([`preprocess.py`](src/invoice_tn/preprocess.py)) :**
   - Rastérisation des PDF (natifs ou scannés) en PNG haute résolution (`200–300 DPI`) via PyMuPDF + normalisation EXIF, deskew et redimensionnement `--max-side 1280`.
4. **Client d'inférence OpenAI-compatible avec mode rapide & Self-Cascade ([`vlm_client.py`](src/invoice_tn/vlm_client.py)) :**
   - Compatible avec `llama-server` (`llama.cpp` GGUF + `mmproj`) et tout serveur OpenAI-compatible (`vLLM`, LM Studio), contrainte `json_schema`, `max_tokens=3072` et fusion multi-pages (`1–3` pages).
   - **Mode rapide CPU (`extract_lines=False`) :** extrait les en-têtes, totaux et ventilation TVA sans détailler `lines[]` (`~2×` plus rapide sur CPU, `100 %` JSON valide).
   - **Pass 2 Self-Cascade (`extract_page_self_cascade`) :** relecture conditionnelle sur anomalie (brouillon JSON compacté + diagnostics fiscaux + indice OCR découpé tête 60 % / pied 40 % afin de préserver les identifiants de pied de page).
5. **Stockage & Requêtage analytique DuckDB ([`db.py`](src/invoice_tn/db.py), [`cli.py`](src/invoice_tn/cli.py)) :**
   - Fichier unique hors-Git `data/invoices.duckdb` avec montants en **`DECIMAL(12,3)`** exact, clé primaire composite **`(file_hash, model_version)`** (upserts idempotents + remplacement atomique de `invoice_lines` + conservation de `raw_json JSON`).
   - Commandes CLI : `ingest`, `query by-supplier-month`, `query anomalies`, `query compare-models`.

---

## 2. Performances (`Fatoura-VL-4B v0.4` vs `v0.3` / `v0.2`, `1280px`)

### Évaluation en aveugle indépendante (`86` documents : `80` factures + `6` hors périmètre)

*Protocole unifié `fast + Self-Cascade OCR`, résolution `1280px` (`NF4` Unsloth) :*

| Version | JSON Valid | Doc Exact Match (`71` droites) | `supplier_mf` (`71` droites) | `invoice_number` | `invoice_date` | `total_ht_net` | `total_tva` | `total_ttc` (`71` droites) | `tva_breakdown` | Sil. Crit. (TTC) | OOS F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0.2` | 95,3 % | 11,2 % (11,3 %) | 40,0 % (38,0 %) | 58,8 % | 68,8 % | 72,5 % | 71,2 % | 68,8 % (74,6 %) | 62,5 % | 3,8 % | 71,4 % |
| `v0.3` | **100,0 %** | 8,8 % (9,9 %) | 52,5 % (53,5 %) | 60,0 % | 72,5 % | **85,0 %** | 75,0 % | 71,2 % (77,5 %) | 60,0 % | 6,2 % | 76,9 % |
| **`v0.4`** | **100,0 %** | **12,5 % (14,1 %)** | **56,2 % (57,7 %)** | **70,0 %** | **75,0 %** | 82,5 % | **78,8 %** | **72,5 % (78,9 %)** | **71,2 %** | **2,5 %** | **76,9 %** |

*En inférence CPU locale **`Q4_K_M` (`2,6 Go`)** avec redressement d'orientation automatique sur ces mêmes `86` documents : `100,0 %` JSON valide, `80,0 %` `total_ttc` (`84,5 %` sur factures droites), `81,2 %` `invoice_number`, `61,3 %` `supplier_mf`, `85,7 %` `OOS F1`, **`1,2 %`** erreurs silencieuses critiques (vs `5,0 %` en `v0.3`, McNemar `p = 0,0010` sur `supplier_mf` et `p = 0,0078` sur `invoice_number`).*

### Suites complémentaires (`43` factures PME & `7` documents opérateurs)

| Suite & Modèle | JSON Valid | Sil. Crit. (TTC) | OOS F1 | `supplier_mf` | `invoice_number` | `invoice_date` | `total_ht_net` | `total_tva` | `total_ttc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PME (`n=43`) — `v0.3` | **100,0 %** | 10,5 % | 66,7 % | 55,3 % | 86,8 % | 84,2 % | 76,3 % | **97,4 %** | 81,6 % |
| **PME (`n=43`) — `v0.4`** | **100,0 %** | **0,0 %** | **88,9 %** | **60,5 %** | **94,7 %** | **84,2 %** | **76,3 %** | 94,7 % | **84,2 %** |
| **Opérateurs (`n=7`) — `v0.4`** | **100,0 %** | **0,0 %** | **100,0 %** | 83,3 % | **100,0 %** | **100,0 %** | **100,0 %** | **100,0 %** | **100,0 %** |

> **Matériel & contrôle qualité recommandés :**
> - **Latence :** quelques secondes/page sur GPU dédié CUDA, **~45–65 s/page** sur CPU bureautique en `Q4_K_M` (`mode rapide`, `< 6 Go` RAM).
> - **Validation comptable guidée :** associer le contrôle arithmétique `±5` millimes (`invoice-tn query anomalies`) et la vérification clé Modulo 23 (`check_mf_mod23`) pour déclencher une relecture humaine ciblée sur toute anomalie.

---

## 3. Installation & Démarrage rapide

### 1. Installer le package Python & vérifier les tests
```bash
python -m venv .venv
# Windows PowerShell : .\.venv\Scripts\Activate.ps1
# Linux / macOS      : source .venv/bin/activate
pip install -e ".[pdf,dev]"
pytest -q
```

### 2. Télécharger les poids GGUF depuis Hugging Face
Téléchargez depuis [`ABrini/fatoura-vl-4b-v0.4`](https://huggingface.co/ABrini/fatoura-vl-4b-v0.4) :
- **Un fichier modèle :** `fatoura-vl-4b-v0.4-Q4_K_M.gguf` (recommandé CPU, `2,6 Go`) **ou** `fatoura-vl-4b-v0.4-Q8_0.gguf` (haute précision GPU, `4,3 Go`)
- **Le projecteur vision (obligatoire) :** `fatoura-vl-4b-v0.4-mmproj-f16.gguf` (`641 Mo`)

### 3. Lancer `llama-server` en local (`Q4_K_M` CPU ou `Q8_0` GPU)
```bash
llama-server \
  -m fatoura-vl-4b-v0.4-Q4_K_M.gguf \
  --mmproj fatoura-vl-4b-v0.4-mmproj-f16.gguf \
  --port 8080 \
  --jinja \
  --reasoning-budget 0 \
  --chat-template-kwargs '{"enable_thinking": false}' \
  -c 6144
```
*(Avec GPU CUDA/Vulkan : ajouter `-ngl 99` et `Q8_0` si disponible. Sur CPU uniquement : `-ngl 0 -t 8`.)*

### 4. Ingérer des factures PDF/images dans DuckDB & requêter
```bash
# Mode rapide CPU recommandé (~2x plus rapide, sans détail des lignes)
invoice-tn ingest ./mes_factures/ --model-version fatoura-vl-4b-v0.4-q4_k_m --max-side 1280 --fast

# Mode complet (inclut le détail des lignes d'articles `lines[]`)
invoice-tn ingest ./mes_factures/ --model-version fatoura-vl-4b-v0.4-q4_k_m --max-side 1280

# Synthèse exacte par fournisseur et par mois (DECIMAL(12,3))
invoice-tn query by-supplier-month --model-version fatoura-vl-4b-v0.4-q4_k_m

# Lister les factures échouant le contrôle arithmétique (±5 millimes ou TTC <= 0)
invoice-tn query anomalies --model-version fatoura-vl-4b-v0.4-q4_k_m

# Comparer deux versions de modèle sur les mêmes fichiers
invoice-tn query compare-models --v1 fatoura-vl-4b-v0.3-q4_k_m --v2 fatoura-vl-4b-v0.4-q4_k_m
```

---

## 4. Confidentialité & Licence

- **100 % local :** aucune facture ni donnée financière ne quitte votre machine. Le dossier `data/` (`data/invoices.duckdb`, poids `.gguf`) est ignoré par [`.gitignore`](.gitignore).
- **Licence :** **[Apache 2.0](LICENSE)** (modèle de base `Qwen/Qwen3.5-4B`).
