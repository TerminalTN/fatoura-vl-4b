# `Fatoura-VL-4B v0.2` — Extraction JSON locale de factures tunisiennes & DuckDB

**Fatoura-VL-4B** est un outil 100 % local d'extraction structurée (**`InvoiceTN`**) de factures tunisiennes en **TND (millimes exacts)**, combinant un Vision-Language Model compact (`4B` paramètres, format GGUF via `llama-server`) et une base analytique embarquée **DuckDB** (`DECIMAL(12,3)`), sans API externe ni serveur de base de données.

- **Poids GGUF `v0.2` (recommandé) :** [`ABrini/fatoura-vl-4b-v0.2`](https://huggingface.co/ABrini/fatoura-vl-4b-v0.2) (`Q8_0` `4,30 Go`, `Q4_K_M` `2,62 Go`, `mmproj-f16.gguf` `641 Mo`)
- **Archive `v0.1` :** [`ABrini/fatoura-vl-4b-v0.1`](https://huggingface.co/ABrini/fatoura-vl-4b-v0.1)

---

## 1. Fonctionnalités du produit (`src/invoice_tn/`)

1. **Schéma `InvoiceTN` ([`schema.py`](src/invoice_tn/schema.py)) :**
   - Extraction pure (Pydantic v2) : le modèle recopie strictement ce qui est imprimé/écrit (montants en chaînes décimales exactes à 3 décimales ou `null`), sans jamais recalculer ni corriger une facture.
   - Périmètre : factures tunisiennes A4/A5 en **TND**, 1 à 3 pages max (`1 fichier = 1 facture`), français, bilingue FR/AR RTL, photos dégradées, carnets manuscrits, factures PME/ERP et factures d'opérateurs télécoms/utilitaires.
   - Détection propre des documents hors périmètre (`is_out_of_scope` + `out_of_scope_reason` : devis, avoirs, BL, tickets, reçus, devises étrangères).
2. **Arithmétique fiscale tunisienne en millimes exacts ([`money.py`](src/invoice_tn/money.py)) :**
   - **Zéro `float` :** tous les montants sont manipulés en **millimes entiers (`int`, `1 TND = 1 000 millimes`)** ou `Decimal("0.001")`.
   - Remises ligne et remise globale, **cascade FODEC `1 %` → TVA (`0 %`, `7 %`, `13 %`, `19 %`) appliquée sur `HT_net + FODEC`**, droit de timbre fiscal (`1.000`, `0.600` ou `0.000 DT`), taxes sectorielles (`other_taxes`), reports/avances (`previous_balance` positif ou négatif), contrôle arithmétique ERP `±5` millimes.
3. **Prétraitement visuel unifié ([`preprocess.py`](src/invoice_tn/preprocess.py)) :**
   - Rastérisation des PDF (natifs ou scannés) en PNG haute résolution (`200–300 DPI`) via PyMuPDF + normalisation EXIF, deskew et redimensionnement `--max-side 1280`.
4. **Client d'inférence OpenAI-compatible ([`vlm_client.py`](src/invoice_tn/vlm_client.py)) :**
   - Compatible avec `llama-server` (`llama.cpp` GGUF + `mmproj`) et tout serveur OpenAI-compatible (`vLLM`, LM Studio), avec contrainte `json_schema` et fusion multi-pages (`1–3` pages).
5. **Stockage & Requêtage analytique DuckDB ([`db.py`](src/invoice_tn/db.py), [`cli.py`](src/invoice_tn/cli.py)) :**
   - Fichier unique hors-Git `data/invoices.duckdb` avec montants en **`DECIMAL(12,3)`** exact, clé primaire composite **`(file_hash, model_version)`** (upserts idempotents + remplacement atomique de `invoice_lines` + conservation de `raw_json JSON`).
   - Commandes CLI : `ingest`, `query by-supplier-month`, `query anomalies`, `query compare-models`.

---

## 2. Performances (`Fatoura-VL-4B v0.2` vs `v0.1`, `llama-server`, `1280px`)

> **Transparence méthodologique :**
> - Le jeu de **43 factures PME réelles** a servi de jeu de validation/sélection pour retenir `v0.2` : les scores peuvent donc être légèrement optimistes par rapport à un *blind test* PME totalement indépendant (qui reste à constituer).
> - Le jeu de **7 documents opérateurs** (`6` factures + `1` reçu OOS) est une évaluation **in-distribution** sur un très petit échantillon (les gabarits d'entraînement ont été modélisés d'après ces mises en page réelles). Il vérifie le transfert sur gabarits connus, pas la généralisation sur opérateurs inconnus.

### Factures PME tunisiennes réelles (*validation/sélection*, `43` docs : `38` factures + `5` OOS)

| Modèle (`llama-server`) | JSON Valid | Doc Exact Match | Arith. OK ±5m | Sil. Crit. (TTC) | `total_ht_net` | `total_tva` | `total_ttc` | `tva_breakdown` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0.1 Q8_0` | 93,0 % | 18,4 % | 36,8 % | 7,9 % | 47,4 % | 60,5 % | 68,4 % | 42,1 % |
| **`v0.2 Q8_0` (recommandé, 4,3 Go)** | **97,7 %** | **23,7 %** | **52,6 %** | **5,3 %** | 73,7 % | 76,3 % | **76,3 %** | **71,0 %** |
| **`v0.2 Q4_K_M` (léger, 2,6 Go)** | **97,7 %** | **23,7 %** | **52,6 %** | 7,9 % | **76,3 %** | **79,0 %** | 73,7 % | **71,0 %** |

*Progrès sur les strates difficiles en `v0.2 Q8_0` : bilingue FR/AR `0 % → 25,0 %`, photo dégradée `12,5 % → 25,0 %`, manuscrit `0 % → 20,0 %`.*

### Factures Utilitaires & Télécoms tunisiennes réelles (*in-distribution*, `n = 6` factures + `1` reçu OOS)

| Modèle (`llama-server`) | JSON Valid | Doc Exact Match | OOS F1 | Sil. Crit. | `TTC / HT / TVA / Timbre / Avances / Date / N° / tva_bd` | `supplier_mf` | `multipage` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0.2 Q8_0` | **100 %** | 50,0 % (`3/6`) | **100 %** | **0,0 %** | **100,0 % (`6/6`) sur les 8 champs** | 83,3 % | 66,7 % (`2/3`) |
| **`v0.2 Q4_K_M`** | **100 %** | **66,7 % (`4/6`)** | **100 %** | **0,0 %** | **100,0 % (`6/6`) sur les 8 champs** | **100,0 %** | **100,0 % (`3/3`)** |

> **Matériel & contrôle qualité recommandés en production :**
> - **Latence :** compter quelques secondes/page sur GPU dédié CUDA (T4/L4/RTX), mais **~60–85 s/doc** sur PC portable CPU/iGPU (`Q4_K_M`, `1280px`) et plusieurs minutes sur CPU cloud. Un GPU dédié est recommandé pour un usage intensif.
> - **Relecture humaine guidée :** associer le contrôle arithmétique `±5` millimes (`invoice-tn query anomalies`) et la vérification de la clé Modulo 23 du Matricule Fiscal pour déclencher une relecture ciblée sur toute divergence.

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
Téléchargez depuis [`ABrini/fatoura-vl-4b-v0.2`](https://huggingface.co/ABrini/fatoura-vl-4b-v0.2) :
- **Un fichier modèle :** `fatoura-vl-4b-v0.2-Q8_0.gguf` (recommandé, `4,30 Go`) **ou** `fatoura-vl-4b-v0.2-Q4_K_M.gguf` (léger/CPU, `2,62 Go`)
- **Le projecteur vision (obligatoire) :** `fatoura-vl-4b-v0.2-mmproj-f16.gguf` (`641 Mo`)

### 3. Lancer `llama-server` en local
```bash
llama-server \
  -m fatoura-vl-4b-v0.2-Q8_0.gguf \
  --mmproj fatoura-vl-4b-v0.2-mmproj-f16.gguf \
  --port 8080 \
  --jinja \
  --reasoning-budget 0 \
  --chat-template-kwargs '{"enable_thinking": false}' \
  -c 8192
```
*(Avec GPU CUDA/Vulkan : ajouter `-ngl 99`. Sur CPU uniquement : `-ngl 0 -t 8` et privilégier `Q4_K_M`.)*

### 4. Ingérer des factures PDF/images dans DuckDB & requêter
```bash
# Ingérer un dossier de factures (1 fichier = 1 facture, 1-3 pages max)
invoice-tn ingest ./mes_factures/ --model-version fatoura-vl-4b-v0.2-q8_0 --max-side 1280

# Synthèse exacte par fournisseur et par mois (DECIMAL(12,3))
invoice-tn query by-supplier-month --model-version fatoura-vl-4b-v0.2-q8_0

# Lister les factures échouant le contrôle arithmétique (±5 millimes ou TTC <= 0)
invoice-tn query anomalies --model-version fatoura-vl-4b-v0.2-q8_0

# Comparer deux versions de modèle sur les mêmes fichiers
invoice-tn query compare-models --v1 fatoura-vl-4b-v0.2-q8_0 --v2 fatoura-vl-4b-v0.2-q4_k_m
```

---

## 4. Confidentialité & Licence

- **100 % local :** aucune facture ni donnée financière ne quitte votre machine. Le dossier `data/` (`data/invoices.duckdb`, poids `.gguf`) est ignoré par [`.gitignore`](.gitignore).
- **Licence :** **[Apache 2.0](LICENSE)** (modèle de base `Qwen/Qwen3.5-4B`).
