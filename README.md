# `fiscalite-tn` — Extraction JSON de factures tunisiennes par VLM compact (`Fatoura-VL-4B v0.1`) & DuckDB

> **Statut : Research Preview / Baseline synthétique (`v0.1`) — Non prêt pour une production autonome.**
> Le fine-tuning 100 % synthétique sur `Qwen3-VL-4B-Instruct` améliore nettement la validité du JSON, la détection des documents hors périmètre (`OUT_OF_SCOPE`) et l'extraction du Matricule Fiscal tunisien. Sur de vraies factures tunisiennes, les gains en *Document Exact Match* sont concentrés sur les factures imprimées propres en français (`fr_clean`). L'extraction des montants réels reste entre `45 %` et `71 %` selon le champ, et les strates bilingues `FR/AR`, manuscrites et photos fortement dégradées restent non résolues sur données réelles. Une relecture humaine (guidée par le contrôle arithmétique en millimes) reste indispensable.

---

## 1. Objectif & Architecture (5 composants stricts)

Ce dépôt implémente un pipeline ML reproductible de bout en bout pour l'extraction structurée (`InvoiceTN`) de factures tunisiennes en **TND (millimes exacts)**, conçu pour tourner **100 % en local** sans API externe ni base de données serveur :

1. **Schéma & Arithmétique fiscale tunisienne ([`src/invoice_tn/`](src/invoice_tn/))**
   - Extraction pure (`schema.py`, Pydantic v2) : le VLM recopie uniquement ce qui est visible (chaînes décimales à 3 décimales, ex. `"1191.000"`, ou `null`) sans jamais recalculer ni corriger une facture imprimée.
   - **Zéro `float`** (`money.py`) : tous les calculs et contrôles utilisent exclusivement des **millimes entiers (`int`, `1 TND = 1 000 millimes`)** ou `Decimal("0.001")`.
   - Règles fiscales tunisiennes : remises ligne & remise globale, **cascade FODEC `1 %` → TVA (`0 %`, `7 %`, `13 %`, `19 %`) appliquée sur `HT_net + FODEC`**, droit de timbre fiscal (`1.000`, `0.600` ou `0.000 DT`), tolérance ERP `±5` millimes, rejet automatique des `TTC <= 0` sur factures in-scope.
   - Pipeline visuel unifié (`preprocess.py`) : PDF (natifs ou scannés) rastérisés en PNG `200–300 DPI` via PyMuPDF + normalisation EXIF/deskew, règle stricte `1 fichier = 1 facture` (`1–3` pages max).
   - Client HTTP OpenAI-compatible découplé (`vlm_client.py`) : fonctionne à l'identique avec `llama-server` (GGUF + `mmproj`) ou `vLLM`.
2. **Générateur synthétique dégradé ([`synthetic/`](synthetic/))**
   - `16` templates HTML/CSS couvrant imprimé FR, bilingue FR/AR RTL, carnets pré-imprimés manuscrits, suspension de TVA, FODEC, et documents `OUT_OF_SCOPE` (Avoirs, Devis, BL, tickets thermiques 80mm, factures EUR).
   - Rendu fidèle via **Playwright (Chromium)** + dégradations visuelles (cachets humides, perspective smartphone, ombres, pliures, papier carbone), montants calculés exclusivement en millimes exacts.
   - **Split strict par template visuel** (`train` / `val` / `test_ood` : aucun template partagé entre entraînement et validation/test).
3. **Notebooks Colab Pro ([`notebooks/`](notebooks/))**
   - `01_generate_dataset.ipynb` : génération synthétique + archive unique `.tar` + `.sha256` sur Google Drive.
   - `02_train_qlora.ipynb` : fine-tuning **Unsloth QLoRA** de `unsloth/Qwen3-VL-4B-Instruct` (**couches vision + projecteur + LLM**), chargement paresseux sur SSD local `/content`, reprise sur checkpoint Drive.
   - `03_eval_bench.ipynb` : benchmark stratifié `HF/Unsloth` avant/après fine-tuning.
   - `04_export_gguf.ipynb` : fusion LoRA → Safetensors 16-bit → export `llama.cpp` **`Q8_0` (`4,08 Go`)**, **`Q4_K_M` (`2,38 Go`)**, **`mmproj-f16.gguf` (`797 Mo`)** + `SHA256SUMS.txt`.
   - `05_eval_gguf_colab.ipynb` : ablation post-quantisation sur **`llama-server` CUDA (`F16` → `Q8_0` → `Q4_K_M`)**, vérification SQL DuckDB et test sur PDF multi-pages.
   - `06_test_any_pdf_colab.ipynb` : playground interactif Colab pour uploader et tester n'importe quel PDF (1–3 pages) ou image avec `Q8_0` / `Q4_K_M`, aperçu des pages, contrôle arithmétique et synthèse DuckDB (avec mise en cache Drive du binaire `llama-server`).
4. **Harnais d'évaluation stratifié ([`eval/`](eval/))**
   - Ventilation sur **5 strates** (`fr_clean`, `fr_ar`, `degraded_photo`, `multipage`, `handwritten`), `Exact Match` par champ critique en millimes exacts, `OOS F1`, cohérence arithmétique `±5m`.
   - Suivi séparé des **erreurs silencieuses critiques** (*`TTC` faux tout en passant le contrôle arithmétique `±5m`*) et des **erreurs silencieuses de détail** (*`TTC` exact, divergence uniquement sur `HT` ou `tva_breakdown`*).
5. **Stockage analytique local DuckDB ([`src/invoice_tn/db.py`](src/invoice_tn/db.py), [`src/invoice_tn/cli.py`](src/invoice_tn/cli.py))**
   - Fichier unique hors-Git `data/invoices.duckdb` (zéro serveur externe).
   - Tous les montants stockés en **`DECIMAL(12,3)`** exact, clé primaire composite **`(file_hash, model_version)`** (upserts idempotents + remplacement atomique de `invoice_lines` + conservation de `raw_json JSON`).
   - Requêtes analytiques CLI : `by-supplier-month`, `anomalies`, `compare-models`.

---

## 2. Résultats d'évaluation (`Fatoura-VL-4B v0.1`)

> **Transparence méthodologique (à lire avant d'interpréter les tableaux) :**
> - **Zéro donnée privée dans l'entraînement ou dans Git :** l'entraînement est **100 % synthétique** (`synthetic_v3`, ~240 steps QLoRA sur L4). Aucune vraie facture n'a jamais touché le train set ni ce dépôt.
> - **Rôle réel des 43 vraies factures (`n_in = 38`, `OOS = 5`) :** elles ont servi à diagnostiquer les erreurs entre `v2` et `v3` ainsi qu'à affiner certaines normalisations (`schema.py` / `metrics.py`). Il s'agit donc d'un **jeu de validation / diagnostic réel**, et non d'un *blind test* vierge (les scores réels de `v3` peuvent comporter un léger biais optimiste).
> - **Rôle des 36 documents Google Flow (`n_in = 20`, `OOS = 16`) :** stress-test photoréaliste **généré par IA** (plus proche des templates synthétiques sur la mise en page, mais en basse résolution `1024×576`, ce qui rend certains petits MF plus difficiles qu'un scan 200–300 DPI).
> - **Séparation stricte des moteurs d'inférence :** les runs `HF/Unsloth` (`load_in_4bit=True`, `max_new_tokens=1024`, `[image, texte]`) et les runs `llama.cpp GGUF` (`max_tokens=2048`, `[texte, image]`) sont présentés séparément afin de ne pas confondre changement de moteur et perte de quantisation. Tous les modèles ont été **re-scorés à armes strictement égales** à partir de leurs sorties brutes `*_raw.jsonl` avec le même `schema.py`, `money.py` et `metrics.py`.

### 2.1 Suite 1 — 43 vraies factures tunisiennes *(jeu de validation réel : `n_in = 38`, `OOS = 5`)*

#### Environnement A — `HF/Unsloth` *(NF4 4-bit, `1024` tokens, `[image, texte]`)*

| Modèle | JSON Valid (`k/43`, IC95 Wilson) | Doc Exact Match (`k/38`, IC95 Wilson) | Arith. OK ±5m (`k/38`) | Sil. Crit. TTC (`k/38`) | Sil. Détail (`k/38`) | OOS F1 (`TP/5`, `FP`) | `supplier_mf` | `total_ttc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hf-base` | 30/43 (69,8 %, `[55–81%]`) | 1/38 (2,6 %, `[0–13%]`) | 7/38 (18,4 %) | 0/38 (0,0 %) | 2/38 (5,3 %) | 0,0 % (`0/5`, `FP=0`) | 10/38 (26,3 %) | 17/38 (44,7 %) |
| `hf-v1` | 37/43 (86,0 %, `[73–93%]`) | 3/38 (7,9 %, `[3–21%]`) | 10/38 (26,3 %) | 3/38 (7,9 %) | 0/38 (0,0 %) | 40,0 % (`2/5`, `FP=3`) | 16/38 (42,1 %) | 20/38 (52,6 %) |
| `hf-v2` | 37/43 (86,0 %, `[73–93%]`) | 2/38 (5,3 %, `[1–17%]`) | 11/38 (28,9 %) | 2/38 (5,3 %) | 1/38 (2,6 %) | 57,1 % (`2/5`, `FP=0`) | 14/38 (36,8 %) | 25/38 (65,8 %) |
| **`hf-v3`** | **38/43 (88,4 %, `[76–95%]`)** | **8/38 (21,1 %, `[11–36%]`)** | **12/38 (31,6 %)** | **1/38 (2,6 %)** | **1/38 (2,6 %)** | **80,0 % (`4/5`, `FP=1`)** | **23/38 (60,5 %)** | **26/38 (68,4 %)** |

*Test apparié de McNemar (`hf-base → hf-v3`) : gain robuste sur `supplier_mf` (`0` perdu / `13` gagnés, `p = 0,0002`), `total_ttc` (`1/10`, `p = 0,0117`), `tva_breakdown` (`2/11`, `p = 0,0225`) et `Doc Exact Match` (`1/8`, `p = 0,0391`).*

#### Environnement B — `llama.cpp` GGUF (`fatoura-vl-4b-v0.1`, *`2048` tokens, ablation quantisation & ordre prompt*)

| Variante (`llama-server`) | JSON Valid (`k/43`, IC95) | Doc Exact Match (`k/38`, IC95) | Arith. OK ±5m | Sil. Crit. TTC | Sil. Détail | OOS F1 (`TP/5`, `FP`) | `supplier_mf` | `total_ttc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `f16` (`[texte, image]`) | 40/43 (93,0 %, `[81–98%]`) | 7/38 (18,4 %, `[9–33%]`) | 15/38 (39,5 %) | 3/38 (7,9 %) | 1/38 (2,6 %) | 80,0 % (`4/5`, `FP=1`) | 20/38 (52,6 %) | 27/38 (71,1 %) |
| `f16` (`[image, texte]`) | 39/43 (90,7 %, `[78–96%]`) | 7/38 (18,4 %, `[9–33%]`) | 14/38 (36,8 %) | 1/38 (2,6 %) | 2/38 (5,3 %) | 88,9 % (`4/5`, `FP=0`) | 21/38 (55,3 %) | 27/38 (71,1 %) |
| **`Q8_0` (recommandé)** | **40/43 (93,0 %, `[81–98%]`)** | **7/38 (18,4 %, `[9–33%]`)** | **14/38 (36,8 %)** | **3/38 (7,9 %)** | **1/38 (2,6 %)** | **80,0 % (`4/5`, `FP=1`)** | **20/38 (52,6 %)** | **26/38 (68,4 %)** |
| `Q4_K_M` | 39/43 (90,7 %, `[78–96%]`) | 6/38 (15,8 %, `[7–30%]`) | 12/38 (31,6 %) | 2/38 (5,3 %) | 1/38 (2,6 %) | 66,7 % (`3/5`, `FP=1`) | 18/38 (47,4 %) | 25/38 (65,8 %) |

**Exact Match par champ critique sur les 38 factures réelles in-scope (`Q8_0` vs `Base`) :**
- `invoice_number` : `63,2 %` → **`84,2 %`** | `invoice_date` : `60,5 %` → **`79,0 %`**
- `total_fodec` : `68,4 %` → **`86,8 %`** | `timbre_fiscal` : `63,2 %` → **`86,8 %`**
- `total_ttc` : `44,7 %` → **`68,4 %`** | `total_tva` : `47,4 %` → **`60,5 %`**
- `supplier_mf` : `26,3 %` → **`52,6 %`** (`60,5 %` en HF `v3`) | `total_ht_net` : `39,5 %` → **`47,4 %`** | `tva_breakdown` : `21,1 %` → **`42,1 %`**

**Ventilation par strate sur les 38 factures réelles (`Doc Exact Match`) :**
- `fr_clean` (`n = 20`) : `hf-base` `1/20` (5 %) → `hf-v3` **`7/20` (35 %)** / `Q8_0` **`6/20` (30 %)**
- `degraded_photo` (`n = 8`) : `0/8` → `1/8` (12,5 %)
- `fr_ar` (`n = 4`) : `0/4` | `handwritten` (`n = 5`) : `0/5` | `multipage` (`n = 1`) : `0/1` *(sous-échantillonné)*

---

### 2.2 Suite 2 — 36 documents Google Flow *(stress-test synthétique IA : `n_in = 20`, `OOS = 16`)*

| Environnement / Modèle | JSON Valid (`k/36`, IC95) | Doc Exact Match (`k/20`, IC95) | Arith. OK ±5m | Sil. Crit. TTC | Sil. Détail | OOS F1 (`TP/16`) | `supplier_mf` | `total_ttc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hf-base` | 23/36 (63,9 %, `[48–78%]`) | 0/20 (0,0 %, `[0–16%]`) | 3/20 (15 %) | 0/20 (0 %) | 0/20 (0 %) | 22,2 % (`2/16`) | 5/20 (25 %) | 12/20 (60 %) |
| `hf-v2` | 36/36 (100 %, `[90–100%]`) | 8/20 (40,0 %, `[22–61%]`) | 11/20 (55 %) | 0/20 (0 %) | 0/20 (0 %) | 100 % (`16/16`) | 15/20 (75 %) | 18/20 (90 %) |
| `hf-v3` | 36/36 (100 %, `[90–100%]`) | 7/20 (35,0 %, `[18–57%]`) | 11/20 (55 %) | 0/20 (0 %) | 0/20 (0 %) | 100 % (`16/16`) | 12/20 (60 %) | 20/20 (100 %) |
| `gguf-f16` (`[texte, image]`) | 36/36 (100 %, `[90–100%]`) | 7/20 (35,0 %, `[18–57%]`) | 12/20 (60 %) | **0/20 (0 %)** | 4/20 (20 %) | 100 % (`16/16`) | 14/20 (70 %) | 19/20 (95 %) |
| `gguf-f16` (`[image, texte]`) | 33/36 (91,7 %, `[78–97%]`) | 4/20 (20,0 %, `[8–42%]`) | 7/20 (35 %) | **0/20 (0 %)** | 2/20 (10 %) | 96,8 % (`15/16`) | 12/20 (60 %) | 17/20 (85 %) |
| **`gguf-q8_0`** | **36/36 (100 %, `[90–100%]`)** | **6/20 (30,0 %, `[15–52%]`)** | **12/20 (60 %)** | **0/20 (0 %)** | 4/20 (20 %) | **100 % (`16/16`)** | 13/20 (65 %) | **19/20 (95 %)** |
| `gguf-q4_k_m` | 36/36 (100 %, `[90–100%]`) | 4/20 (20,0 %, `[8–42%]`) | 9/20 (45 %) | **0/20 (0 %)** | 1/20 (5 %) | 100 % (`16/16`) | 11/20 (55 %) | 20/20 (100 %) |

### 2.3 Ce que démontre l'ablation post-quantisation
- **Quantisation `F16 → Q8_0` quasi sans perte :** sur le même moteur `llama-server`, `F16` et `Q8_0` sont **strictement identiques** en McNemar apparié sur le réel pour `Doc Exact Match` (`0` perdu / `0` gagné, `p = 1,0`), `supplier_mf` (`0/0`), `tva_breakdown` (`0/0`), `Sil. Crit.` (`3/38`) et `OOS F1` (`80,0 %`, `4/5`), avec seulement `-1` facture sur `total_ttc`, tout en réduisant l'empreinte mémoire par 2 (`4,08 Go` vs `~8 Go`).
- **Effet moteur vs quantisation :** la baisse de `tva_breakdown` sur Flow (`75 %` en HF `v3` → `45 %` en `llama.cpp F16` et `Q8_0`) provient du prétraitement vision `mmproj` de `llama.cpp`, pas de la quantisation `Q8_0`.
- **`Q8_0` vs `Q4_K_M` :** aucun écart n'est statistiquement significatif sur ces effectifs (McNemar `p ≥ 0,125`), mais `Q8_0` reste plus stable sur le manuscrit Flow (`40 %` vs `0 %`) et les OOS réels (`80 %` vs `66,7 %`). **`Q8_0` est le format recommandé par défaut.**
- **`v2` vs `v3` :** `v3` est retenu par préférence pour son gain sur les factures réelles (`8/38` vs `2/38`), mais un **blind test sur 20 à 30 nouvelles factures réelles jamais inspectées** reste nécessaire pour les départager sans biais.

---

## 3. Limites connues

1. **Absence de *blind test* vierge :** les 43 factures réelles ayant servi au diagnostic entre `v2` et `v3`, un jeu de test aveugle sur 20–30 nouvelles factures réelles jamais inspectées reste nécessaire pour mesurer la généralisation sans biais.
2. **Strates non résolues sur données réelles :** factures bilingues `FR/AR` (`0/4`), carnets manuscrits (`0/5`), photos fortement dégradées (`1/8`) et multi-pages (`n = 1` insuffisant).
3. **Ancrage au prompt (`"1191.000"`) :** sur `1` à `2` photos réelles très dégradées/illisibles, certains modèles recopient l'exemple numérique `"1191.000"` du prompt système et complètent une TVA cohérente à 19 % (`1417.290`), produisant une erreur silencieuse critique.
4. **Factures très denses (30+ lignes multi-pages) :** peuvent dépasser la limite de `2048` tokens de sortie.
5. **Rôle du contrôle arithmétique en pratique :** sur les 38 factures réelles traitées par `Q8_0`, DuckDB remonte automatiquement `21` anomalies arithmétiques — ce filtre sert de triage pour envoyer les documents incertains en relecture humaine.

---

## 4. Démarrage rapide (local)

### Installation & Tests unitaires
```bash
python -m venv .venv
# Windows PowerShell : .\.venv\Scripts\Activate.ps1
# Linux / macOS      : source .venv/bin/activate
pip install -e ".[pdf,dev]"
pytest -q
```

### Inférence locale avec `llama-server` (`Q8_0` + `mmproj`)
```bash
llama-server \
  -m fatoura-vl-4b-v0.1-Q8_0.gguf \
  --mmproj fatoura-vl-4b-v0.1-mmproj-f16.gguf \
  --port 8080 --jinja -c 8192
```

### Ingestion dans DuckDB (`DECIMAL(12,3)`) & Requêtes analytiques
```bash
# Ingérer un dossier de PDF / images (1 fichier = 1 facture, 1-3 pages max)
python -m invoice_tn.cli ingest ./mes_factures/ --model-version fatoura-vl-4b-v0.1-q8_0

# Totaux exacts par fournisseur et par mois (mois UNKNOWN triés en dernier)
python -m invoice_tn.cli query by-supplier-month --model-version fatoura-vl-4b-v0.1-q8_0

# Factures échouant le contrôle arithmétique (±5 millimes ou TTC <= 0)
python -m invoice_tn.cli query anomalies --model-version fatoura-vl-4b-v0.1-q8_0

# Comparaison SQL entre deux versions de modèle sur les mêmes fichiers
python -m invoice_tn.cli query compare-models --v1 fatoura-vl-4b-v0.1-q8_0 --v2 fatoura-vl-4b-v0.1-q4_k_m
```

### Génération synthétique (optionnel)
```bash
pip install -e ".[synthetic]"
playwright install chromium
python -m synthetic.build_dataset --n-train 3600 --n-val 400 --n-test 500 --out data/synthetic_v3
```

---

## 5. Confidentialité & Licence

- **Confidentialité :** tout le répertoire `data/` (`data/golden_set/`, `data/invoices.duckdb`, archives `.tar`, poids `.gguf`/`.safetensors`) est strictement ignoré par [`.gitignore`](.gitignore). Aucune facture réelle ni donnée personnelle n'est publiée dans ce dépôt.
- **Modèle de base :** `Qwen/Qwen3-VL-4B-Instruct` (Apache 2.0). Les artefacts dérivés (`fatoura-vl-4b-v0.1`) héritent de la licence **Apache 2.0**.
