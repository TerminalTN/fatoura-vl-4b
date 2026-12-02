# SPEC.md — Extraction JSON de factures tunisiennes par VLM compact (`fiscalite-tn`)

> **Version :** v1.0 (Périmètre ML pur)  
> **Objectif unique :** Entraîner et évaluer un VLM compact (2B–4B sur Google Colab Pro) capable d'extraire en JSON structuré les champs imprimés/écrits d'une facture tunisienne (PDF/photo, FR/AR, 3 décimales, Matricule Fiscal, totaux HT/TVA/timbre/TTC).

---

## 1. Périmètre du projet

### Ce que fait le projet
- Prendre en entrée une image de facture tunisienne (PDF natif ou scanné rastérisé en PNG 200–300 DPI, ou photo smartphone `JPG`/`PNG`/`WEBP`, 1 à 3 pages max, règle `1 fichier = 1 facture`).
- Couvrir les factures en **TND (3 décimales / millimes)** : imprimé français, bilingue **FR / AR** (RTL), et **carnets pré-imprimés manuscrits**.
- Produire une extraction JSON pure conforme au schéma `InvoiceTN` (fidèle à ce qui est visible sur l'image, sans recalcul ni correction par le VLM).
- Mesurer objectivement le gain du fine-tuning **avant vs après** (et **BF16 vs GGUF quantisé**) sur un jeu de test synthétique OOD et un Golden Set de vraies factures.
- Stocker les extractions validées dans une base locale **DuckDB** (`data/invoices.duckdb`) afin de requêter les totaux, lister les anomalies mathématiques et comparer plusieurs versions du modèle en SQL.

### Hors-scope explicite
Ce dépôt est un **projet ML d'extraction documentaire**, pas un logiciel métier :
- Aucun moteur comptable, aucune gestion fiscale avancée, aucun export ERP, aucune interface web métier, aucun serveur de base de données externe.
- Documents hors périmètre d'extraction (Avoirs à montants négatifs, Devis, Bons de Livraison, tickets thermiques 80mm, factures > 3 pages, devises non-TND, taxes sectorielles non supportées) : uniquement détectés et balisés `OUT_OF_SCOPE` par le modèle/pré-traitement.

---

## 2. Composant 1 — Schéma JSON d'extraction minimal (`InvoiceTN`)

Le VLM produit un JSON strict par page, validé côté Python par **Pydantic v2**. Tous les montants sont extraits sous forme de **chaînes décimales exactes à 3 décimales** (ex. `"1191.000"`, ou `null` si absent sur une page intermédiaire) afin d'éviter toute imprécision flottante ; toute vérification numérique côté Python utilise des **millimes entiers (`int`, `1 TND = 1000 millimes`)** ou `Decimal("0.001")` (zéro `float`).

```json
{
  "page_number": 1,
  "total_pages": 1,
  "document_class": "FACTURE",
  "currency": "TND",
  "is_handwritten": false,
  "is_out_of_scope": false,
  "out_of_scope_reason": null,
  "supplier": {
    "name": "SOCIETE EXEMPLE SARL",
    "matricule_fiscal": "1234567/A/M/000"
  },
  "customer": {
    "name": "CLIENT EXEMPLE SARL",
    "matricule_fiscal": "7654321/B/M/000"
  },
  "invoice_number": "FA-2026-0042",
  "invoice_date": "15/03/2026",
  "lines": [
    {
      "description": "Prestation maintenance informatique",
      "quantity": "2",
      "unit_price_ht": "500.000",
      "discount": "0.000",
      "fodec_applicable": false,
      "tva_rate": "19",
      "line_total_ht": "1000.000"
    }
  ],
  "tva_breakdown": [
    {
      "tva_rate": "19",
      "base_ht": "1000.000",
      "tva_amount": "190.000"
    }
  ],
  "totals": {
    "total_ht_brut": "1000.000",
    "remise_globale": "0.000",
    "total_ht_net": "1000.000",
    "total_fodec": "0.000",
    "total_tva": "190.000",
    "timbre_fiscal": "1.000",
    "total_ttc": "1191.000"
  },
  "tva_suspension_ref": null
}
```

### Contraintes du schéma
- `document_class` ∈ `{FACTURE, AVOIR, DEVIS, BON_LIVRAISON, TICKET, AUTRE}`.
- `out_of_scope_reason` ∈ `{null, NON_INVOICE_DOCUMENT, NON_TND_CURRENCY, PAGE_LIMIT_EXCEEDED, UNSUPPORTED_TAX}`.
- **Extraction pure :** le VLM recopie ce qui est visible sur l'image (y compris le format brut du Matricule Fiscal et de la date) ; la normalisation (`NNNNNNN/K/T/C/EEE`, parsing date, conversion millimes) se fait dans le script d'évaluation.
- **Pré-traitement visuel unifié :** tous les PDF (natifs et scannés) sont rastérisés en PNG haute résolution (200–300 DPI) + normalisation EXIF / redressement léger (*deskew*) avant passage au VLM.

---

## 3. Composant 2 — Pipeline de génération de factures synthétiques + dégradations

### 3.1 Moteur de rendu et vérité terrain
- **Rendu visuel :** **HTML/CSS → Playwright (Chromium headless) → PNG**, pour gérer nativement l'arabe RTL, les ligatures, les mises en page mixtes FR/AR, la pagination multi-pages (1 à 3 pages) et les polices manuscrites.
- **Cohérence arithmétique de la vérité terrain :** un utilitaire Python dédié en millimes entiers génère des factures mathématiquement exactes :
  - remises par ligne et remise globale ;
  - **FODEC (`1%`)** inclus dans l'assiette TVA (`TVA = (HT_net + FODEC) * taux_TVA`) ;
  - multi-TVA (`0%`, `7%`, `13%`, `19%`) avec ventilation par tranche ;
  - droit de timbre fiscal (`1.000 DT` par défaut, parfois `0.600 DT` ou `0.000 DT`) ;
  - Matricules Fiscaux tunisiens synthétiques réalistes avec variantes de formatage (`1234567/A/M/000`, `1234567A/A/M/000`, espaces/tirets) ;
  - mentions de suspension de TVA sur les cas à `0%`.

### 3.2 Diversité des templates et dégradations réalistes
- **15 à 20 templates HTML/CSS distincts** pour éviter le sur-apprentissage de mise en page : factures imprimées FR, bilingues FR/AR, multi-pages (2–3 pages), et **carnets pré-imprimés manuscrits** (polices manuscrites variées, encre bleue/noire, léger jitter de positionnement, texture papier carbone).
- **Dégradations visuelles (Augraphy + OpenCV) :**
  - cachets humides bleus/rouges superposés (y compris partiellement sur le MF ou le TTC) ;
  - signatures manuscrites, perspective smartphone, éclairage non uniforme/ombres, plis, flou léger, bruit capteur, scan N&B/niveaux de gris, compression JPEG.
- **Exemples hors-scope (~5–10%) :** génération contrôlée de Devis, BL, Avoirs et factures en EUR/USD annotés `is_out_of_scope = true` afin d'apprendre au VLM à rejeter proprement ces documents.

### 3.3 Volumétrie et découpage anti-fuite
- **Volume cible :** ~4 000 à 5 000 pages synthétiques équilibrées sur les différentes strates.
- **Split strict par template :** les splits `train` / `val` / `test_ood` sont séparés **par template visuel** (aucun template du `val`/`test_ood` n'apparaît dans le `train`) pour mesurer la généralisation réelle.
- **Format de sortie :** archive unique (`.tar` ou `.parquet` + JSONL multimodal + manifeste SHA-256) destinée à être transférée une seule fois sur Google Drive puis copiée sur `/content` dans Colab Pro.

---

## 4. Composant 3 — Notebooks Colab Pro (Unsloth QLoRA + Export GGUF)

### 4.1 Choix du modèle et stratégie de fine-tuning
- **Modèle de base :** **`Qwen3-VL-4B-Instruct`** (résolution dynamique native adaptée aux petits chiffres en millimes sur A4, très bon support FR/AR et manuscrit).
- **Entraînement :** **Unsloth QLoRA** (`4-bit` / `bf16` selon le GPU Colab Pro L4 24 Go ou A100 40 Go) avec adaptateurs LoRA activés sur **couches vision + projecteur multimodal + LLM**.

### 4.2 Workflow résilient aux coupures (4 notebooks idempotents)
1. `notebooks/01_generate_dataset.ipynb` — Génération du dataset synthétique dégradé, vérification de cohérence des labels JSON `InvoiceTN`, empaquetage en archive unique sur Google Drive.
2. `notebooks/02_train_qlora.ipynb` — Copie de l'archive depuis Drive vers le SSD local `/content` (ne jamais lire des milliers de PNG un par un via Drive FUSE), entraînement Unsloth QLoRA avec **sauvegarde incrémentale des checkpoints sur Drive toutes les `N` steps**, reprise automatique (`resume_from_checkpoint=True`) en cas de coupure, et journalisation des pertes/métriques.
3. `notebooks/03_eval_bench.ipynb` — Exécution du script d'évaluation sur le split synthétique OOD (et sur Golden Set anonymisé le cas échéant) pour comparer Base vs Fine-tuné BF16 vs GGUF.
4. `notebooks/04_export_gguf.ipynb` — Fusion des poids LoRA en Safetensors BF16 (référence) puis export **GGUF (`Q8_0` et `Q4_K_M`) + projecteur vision `mmproj`** sauvegardés sur Drive pour inférence locale (`llama-server` / `llama.cpp`).

---

## 5. Composant 4 — Script d'évaluation avant/après fine-tuning

### 5.1 Jeu d'évaluation réel (Golden Set) et confidentialité
- **Golden Set local :** ~50 à 100 vraies factures tunisiennes annotées au format `InvoiceTN`, conservées **strictement hors-Git** (`data/golden_set/` ignoré dans `.gitignore`) et **jamais utilisées dans le train set**.
- **Évaluation stratifiée (5 strates mesurées séparément) :**
  1. Imprimé FR propre
  2. Imprimé bilingue FR / AR
  3. Photo smartphone / scan fortement dégradé
  4. Factures multi-pages (2–3 pages)
  5. Carnets pré-imprimés manuscrits
- **Checkpoints comparés systématiquement :**
  1. **Avant fine-tuning :** `Qwen3-VL-4B-Instruct` (zero-shot)
  2. **Après fine-tuning (BF16) :** modèle fusionné Safetensors
  3. **Après quantisation (GGUF) :** `Q8_0` vs `Q4_K_M` via `llama-server` (API OpenAI-compatible) pour vérifier l'absence de régression sur les millimes et le MF.

### 5.2 Métriques calculées par le script
1. **Validité structurelle :**
   - `JSON Valid Rate` : % de sorties parsables et conformes au schéma Pydantic `InvoiceTN`.
   - `OUT_OF_SCOPE Accuracy / F1` : détection correcte des documents hors périmètre.
2. **Exact Match par champ critique** (après normalisation légère des espaces/ponctuation pour le MF et conversion exacte en millimes pour les montants) :
   - `supplier.matricule_fiscal`
   - `invoice_number`, `invoice_date`
   - `totals.total_ht_net`, `totals.total_fodec`, `totals.total_tva`, `totals.timbre_fiscal`, `totals.total_ttc`
   - `tva_breakdown` (taux, bases, montants TVA)
   - `Document Exact Match` : % de factures dont **tous** les champs critiques sont exacts.
3. **Cohérence arithmétique simple (en millimes entiers, sans `float`) :**
   - Équation globale : `| (HT_net + FODEC + TVA + timbre) - TTC | <= 5 millimes`.
   - Cohérence ventilation TVA : `| Σ(tva_breakdown.base_ht) - HT_net | <= 5 millimes` et `| Σ(tva_breakdown.tva_amount) - TVA | <= 5 millimes`.
   - Cohérence cascade FODEC/TVA par tranche : `| (base_ht + fodec_tranche) * taux_TVA - tva_amount | <= 5 millimes`.
   - **Taux d'erreurs silencieuses :** % de factures comportant une erreur d'extraction par rapport à la vérité terrain **mais** passant néanmoins les contrôles arithmétiques.

### 5.3 Livrables du script d'évaluation
Un script CLI unique (`python -m eval.evaluate ...`) consommant un endpoint OpenAI-compatible (`llama-server` local ou `vLLM`/Unsloth) et générant un rapport comparatif **Avant vs Après vs GGUF** en Markdown + JSON/CSV (global, par champ et par strate).

---

## 6. Composant 5 — Stockage et requêtage des extractions dans DuckDB

### 6.1 Base locale embarquée
- **Fichier unique :** `data/invoices.duckdb` (géré directement via le package Python `duckdb`, zéro serveur externe, strictement hors-Git via `.gitignore`).
- **Exactitude décimale en base :** tous les montants en millimes sont stockés en **`DECIMAL(12,3)`** (jamais en `FLOAT` ni `DOUBLE`).

### 6.2 Schéma relationnel minimal
- **Table principale `invoices` :**
  - **Clé primaire composite :** `PRIMARY KEY (file_hash, model_version)` — garantit l'idempotence des ré-ingestions (`UPSERT` / `INSERT OR REPLACE`) et permet de stocker puis comparer côte à côte plusieurs versions du VLM (ex. `qwen3-vl-4b-base`, `qwen3-vl-4b-qlora-bf16`, `qwen3-vl-4b-qlora-q8_0`) sur les mêmes documents.
  - **Colonnes clés :**
    - `file_hash VARCHAR`, `model_version VARCHAR`, `source_path VARCHAR`, `extracted_at TIMESTAMP`
    - `document_class VARCHAR`, `currency VARCHAR`, `is_handwritten BOOLEAN`, `is_out_of_scope BOOLEAN`, `out_of_scope_reason VARCHAR`
    - `supplier_name VARCHAR`, `supplier_mf VARCHAR`, `customer_name VARCHAR`, `customer_mf VARCHAR`
    - `invoice_number VARCHAR`, `invoice_date VARCHAR`, `invoice_month VARCHAR` (dérivé `YYYY-MM` si parsable)
    - `total_ht_brut DECIMAL(12,3)`, `remise_globale DECIMAL(12,3)`, `total_ht_net DECIMAL(12,3)`, `total_fodec DECIMAL(12,3)`, `total_tva DECIMAL(12,3)`, `timbre_fiscal DECIMAL(12,3)`, `total_ttc DECIMAL(12,3)`
    - `arithmetic_ok BOOLEAN`, `arithmetic_delta_millimes INTEGER`
    - `raw_json JSON` (archive fidèle de la sortie brute du VLM)
- **Table secondaire `invoice_lines`** *(présente car `lines[]` est inclus dans `InvoiceTN`)* :
  - **Clé primaire composite :** `PRIMARY KEY (file_hash, model_version, line_index)` (remplacée atomiquement lors de l'upsert du document parent).
  - **Colonnes clés :** `description VARCHAR`, `quantity DECIMAL(12,3)`, `unit_price_ht DECIMAL(12,3)`, `discount DECIMAL(12,3)`, `fodec_applicable BOOLEAN`, `tva_rate DECIMAL(5,2)`, `line_total_ht DECIMAL(12,3)`.

### 6.3 CLI d'ingestion et de requêtage SQL
- **CLI d'ingestion (`python -m invoice_tn.cli ingest <dossier> --model-version <tag>`) :**
  1. Parcourt les fichiers images/PDF du dossier, calcule `file_hash` (`SHA-256`) et applique le pré-traitement visuel unifié (`preprocess.py`).
  2. Appelle le VLM (`vlm_client.py`), valide la sortie via Pydantic `InvoiceTN` (`schema.py`) et calcule les indicateurs de cohérence arithmétique simple (`money.py`).
  3. Effectue un **upsert idempotent** dans `invoices` (avec `raw_json`) et `invoice_lines` dans `data/invoices.duckdb`.
- **CLI de requêtage (`python -m invoice_tn.cli query <preset>`) :**
  - `by-supplier-month` : totaux agrégés (`COUNT`, `SUM(total_ht_net)`, `SUM(total_tva)`, `SUM(total_ttc)` en `DECIMAL`) par fournisseur (`supplier_mf` / `supplier_name`) et par mois pour une `model_version` donnée.
  - `anomalies` : liste des factures en anomalie mathématique (`arithmetic_ok = FALSE` ou `ABS(arithmetic_delta_millimes) > 5`) avec détail des montants et de l'écart en millimes.
  - `compare-models --v1 <tag1> --v2 <tag2>` : comparaison SQL sur les `file_hash` communs entre deux `model_version` (taux d'accord sur MF / n° facture / TTC, évolution du nombre d'anomalies arithmétiques, liste des divergences).

---

## 7. Structure cible du dépôt

```text
fiscalite-tn/
├── SPEC.md                     # Spécification ML (ce document)
├── AGENTS.md                   # Invariants ML et techniques
├── pyproject.toml              # Dépendances Python minimalistes (pydantic, duckdb, ...)
├── src/
│   └── invoice_tn/
│       ├── schema.py           # Modèle Pydantic v2 InvoiceTN + JSON Schema
│       ├── money.py            # Parseur et arithmétique exacte en millimes (int/Decimal)
│       ├── preprocess.py       # Rastérisation PDF -> PNG (200-300 DPI), EXIF, deskew, SHA-256
│       ├── vlm_client.py       # Client HTTP OpenAI-compatible (llama-server / vLLM) + prompt
│       ├── db.py               # Gestion DuckDB (data/invoices.duckdb, DECIMAL(12,3), upsert, requêtes)
│       └── cli.py              # CLI d'ingestion batch et de requêtage SQL prédéfini
├── synthetic/
│   ├── generator.py            # Génération de données + vérité terrain en millimes
│   ├── render.py               # Rendu HTML/CSS -> Playwright -> PNG
│   ├── augment.py              # Dégradations visuelles (Augraphy / OpenCV)
│   └── templates/              # 15-20 templates HTML/CSS (FR, FR/AR, multi-pages, manuscrit)
├── notebooks/
│   ├── 01_generate_dataset.ipynb
│   ├── 02_train_qlora.ipynb
│   ├── 03_eval_bench.ipynb
│   └── 04_export_gguf.ipynb
├── eval/
│   ├── metrics.py              # Exact Match par champ, cohérence arithmétique, erreurs silencieuses
│   └── evaluate.py             # Script CLI de benchmark comparatif (avant/après/GGUF)
├── tests/                      # Tests pytest (schéma, millimes, cohérence, DuckDB, générateur)
└── data/                       # HORS-GIT (.gitignore) : golden_set/, synthetic/, reports/, invoices.duckdb
```

---

## 8. Feuille de route (5 étapes)

1. **Étape 1 — Schéma `InvoiceTN` & utilitaires :** `schema.py`, `money.py`, `preprocess.py`, `vlm_client.py` + tests unitaires `pytest`.
2. **Étape 2 — Stockage & CLI DuckDB :** `db.py` (`invoices` + `invoice_lines`, `DECIMAL(12,3)`, upsert idempotent `(file_hash, model_version)`) et `cli.py` (`ingest` + `query` prédéfinis) + tests `pytest`.
3. **Étape 3 — Générateur synthétique dégradé :** 15–20 templates HTML/CSS (FR, FR/AR, multi-pages, carnets manuscrits) + Playwright + Augraphy/OpenCV + export archive Colab.
4. **Étape 4 — Évaluation baseline :** `eval/evaluate.py` + `eval/metrics.py` et mesure zero-shot de `Qwen3-VL-4B-Instruct` avant fine-tuning.
5. **Étape 5 — Fine-tuning Colab Pro & benchmark final :** 4 notebooks résilients (Unsloth QLoRA vision+LLM → export GGUF `Q8_0`/`Q4_K_M` + `mmproj`), ingestion comparative dans DuckDB et rapport avant/après fine-tuning.
