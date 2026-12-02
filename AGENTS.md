# AGENTS.md — Invariants ML et techniques (`fiscalite-tn`)

Ce fichier définit les règles **non négociables** extraites de [`SPEC.md`](./SPEC.md). Tout agent ou développeur intervenant sur ce dépôt doit les respecter strictement.

---

## 1. Invariants de périmètre (projet ML pur)

- **Objectif unique :** entraîner et évaluer un VLM compact (`Qwen3-VL-4B-Instruct`) pour extraire en JSON (`InvoiceTN`) les champs imprimés/écrits d'une facture tunisienne.
- **5 composants uniquement :** (1) schéma `InvoiceTN` + utilitaires (`src/invoice_tn/`), (2) générateur synthétique dégradé (`synthetic/`), (3) notebooks Colab Pro (`notebooks/`), (4) script d'évaluation avant/après (`eval/`), (5) stockage/requêtage analytique DuckDB (`src/invoice_tn/db.py`, `src/invoice_tn/cli.py`, `data/invoices.duckdb`). Ne jamais réintroduire de logique comptable, d'export ERP, d'interface web applicative ou de serveur de base de données externe.
- **Périmètre documentaire :** factures tunisiennes A4/A5 en TND (imprimé FR, bilingue FR/AR RTL, carnets pré-imprimés manuscrits), **1 à 3 pages** max, règle stricte **`1 fichier = 1 facture`**.
- **Rejet propre (`OUT_OF_SCOPE`) :** les Avoirs (montants négatifs), Devis, Bons de Livraison, tickets thermiques 80mm, documents `> 3` pages, devises ≠ `TND` et taxes non supportées doivent être balisés `is_out_of_scope = true` avec `out_of_scope_reason` explicite.

---

## 2. Invariants schéma `InvoiceTN` et arithmétique en millimes

- **Extraction pure par le VLM :** le VLM recopie strictement ce qui est visible sur l'image (montants en **chaînes décimales exactes à 3 décimales**, ex. `"1191.000"`, ou `null` si absent). Il ne calcule jamais de totaux et ne corrige jamais une erreur imprimée.
- **Zéro `float` pour les montants côté Python et SQL :**
  - Côté Python (`money.py`, générateur, évaluateur, ingestion) : utiliser exclusivement des **millimes entiers (`int`, `1 TND = 1000 millimes`)** ou `Decimal("0.001")`.
  - Côté DuckDB (`data/invoices.duckdb`) : tous les montants en millimes dans `invoices` et `invoice_lines` doivent utiliser le type exact **`DECIMAL(12,3)`** (jamais `FLOAT` ni `DOUBLE`).
- **Idempotence et comparabilité DuckDB :** la table `invoices` utilise impérativement la clé primaire composite **`(file_hash, model_version)`** (avec upsert idempotent et conservation de la sortie brute VLM dans `raw_json JSON`), et la table secondaire `invoice_lines` (si les lignes sont extraites) est remplacée atomiquement pour le couple `(file_hash, model_version)`. Le fichier `data/invoices.duckdb` reste strictement hors-Git.
- **Cohérence fiscale de référence (générateur + évaluateur) :**
  - Remises ligne et remise globale prises en compte avant FODEC/TVA.
  - **Cascade FODEC → TVA :** lorsque le FODEC (`1%`) s'applique, la TVA (`0%`, `7%`, `13%`, `19%`) s'applique sur `HT_net + FODEC` (jamais sur `HT_net` seul).
  - Droit de timbre fiscal : `1.000 DT` (`1000` millimes) par défaut (variations `0.600` / `0.000` supportées).
  - Tolérance de cohérence arithmétique ERP : `±5` millimes (`|calculé - extrait| <= 5`).

---

## 3. Invariants pipeline visuel, données et confidentialité

- **Pipeline visuel unifié :** tous les PDF (natifs et scannés) sont rastérisés en PNG haute résolution (200–300 DPI) + normalisation EXIF/deskew avant passage au VLM. Ne pas introduire de second parseur texte PDF divergent.
- **Rendu synthétique arabe & manuscrit :** génération via **HTML/CSS → Playwright (Chromium)** + dégradations **Augraphy / OpenCV** (cachets humides, perspective smartphone, ombres, papier carbone), avec montants calculés exclusivement en millimes exacts.
- **Split anti-overfitting :** la séparation `train` / `val` / `test_ood` du dataset synthétique doit être effectuée **strictement par template visuel** (aucun template partagé entre train et val/test).
- **Confidentialité absolue du Golden Set :** les vraies factures (`data/golden_set/`) et tout fichier de `data/` sont **strictement hors-Git** (`.gitignore`) et **jamais injectés dans le train set**.

---

## 4. Invariants Colab Pro, VLM et évaluation

- **Modèle & fine-tuning :** `Qwen3-VL-4B-Instruct` avec **Unsloth QLoRA** en entraînant les **couches vision + projecteur + LLM**.
- **Résilience Colab Pro :**
  - Ne jamais lire des milliers de PNG un par un sur Google Drive FUSE : stocker une archive unique (`.tar`/`.parquet`) sur Drive et la copier sur le SSD local `/content` au démarrage.
  - Sauvegarder les checkpoints de manière incrémentale sur Drive avec reprise automatique (`resume_from_checkpoint=True`).
- **Client d'inférence découplé :** `src/invoice_tn/vlm_client.py` utilise une unique interface HTTP OpenAI-compatible (`llama-server` GGUF en local par défaut, `vLLM`/Unsloth interchangeable sans modifier le code d'évaluation).
- **Évaluation rigoureuse avant/après :**
  - Toujours comparer **Base (zero-shot) vs Fine-tuné BF16 vs Fine-tuné GGUF (`Q8_0` / `Q4_K_M`)** afin de détecter toute régression liée à la quantisation.
  - Toujours ventiler les scores sur les **5 strates** (FR propre, FR/AR, photo dégradée, multi-pages, manuscrit) et suivre le **taux d'erreurs silencieuses** en plus de l'`Exact Match` par champ critique et de la cohérence arithmétique.
- **Tests obligatoires :** toute modification de `schema.py`, `money.py`, `db.py`, du générateur synthétique ou de `eval/metrics.py` doit être couverte par des tests unitaires `pytest`.
