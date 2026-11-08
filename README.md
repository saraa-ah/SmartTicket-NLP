# Smart Ticket Routing & Priority Classification Using NLP

## Overview

**SmartTicket-NLP** is a collaborative Natural Language Processing (NLP) project designed to automatically categorize customer support tickets and predict urgency from customer-written inquiries. Using ticket text (`body` and supporting `subject` context), the pipeline prepares data to predict the responsible support department (`queue`) and ticket urgency (`priority`).

---

## Objectives

- **Automated Ticket Routing:** Classify incoming support requests into 10 target departmental queues (`queue`).
- **Priority Prediction:** Predict ticket urgency across 3 priority levels (`low`, `medium`, `high`).
- **Source Traceability:** Preserve complete lineage back to the raw dataset via zero-indexed record identifiers (`source_row_id`).
- **English Language Filtering:** Filter likely English customer-written tickets into a clean baseline dataset while preserving original column values untouched for downstream preprocessing.

---

## Repository Structure

```text
SmartTicket-NLP/
├── Data/
│   ├── Processed/
│   │   └── sara/
│   │       └── english_candidates.csv                 # Filtered English tickets (19,371 rows, 23 cols)
│   └── rowdata.csv                                    # Raw multilingual dataset (28,587 rows, 16 cols)
├── EDA/                                               # Exploratory Data Analysis
│   └── .gitkeep
├── Evaluation/                                        # Model Evaluation & Metrics
│   └── .gitkeep
├── Feature Engineering/                               # Text Vectorization & Embeddings
│   └── .gitkeep
├── Models/                                            # Trained Models & Architectures
│   └── .gitkeep
├── Preprocessing/                                     # Preprocessing & Language Filtering
│   ├── __init__.py
│   ├── language_filtering_sara.py                     # Sequential Lingua language filtering & data inspection
│   ├── validate_language_filtering.py                 # Integrity verification & stratified sample scoring
│   └── .gitkeep
├── Reports/                                           # Data Inspection & Validation Reports
│   ├── sara/
│   │   ├── archive/
│   │   │   └── project_validation_report_legacy.md    # Archived report from an older 25-column pipeline
│   │   ├── language_filtering_report.md               # Current handoff & data inspection report
│   │   ├── language_validation_results.md             # Sample-based validation metrics (200-row sample)
│   │   └── language_validation_sample.csv             # Stratified validation sample (100 accepted, 100 excluded)
│   └── .gitkeep
├── .gitignore
├── README.md                                          # Project documentation & handoff guide
└── requirements.txt                                   # Core Python dependencies
```

---

## Dataset & Schema Specifications

### 1. Raw Dataset (`Data/rowdata.csv`)

- **Total Records:** `28,587` rows
- **Original Columns (`16`):** `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1`, `tag_2`, `tag_3`, `tag_4`, `tag_5`, `tag_6`, `tag_7`, `tag_8`
- **SHA-256 Checksum:**
  - Canonical LF byte stream (recorded in `Reports/sara/language_filtering_report.md`): `bc5061217353110d36be423f25cdc515d16996b54aa845243553c6ff330893c2`
  - Windows `CRLF` working-tree checkout (`core.autocrlf=true`): `07f2268c5672e4a4f548f4ab1fd3fa43e76fb8511c432f3857f37c0993aed485`
- **Raw Data Inspection Summary:**
  - Blank or whitespace-only `body` values: `0`
  - Duplicate complete rows, duplicate `body` values, or duplicate `(subject, body)` pairs: `0`
  - Missing values occur only in `subject` (`3,838` / `13.43%`), `answer` (`7` / `0.02%`), and `tag_2`–`tag_8` (`13` to `28,022` rows). Critical fields (`body`, `queue`, `priority`, `type`, `language`, `version`, `tag_1`) have `0` missing values.

### 2. Classification Targets

1. **`queue` (10 classes):** `Technical Support`, `Product Support`, `Customer Service`, `IT Support`, `Billing and Payments`, `Returns and Exchanges`, `Service Outages and Maintenance`, `Sales and Pre-Sales`, `Human Resources`, `General Inquiry`.
2. **`priority` (3 classes):** `low`, `medium`, `high`.

### 3. Processed Output (`Data/Processed/sara/english_candidates.csv`)

`Preprocessing/language_filtering_sara.py` processes all `28,587` tickets sequentially using `lingua-language-detector` (`LanguageDetectorBuilder.from_all_spoken_languages()`). Primary evidence is the customer-written `body`, while `subject` is used only to support short or borderline bodies. Substantial non-Latin scripts ($\ge 3$ non-Latin alphabetic characters in `body`) and confident non-English bodies are excluded.

- **Language Filtering Partition (`28,587` total rows):**
  - **`ENGLISH_CANDIDATE`:** `19,371` rows (`67.76%`) — exported to `Data/Processed/sara/english_candidates.csv` (`confident_body`: `19,327`, `subject_supports_body`: `41`, `confident_short_body`: `2`, `supported_by_combined_text`: `1`).
  - **`EXCLUDED_NON_ENGLISH`:** `8,883` rows (`31.07%`) — counted in the report, not exported (`confident_other_language`: `8,883`).
  - **`EXCLUDED_UNCERTAIN`:** `333` rows (`1.16%`) — counted in the report, not exported (`weak_english_evidence`: `300`, `ambiguous_language`: `33`).
- **Single CSV Export Policy:** Only `Data/Processed/sara/english_candidates.csv` and `Reports/sara/language_filtering_report.md` are generated by the filtering script. The current pipeline does **not** export `manual_review.csv` or separate excluded-record CSVs.
- **Output Schema (`23` columns total):**
  - **16 Original Raw Columns:** Preserved untouched with identical values.
  - **7 Added Metadata Columns:**
    1. `source_row_id` — zero-indexed row position from `Data/rowdata.csv` (unique and strictly increasing in `[1, 28586]` across the `19,371` exported rows).
    2. `predicted_language` — ISO 639-1 language code predicted for `body` (`en`: `19,370`, `de`: `1` borderline row retained via combined `subject + body` evidence).
    3. `detection_confidence` — top Lingua confidence score for `body` in `[0, 1]`.
    4. `english_confidence` — Lingua confidence score for English on `body` in `[0, 1]`.
    5. `language_filter_category` — always `ENGLISH_CANDIDATE` in the exported CSV.
    6. `filter_reason` — decision rule (`confident_body`, `subject_supports_body`, `confident_short_body`, or `supported_by_combined_text`).
    7. `detection_evidence` — text field(s) used for the acceptance decision (`body`: `19,329`, `body+subject`: `42`).

---

## Setup & Execution

### 1. Environment Setup

Python 3.10+ is required. Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 2. Run the Language Filtering Pipeline

Run the sequential language-filtering script from the repository root:

```bash
python Preprocessing/language_filtering_sara.py
```

The script automatically locates `Data/rowdata.csv`, evaluates each row sequentially (logging progress every `5,000` rows), runs its 6 internal integrity checks, and writes:
- `Data/Processed/sara/english_candidates.csv` (`19,371` rows, `23` columns)
- `Reports/sara/language_filtering_report.md`

---

## Validation & Quality Assurance

Validation in this project is separated into two distinct levels: **deterministic internal data-integrity checks** over the full dataset and **sample-based language-classification evaluation** on a stratified 200-ticket sample.

### 1. Internal Data-Integrity Checks (6 Automated Checks)

During execution, `Preprocessing/language_filtering_sara.py` enforces 6 internal invariant checks before writing outputs (documented in `Reports/sara/language_filtering_report.md`):
1. **Every input row classified once:** Output row count before filtering equals `28,587` and `source_row_id` is unique.
2. **Category totals match input:** `19,371 + 8,883 + 333 = 28,587`.
3. **English export contains English candidates only:** `100%` of exported rows have `language_filter_category == "ENGLISH_CANDIDATE"`.
4. **All original values preserved:** All `16` original columns in `english_candidates.csv` match the corresponding rows in `Data/rowdata.csv`.
5. **Confidence scores within `[0, 1]`:** All `detection_confidence` values lie in `[0.0, 1.0]`.
6. **Original raw file unchanged:** Raw dataset `SHA-256` checksum before and after execution is identical.

### 2. Sample-Based Language Validation (`Preprocessing/validate_language_filtering.py`)

`Preprocessing/validate_language_filtering.py` provides a two-step workflow (`prepare` and `score`) to audit classification quality against human review:

- **Step A — Verify integrity, check code/output consistency, and generate a sample (`prepare`):**
  ```bash
  python Preprocessing/validate_language_filtering.py prepare
  ```
  *Note: Running `prepare` re-executes `classify()` across all `28,587` rows to verify that `Data/Processed/sara/english_candidates.csv` matches the current code, and overwrites `Reports/sara/language_validation_sample.csv` with a fresh stratified sample (`100` accepted + `100` excluded rows, `SEED = 42`) and blank `manual_label` values.*

- **Step B — Compute sample and weighted dataset-level metrics (`score`):**
  ```bash
  python Preprocessing/validate_language_filtering.py score
  ```
  Reads the manually annotated `manual_label` column (`1` = English, `0` = Non-English, `?` = Uncertain) in `Reports/sara/language_validation_sample.csv` and generates `Reports/sara/language_validation_results.md`.

- **Current Sample Validation Summary (`Reports/sara/language_validation_results.md`):**
  - **Sample size:** `200` stratified records (`100` predicted English, `100` predicted Non-English; `200` reviewed, `0` uncertain).
  - **Confusion Matrix:** `TP = 100`, `FP = 0`, `FN = 1`, `TN = 99`.
  - **Unweighted Stratified Sample Metrics:** Accuracy `99.50%`, Precision `100.00%`, Recall `99.01%`, F1-score `99.50%`.
  - **Estimated Dataset-Level Metrics (weighted by class group sizes):** Accuracy `99.68%`, Precision `100.00%`, Recall `99.53%`, F1-score `99.76%`.
  - *Methodological note:* Dataset-level percentages are statistical estimates extrapolated from the 200-row stratified sample, not full-population ground-truth labels.

---

## Next-Stage Handoff Instructions

1. **Input Dataset:** Downstream preprocessing and feature engineering stages must read `Data/Processed/sara/english_candidates.csv` (`19,371` rows, `23` columns), **not** `Data/rowdata.csv`.
2. **Traceability:** Retain `source_row_id` in all downstream tables so predictions and errors can be traced back to the original rows in `Data/rowdata.csv`.
3. **Missing Values & Duplicates:** Missing values (such as `subject` with `3,838` missing values in raw data / `2,634` in `english_candidates.csv`, and `tag_*` columns) and text cleaning were intentionally left unmodified during language filtering; handle them in the next preprocessing stage and write outputs to a separate stage/member folder under `Data/Processed/`.
4. **Target & Feature Separation:** Keep `queue` and `priority` strictly as target labels. Never use `answer` (support agent reply) as customer complaint input text.

---

## Historical Archive Note

- `Reports/sara/archive/project_validation_report_legacy.md` is an archived QA report from an earlier pipeline iteration (`19,319` English candidates, `460` `manual_review.csv` rows, `25` columns, and a legacy `tests/test_sara_integration.py` suite). It is preserved for historical context only and does not apply to the current `23`-column implementation.
