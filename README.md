# Smart Ticket Routing & Priority Classification Using NLP

## Overview

**SmartTicket-NLP** is an enterprise-grade Natural Language Processing (NLP) system designed to automatically categorize customer support tickets and predict urgency. By analyzing customer inquiries, the pipeline predicts the responsible support department (`queue`) and ticket priority (`priority`), reducing manual triage overhead and accelerating customer resolution times.

---

## Objectives

- **Automated Ticket Routing:** Classify incoming support requests into 10 target departmental queues.
- **Priority Prediction:** Accurately infer ticket urgency (Low, Medium, High).
- **Quality Assurance & Traceability:** Maintain complete lineage tracing back to the raw source data via primary keys (`source_row_id`).
- **High-Precision Language Filtering:** Filter high-confidence English tickets to establish clean training baselines.

---

## Repository Structure

```text
SmartTicket-NLP/
├── Data/
│   ├── Processed/
│   │   ├── sara/
│   │   │   ├── english_candidates.csv      # High-confidence English tickets (19,319 rows)
│   │   │   └── manual_review.csv           # Ambiguous/short/disagreement queue (460 rows)
│   │   └── .gitkeep
│   └── rowdata.csv                         # Canonical raw dataset (28,587 rows, 16 cols)
├── EDA/                                    # Exploratory Data Analysis
│   └── .gitkeep
├── Evaluation/                             # Model Evaluation & Metrics
│   └── .gitkeep
├── Feature Engineering/                    # Text Vectorization & Embeddings
│   └── .gitkeep
├── Models/                                 # Trained Models & Architectures
│   └── .gitkeep
├── Preprocessing/                          # Preprocessing & Data Cleaning
│   ├── __init__.py
│   ├── language_filtering_sara.py          # Multiprocessed Lingua language detector
│   └── .gitkeep
├── Reports/                                # Integration & Data Auditing Reports
│   ├── sara/
│   │   ├── language_filtering_report.md    # Sara's handoff & validation metrics
│   │   ├── project_validation_report.md    # QA & release readiness report
│   │   └── sara_language_filtering_integration.md # Technical integration audit
│   └── .gitkeep
├── tests/                                  # Automated Quality Assurance Tests
│   ├── __init__.py
│   └── test_sara_integration.py            # 10/10 automated regression & integrity tests
├── README.md                               # Project documentation & onboarding guide
└── requirements.txt                        # Core runtime dependencies
```

---

## Dataset & Schema Specifications

### Raw Dataset

- **Location:** `Data/rowdata.csv`
- **Total Records:** 28,587 rows
- **Raw Columns (16):** `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1`, `tag_2`, `tag_3`, `tag_4`, `tag_5`, `tag_6`, `tag_7`, `tag_8`
- **Integrity Checksum (SHA-256):** `bc5061217353110d36be423f25cdc515d16996b54aa845243553c6ff330893c2`

### Classification Targets

1. **`queue` (10 classes):** Technical Support, Product Support, Customer Service, IT Support, Billing and Payments, Returns and Exchanges, Service Outages and Maintenance, Sales and Pre-Sales, Human Resources, General Inquiry.
2. **`priority` (3 classes):** `low`, `medium`, `high`.

### Processed Subsets (`Data/Processed/sara/`)

The language filtering stage evaluates customer-written complaint text (`body` and `subject`) using Lingua:
- **`english_candidates.csv`:** 19,319 high-confidence English records for downstream preprocessing and modeling.
- **`manual_review.csv`:** 460 records flagged for human review (short text, low confidence, mixed language, or subject-body language disagreement).
- **Excluded Non-English:** 8,808 records correctly partitioned out of the English modeling set.
- **Output Schema (25 columns):** 16 original raw columns + `source_row_id` (zero-indexed raw row identifier) + 8 audit metadata fields (`predicted_language`, `detection_confidence`, `language_filter_category`, `review_reason`, `subject_language`, `subject_confidence`, `subject_body_disagreement`, `is_code_switched`).

---

## Quickstart & Execution

### 1. Environment Setup

Python 3.10+ is required. Install project dependencies:

```bash
pip install -r requirements.txt
```

### 2. Execute Language Filtering Pipeline

Run Sara's multiprocessing language filtering pipeline:

```bash
python Preprocessing/language_filtering_sara.py
```

The script automatically detects the raw dataset, processes tickets across CPU cores, writes `english_candidates.csv` and `manual_review.csv` to `Data/Processed/sara/`, and updates the comprehensive markdown audit report in `Reports/sara/language_filtering_report.md`.

### 3. Run Automated Tests

Execute the self-contained verification suite:

```bash
python -m unittest tests/test_sara_integration.py
```

All 10 integration and mathematical invariant tests will execute in under 1 second:
- Raw dataset SHA-256 and immutability
- Total row conservation ($19,319 + 460 + 8,808 = 28,587$)
- Disjoint partitioning and category purity
- Monotonic source row ID mapping and boundary validation
- Target label invariance (`queue` and `priority` 100% bitwise match)
- 25-column output schema validation
- Golden sequence cryptographic hash validation

---

## Data Attribution & Licensing

### Dataset Attribution
- **Dataset Title:** Customer Support Ticket Dataset (Multilingual)
- **Source:** Open-source customer service ticketing benchmark data.
- **Characteristics:** Synthesized enterprise IT, billing, and customer service inquiries containing subject lines, customer complaint bodies, agent responses, priority levels, and category assignments.

### Code License
The codebase, preprocessing scripts, and tests within this repository are distributed under the **MIT License**.
