# Independent Preprocessing Validation Report

*Generated automatically by `Preprocessing/Validate_Preprocessing_Hadeel.py` on 2026-11-12 12:28:48. The script reads the final files, never changes them, and does not import the Stage 4 script.*

## 1. Summary

**80 PASS, 2 WARNING, 0 FAIL.** Overall: **PASSED WITH WARNINGS**.

A FAIL stops the phase (exit code 1). A WARNING is a documented limitation, not a proof of error.

## 2. All Checks

| Check | Result | Detail |
|---|---|---|
| Stage 3 input file exists (exact name text_cleaning_processed.csv.gz) | PASS | Data/Processed/text_cleaning_processed.csv.gz |
| train: exactly one dataset file exists (.csv or .csv.gz) | PASS | Data/Processed/train_Hadeel.csv.gz |
| test: exactly one dataset file exists (.csv or .csv.gz) | PASS | Data/Processed/test_Hadeel.csv |
| No validation dataset file exists | PASS | none |
| Stage 4 report exists | PASS | Reports/Dataset_Preparation_Hadeel.md |
| train: file can be read with pandas | PASS | 15,497 rows, 31 columns |
| test: file can be read with pandas | PASS | 3,874 rows, 31 columns |
| train: schema = Stage 3 columns + tokens, lemmatized_text, processed_text, group_id, label_conflict_group | PASS | 31 columns |
| test: schema = Stage 3 columns + tokens, lemmatized_text, processed_text, group_id, label_conflict_group | PASS | 31 columns |
| Train and test have identical schemas | PASS |  |
| Record counts: train + test = Stage 3 rows | PASS | 15,497 + 3,874 vs 19,371 |
| source_row_id unique within train | PASS |  |
| source_row_id unique within test | PASS |  |
| Train and test share no source_row_id | PASS | 0 shared |
| All Stage 3 records accounted for | PASS |  |
| All original Stage 3 columns unchanged (values compared by source_row_id) | PASS |  |
| Labels unchanged (queue, priority) | PASS |  |
| train: no NaN or non-text values in text columns after loading | PASS | 0 bad values |
| train: queue values valid | PASS | [] |
| train: priority values valid | PASS | [] |
| test: no NaN or non-text values in text columns after loading | PASS | 0 bad values |
| test: queue values valid | PASS | [] |
| test: priority values valid | PASS | [] |
| Empty subjects stay empty strings (same count as Stage 3) | PASS | 2,634 vs 2,634 |
| cleaned_text never empty | PASS |  |
| train: processed_text is never empty | PASS | 0 empty rows |
| train: tokens: valid non-empty JSON arrays of non-blank strings | PASS |  |
| train: lemmatized_text token count equals tokens count | PASS |  |
| train: lemmatized_text/processed_text use single spaces | PASS |  |
| train: protected words kept with exact counts (negation, modality, urgency, domain terms) | PASS | 41,781 tokens checked, no mismatch |
| train: negation words preserved | PASS | 2,310 negation tokens |
| train: urgency word 'serious' preserved | PASS | 106 in tokens, 106 in processed_text |
| train: anonymisation placeholders preserved | PASS | all counts equal |
| test: processed_text is never empty | PASS | 0 empty rows |
| test: tokens: valid non-empty JSON arrays of non-blank strings | PASS |  |
| test: lemmatized_text token count equals tokens count | PASS |  |
| test: lemmatized_text/processed_text use single spaces | PASS |  |
| test: protected words kept with exact counts (negation, modality, urgency, domain terms) | PASS | 10,579 tokens checked, no mismatch |
| test: negation words preserved | PASS | 519 negation tokens |
| test: urgency word 'serious' preserved | PASS | 32 in tokens, 32 in processed_text |
| test: anonymisation placeholders preserved | PASS | all counts equal |
| train share close to 80% | PASS | 15,497 rows = 80.00% |
| test share close to 20% | PASS | 3,874 rows = 20.00% |
| queue: train/test class-share gap <= 1.0 pp | PASS | max gap 0.04 pp |
| queue: train/test class-share gap <= 3.0 pp (critical) | PASS | max gap 0.04 pp |
| test: every queue class present | PASS | all classes present |
| priority: train/test class-share gap <= 1.0 pp | PASS | max gap 0.03 pp |
| priority: train/test class-share gap <= 3.0 pp (critical) | PASS | max gap 0.03 pp |
| test: every priority class present | PASS | all classes present |
| train: every queue x priority combination present | PASS | 0 missing |
| test: every queue x priority combination present | PASS | 0 missing |
| smallest test queue x priority cell >= 10 | WARNING | smallest test cell = 8 rows (per-cell metrics will be unstable) |
| No exact duplicate cleaned_text across train/test | PASS | 0 shared |
| No exact duplicate cleaned_body across train/test | PASS | 0 shared |
| No group_id appears in both train and test | PASS | 0 shared groups |
| group_id is a stable id: it equals the smallest source_row_id of its group | PASS |  |
| Largest group <= 5% of all rows | PASS | largest group 201 rows; 10,366 groups |
| label_conflict_group flag is consistent with the labels in each group | PASS | 145 groups with different labels |
| Conflicting-label groups are not split across train/test | PASS | 0 split groups |
| Residual similarity V1 word unigrams, cleaned_text: share of test rows >= 0.90 is <= 1% | PASS | 0 rows (0.00%); max 0.727 |
| Residual similarity V1 word unigrams, cleaned_text: no test row >= 0.95 | PASS | 0 rows |
| Residual similarity V2 word 1-2-grams, cleaned_body: share of test rows >= 0.90 is <= 1% | PASS | 0 rows (0.00%); max 0.781 |
| Residual similarity V2 word 1-2-grams, cleaned_body: no test row >= 0.95 | PASS | 0 rows |
| Residual similarity V3 char 3-5-grams, cleaned_body: share of test rows >= 0.90 is <= 1% | PASS | 1 rows (0.03%); max 0.961 |
| Residual similarity V3 char 3-5-grams, cleaned_body: no test row >= 0.95 | WARNING | 1 rows |
| Residual similarity V4 word unigrams, processed_text: share of test rows >= 0.90 is <= 1% | PASS | 0 rows (0.00%); max 0.700 |
| Residual similarity V4 word unigrams, processed_text: no test row >= 0.95 | PASS | 0 rows |
| Reproducibility manifest found in Reports/Dataset_Preparation_Hadeel.md | PASS |  |
| Manifest records random seed, folds and grouping configuration | PASS | seed=42, folds=5, test_fold=0 |
| Test share matches the recorded split configuration (1 / n_folds) | PASS | expected about 20.00% |
| Manifest records Python and package versions | PASS |  |
| Input SHA-256 in manifest matches the Stage 3 file | PASS |  |
| train: filename in manifest matches the file on disk | PASS | Data/Processed/train_Hadeel.csv.gz vs Data/Processed/train_Hadeel.csv.gz |
| train: SHA-256 in manifest matches the file on disk | PASS |  |
| train: row count in manifest matches | PASS | 15497 vs 15497 |
| test: filename in manifest matches the file on disk | PASS | Data/Processed/test_Hadeel.csv vs Data/Processed/test_Hadeel.csv |
| test: SHA-256 in manifest matches the file on disk | PASS |  |
| test: row count in manifest matches | PASS | 3874 vs 3874 |
| Installed package versions equal those recorded when the datasets were built | PASS | identical |
| train: file format follows the 25 MiB rule | PASS | .csv.gz expands to 47.07 MiB |
| test: file format follows the 25 MiB rule | PASS | plain .csv is 11.91 MiB |
| Validation did not modify the datasets (hashes identical before and after) | PASS |  |

## 3. Residual Near-Duplicate Similarity (independent measures)

Each test row is compared with every train row; the table counts test rows whose most similar train row reaches each threshold. These measures differ from the ones used to build the groups. Zero similarity is neither expected nor claimed: tickets in this dataset follow templates.

| Measure | >= 0.60 | >= 0.70 | >= 0.80 | >= 0.90 | >= 0.95 | Max |
|---|---|---|---|---|---|---|
| V1 word unigrams, cleaned_text | 365 (9.42%) | 10 (0.26%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0.727 |
| V2 word 1-2-grams, cleaned_body | 26 (0.67%) | 6 (0.15%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0.781 |
| V3 char 3-5-grams, cleaned_body | 715 (18.46%) | 64 (1.65%) | 12 (0.31%) | 1 (0.03%) | 1 (0.03%) | 0.961 |
| V4 word unigrams, processed_text | 752 (19.41%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0.700 |

## Train/Test queue distribution

| queue | train % | test % | gap (pp) |
|---|---|---|---|
| Technical Support | 29.43 | 29.43 | 0.0 |
| Product Support | 18.49 | 18.51 | 0.01 |
| Customer Service | 14.67 | 14.66 | 0.01 |
| IT Support | 11.99 | 12.0 | 0.01 |
| Billing and Payments | 9.8 | 9.81 | 0.01 |
| Returns and Exchanges | 5.13 | 5.14 | 0.01 |
| Service Outages and Maintenance | 4.05 | 4.05 | 0.01 |
| Sales and Pre-Sales | 2.98 | 2.97 | 0.01 |
| Human Resources | 2.08 | 2.04 | 0.04 |
| General Inquiry | 1.38 | 1.39 | 0.01 |

## Train/Test priority distribution

| priority | train % | test % | gap (pp) |
|---|---|---|---|
| medium | 40.52 | 40.5 | 0.02 |
| high | 38.84 | 38.87 | 0.03 |
| low | 20.64 | 20.62 | 0.01 |

## Queue x Priority counts per split

| queue | priority | train | test |
|---|---|---|---|
| Billing and Payments | high | 458 | 115 |
| Billing and Payments | low | 332 | 83 |
| Billing and Payments | medium | 729 | 182 |
| Customer Service | high | 418 | 104 |
| Customer Service | low | 783 | 196 |
| Customer Service | medium | 1072 | 268 |
| General Inquiry | high | 33 | 8 |
| General Inquiry | low | 125 | 31 |
| General Inquiry | medium | 56 | 15 |
| Human Resources | high | 36 | 9 |
| Human Resources | low | 158 | 39 |
| Human Resources | medium | 128 | 31 |
| IT Support | high | 887 | 222 |
| IT Support | low | 170 | 43 |
| IT Support | medium | 801 | 200 |
| Product Support | high | 843 | 211 |
| Product Support | low | 557 | 139 |
| Product Support | medium | 1466 | 367 |
| Returns and Exchanges | high | 174 | 44 |
| Returns and Exchanges | low | 304 | 76 |
| Returns and Exchanges | medium | 317 | 79 |
| Sales and Pre-Sales | high | 85 | 21 |
| Sales and Pre-Sales | low | 163 | 41 |
| Sales and Pre-Sales | medium | 214 | 53 |
| Service Outages and Maintenance | high | 440 | 111 |
| Service Outages and Maintenance | low | 77 | 19 |
| Service Outages and Maintenance | medium | 110 | 27 |
| Technical Support | high | 2645 | 661 |
| Technical Support | low | 529 | 132 |
| Technical Support | medium | 1387 | 347 |

## Environment

- Python 3.14.4 on Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43
- Packages: {"numpy": "2.5.3", "scipy": "1.18.1", "pandas": "3.0.5", "scikit-learn": "1.9.1", "spacy": "3.8.18", "en_core_web_sm": "3.8.0"}
