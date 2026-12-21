# Preprocessing Report (automatic)

_Generated automatically by `generate_reports.py` on 2026-12-21 22:33:54 Jordan Standard Time. All values are computed from the files listed under **Sources**; nothing is hard-coded._

**Sources**
- `Reports/Auto/preprocessing_stage_counts.csv`
- `Data/rowdata.csv`

## Dataset size after each stage

| stage | file | rows | columns | missing_cells | duplicate_source_row_id |
|---|---|---|---|---|---|
| Stage 0 - raw dataset (Hadeel, acquisition) | Data/rowdata.csv | 28,587 | 16 | 98,376 | n/a |
| Stage 1 - language filtering (Sara) | Rerun_Results/Data/Processed/english_candidates_Sara.csv | 19,371 | 23 | 66,481 | 0 |
| Stage 2 - duplicates & missing values (Remas) | Rerun_Results/Data/Processed/duplicates_missing_processed_Remas.csv | 19,371 | 23 | 66,481 | 0 |
| Stage 3 - text cleaning (Safa) | Rerun_Results/Data/Processed/text_cleaning_processed_Safa.csv.gz | 19,371 | 26 | 69,115 | 0 |
| Stage 4 - dataset preparation: train split (Hadeel) | Rerun_Results/Data/Processed/train_Hadeel.csv.gz | 15,497 | 31 | 55,199 | 0 |
| Stage 4 - dataset preparation: test split (Hadeel) | Rerun_Results/Data/Processed/test_Hadeel.csv | 3,874 | 31 | 13,916 | 0 |
| Stage 5 - German correction: train (Hadeel) | Rerun_Results/Data/Processed/train_Hadeel_english_corrected.csv.gz | 15,497 | 31 | 55,199 | 0 |
| Stage 5 - German correction: test (Hadeel) | Rerun_Results/Data/Processed/test_Hadeel_english_corrected.csv | 3,874 | 31 | 13,916 | 0 |
| Stage 6 - manual exclusion: final test (Hadeel) | Rerun_Results/Data/Processed/test_Hadeel_model_ready.csv | 3,873 | 31 | 13,912 | 0 |

## Language filtering (Stage 1)

- Raw records: **28,587**
- English candidates retained: **19,371** (67.76%)
- Excluded as non-English or uncertain: **9,216**

## Duplicates and missing values

- Exact duplicate rows in the raw file: **0**
- Raw columns with missing cells: `{'subject': 3838, 'answer': 7, 'tag_2': 13, 'tag_3': 136, 'tag_4': 3058, 'tag_5': 14042, 'tag_6': 22713, 'tag_7': 26547, 'tag_8': 28022}`

## German-related correction (Stage 5)

- Tickets whose subject/body text changed: **300** (train 240, test 60)
- Queue/priority labels unchanged: **True**

## Manual exclusion (Stage 6)

- Removed `source_row_id`: **[9697]** (test rows 3,874 -> 3,873)

## Train/test separation checks

| check | value |
|---|---|
| source_row_id_overlap | 0 |
| group_id_overlap | 0 |
| processed_text_overlap | 0 |
| empty_processed_text_train | 0 |
| empty_processed_text_test | 0 |
| label_conflict_groups_train | 120 |

Final modeling dataset: **19,370** rows.

## Verdict

- Missing stage files: **0**
- Train/test overlap detected: **False**
- Overall: **PASS**
