# SmartTicket-NLP — Corrected Dataset Validation

Generated: 2026-12-21T21:26:45

**Read-only validation:** datasets were not written or modified.

## Summary

**42 PASS · 1 WARNING · 0 FAIL**

Overall: **PASSED WITH WARNINGS**

## Checks

| Check | Status | Detail |
| --- | --- | --- |
| train_Hadeel_english_corrected | PASS | 15,497 rows; 31 columns; train_Hadeel_english_corrected.csv.gz |
| test_Hadeel_english_corrected | PASS | 3,874 rows; 31 columns; test_Hadeel_english_corrected.csv |
| test_Hadeel_model_ready | PASS | 3,873 rows; 31 columns; test_Hadeel_model_ready.csv |
| train_Hadeel | PASS | 15,497 rows; 31 columns; train_Hadeel.csv.gz |
| test_Hadeel | PASS | 3,874 rows; 31 columns; test_Hadeel.csv |
| train: required columns | PASS | missing=[]; rows=15497 |
| train: unique source_row_id | PASS | duplicated IDs=0 |
| train: valid token/lemma alignment | PASS | bad rows=0; examples=[] |
| train: data stays data after lemmatization | PASS | data token positions=13371; incorrect=0; examples=[] |
| train: no datum in derived text | PASS | rows with datum=0; examples=[] |
| original corrected test: required columns | PASS | missing=[]; rows=3874 |
| original corrected test: unique source_row_id | PASS | duplicated IDs=0 |
| original corrected test: valid token/lemma alignment | PASS | bad rows=0; examples=[] |
| original corrected test: data stays data after lemmatization | PASS | data token positions=3196; incorrect=0; examples=[] |
| original corrected test: no datum in derived text | PASS | rows with datum=0; examples=[] |
| model-ready test: required columns | PASS | missing=[]; rows=3873 |
| model-ready test: unique source_row_id | PASS | duplicated IDs=0 |
| model-ready test: valid token/lemma alignment | PASS | bad rows=0; examples=[] |
| model-ready test: data stays data after lemmatization | PASS | data token positions=3195; incorrect=0; examples=[] |
| model-ready test: no datum in derived text | PASS | rows with datum=0; examples=[] |
| train: original split membership and row order | PASS | corrected=15497, original=15497 |
| train: non-text metadata and labels preserved | PASS | compared 22 columns; changed=[] |
| test: original split membership and row order | PASS | corrected=3874, original=3874 |
| test: non-text metadata and labels preserved | PASS | compared 22 columns; changed=[] |
| Model-ready test equals corrected test minus only ID 9697 | PASS | expected rows=3873; actual rows=3873; exact match=True |
| Removed ticket 9697 absent from model-ready test | PASS | remaining matches=0 |
| Model-ready train/test row counts | PASS | train=15497; test=3873; total=19370 |
| German: reviewed expressions changed in target fields | PASS | baseline occurrences=421; unchanged fields=0; examples=[] |
| German: original expressions absent after correction | PASS | remaining original expressions=0; examples=[] |
| German: reviewed source expressions found | PASS | 421 occurrences; 300 distinct tickets |
| Exact cross-split cleaned_text duplicates | PASS | distinct duplicate texts=0 |
| Cross-split source_row_id overlap | PASS | overlap=0; examples=[] |
| Cross-split group_id overlap | PASS | overlap=0; examples=[] |
| Cross-split near-duplicate screening (cleaned_text, (1, 2)) | PASS | test tickets with max TF-IDF cosine >= 0.90: 0 / 3873 |
| Known 9697(test) / 8557(train) pair removed from evaluation | PASS | test ID 9697 present=False; train ID 8557 present=True |
| Exact cross-split cleaned_body duplicates | PASS | distinct duplicate texts=0 |
| Cross-split source_row_id overlap | PASS | overlap=0; examples=[] |
| Cross-split group_id overlap | PASS | overlap=0; examples=[] |
| Cross-split near-duplicate screening (cleaned_body, (1, 2)) | WARNING | test tickets with max TF-IDF cosine >= 0.90: 2 / 3873 |
| Exact cross-split processed_text duplicates | PASS | distinct duplicate texts=0 |
| Cross-split source_row_id overlap | PASS | overlap=0; examples=[] |
| Cross-split group_id overlap | PASS | overlap=0; examples=[] |
| Cross-split near-duplicate screening (processed_text, (1, 1)) | PASS | test tickets with max TF-IDF cosine >= 0.90: 0 / 3873 |

## Detailed results

### train: data/datum

- `data` token positions checked: **13,371**
- Wrong lemma positions: **0**
- Rows containing `datum` in derived text: **0**


### original corrected test: data/datum

- `data` token positions checked: **3,196**
- Wrong lemma positions: **0**
- Rows containing `datum` in derived text: **0**


### model-ready test: data/datum

- `data` token positions checked: **3,195**
- Wrong lemma positions: **0**
- Rows containing `datum` in derived text: **0**


### train: baseline comparison

- Changed cleaned-text rows: **240**
- Original split order preserved: **True**


### test: baseline comparison

- Changed cleaned-text rows: **60**
- Original split order preserved: **True**


### Model-ready test derivation

- Source: `test_Hadeel_english_corrected.csv`
- Evaluation file: `test_Hadeel_model_ready.csv`
- Intended exclusion: `source_row_id=9697` only
- Exact subset verification: **True**


### German correction audit (current baseline splits)

- Reviewed terms: **107**
- Original expression occurrences matched: **421**
- Distinct tickets with reviewed expressions: **300**
- Unchanged targeted fields: **0**
- Residual German expressions in corrected target fields: **0**
- The static CORRECTIONS list is not used because the correction script rebuilds it from current splits.
- This audit checks reviewed terms, not every possible German expression.


### Cross-split near-duplicate candidates

- Measure: cleaned_text word (1, 2) TF-IDF cosine, trained on training text only
- Threshold: **0.90**
- Test tickets above threshold: **0** / **3873**
- Similarity is a screening signal, not proof of duplicated incidents.


### Cross-split near-duplicate candidates

- Measure: cleaned_body word (1, 2) TF-IDF cosine, trained on training text only
- Threshold: **0.90**
- Test tickets above threshold: **2** / **3873**
- Similarity is a screening signal, not proof of duplicated incidents.


| Test ID | Train ID | Cosine | Test queue | Train queue | Test priority | Train priority |
| --- | --- | --- | --- | --- | --- | --- |
| 6143 | 1498 | 1.0 | Technical Support | Technical Support | medium | high |
| 22756 | 27276 | 1.0 | Product Support | Product Support | medium | medium |

### Cross-split near-duplicate candidates

- Measure: processed_text word (1, 1) TF-IDF cosine, trained on training text only
- Threshold: **0.90**
- Test tickets above threshold: **0** / **3873**
- Similarity is a screening signal, not proof of duplicated incidents.


## Interpretation

A WARNING is a review item, not necessarily a data error. The German mapping check audits the reviewed expressions only; it does not prove that every German word in the dataset has been translated. Near-duplicate screening is heuristic and cannot certify zero leakage.
