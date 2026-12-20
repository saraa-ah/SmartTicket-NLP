# Final EDA Report — Hadeel

## 1. Data Description
- Dataset lineage: `Data/rowdata.csv` starts with 28,587 raw records and 16 original columns; Stage 1 language filtering yields 19,371 English candidates with 23 columns (+7 traceability/language-detection columns); after Stage 4 grouping/splitting, German correction, and manual exclusion of test `source_row_id = 9697`, the final modeling dataset contains 19,370 records (Train: 15,497 tickets in `train_Hadeel_english_corrected.csv.gz`; Test: 3,873 tickets in `test_Hadeel_model_ready.csv`; 31 stored columns plus temporary in-memory `dataset_split`). Original dataset source URL, title, and license are not recorded in the repository and remain unverified.
- Train and test were combined temporarily in memory for descriptive analysis only. The combined file was not saved and the original files were not modified. The held-out test set was excluded from classifier training, transformation fitting, hyperparameter tuning, and model selection, while participating in documented preprocessing and descriptive validation activities.
- Columns: subject, body, answer, type, queue, priority, language, version, tag_1, tag_2, tag_3, tag_4, tag_5, tag_6, tag_7, tag_8, source_row_id, predicted_language, detection_confidence, english_confidence, language_filter_category, filter_reason, detection_evidence, cleaned_subject, cleaned_body, cleaned_text, tokens, lemmatized_text, processed_text, group_id, label_conflict_group, dataset_split.
- Missing/blank cells (all columns): 69111; exact duplicate rows including IDs: 0; empty processed texts: 0.
- Missing/blank-cell counts by column (blank values are preserved by `keep_default_na=False`, so `isna()` alone would undercount them):

|                          |   Missing Values (NaN or Blank) |   Missing Percentage |
|:-------------------------|--------------------------------:|---------------------:|
| subject                  |                            2634 |                13.6  |
| body                     |                               0 |                 0    |
| answer                   |                               6 |                 0.03 |
| type                     |                               0 |                 0    |
| queue                    |                               0 |                 0    |
| priority                 |                               0 |                 0    |
| language                 |                               0 |                 0    |
| version                  |                               0 |                 0    |
| tag_1                    |                               0 |                 0    |
| tag_2                    |                               6 |                 0.03 |
| tag_3                    |                              73 |                 0.38 |
| tag_4                    |                            1950 |                10.07 |
| tag_5                    |                            9292 |                47.97 |
| tag_6                    |                           15387 |                79.44 |
| tag_7                    |                           18081 |                93.35 |
| tag_8                    |                           19048 |                98.34 |
| source_row_id            |                               0 |                 0    |
| predicted_language       |                               0 |                 0    |
| detection_confidence     |                               0 |                 0    |
| english_confidence       |                               0 |                 0    |
| language_filter_category |                               0 |                 0    |
| filter_reason            |                               0 |                 0    |
| detection_evidence       |                               0 |                 0    |
| cleaned_subject          |                            2634 |                13.6  |
| cleaned_body             |                               0 |                 0    |
| cleaned_text             |                               0 |                 0    |
| tokens                   |                               0 |                 0    |
| lemmatized_text          |                               0 |                 0    |
| processed_text           |                               0 |                 0    |
| group_id                 |                               0 |                 0    |
| label_conflict_group     |                               0 |                 0    |
| dataset_split            |                               0 |                 0    |
- Text length, vocabulary and frequent-word analyses use the **train set only**, so they can safely guide feature engineering without test leakage. Label distributions and conflicts are descriptive and use train + test.

## 2. Department Distribution
![Department distribution](../../EDA/Figures_Raneem/Department_Distribution_Raneem.png)

| queue                           |   Count |   Percentage |
|:--------------------------------|--------:|-------------:|
| Technical Support               |    5701 |        29.43 |
| Product Support                 |    3583 |        18.5  |
| Customer Service                |    2840 |        14.66 |
| IT Support                      |    2323 |        11.99 |
| Billing and Payments            |    1899 |         9.8  |
| Returns and Exchanges           |     994 |         5.13 |
| Service Outages and Maintenance |     784 |         4.05 |
| Sales and Pre-Sales             |     577 |         2.98 |
| Human Resources                 |     401 |         2.07 |
| General Inquiry                 |     268 |         1.38 |

There are 10 departments. The largest is **Technical Support** (5701 tickets, 29.43%) and the smallest is **General Inquiry** (268 tickets, 1.38%).

## 3. Priority Distribution
![Priority distribution](../../EDA/Figures_Raneem/Priority_Distribution_Raneem.png)

| priority   |   Count |   Percentage |
|:-----------|--------:|-------------:|
| medium     |    7849 |        40.52 |
| high       |    7525 |        38.85 |
| low        |    3996 |        20.63 |

There are 3 priority levels. The largest is **medium** (40.52%) and the smallest is **low** (20.63%).

## 4. Department vs Priority
![Department vs priority](../../EDA/Figures_Raneem/Department_Priority_Raneem.png)

Counts:

| queue                           |   high |   low |   medium |
|:--------------------------------|-------:|------:|---------:|
| Billing and Payments            |    573 |   415 |      911 |
| Customer Service                |    522 |   978 |     1340 |
| General Inquiry                 |     41 |   156 |       71 |
| Human Resources                 |     45 |   197 |      159 |
| IT Support                      |   1109 |   213 |     1001 |
| Product Support                 |   1054 |   696 |     1833 |
| Returns and Exchanges           |    218 |   380 |      396 |
| Sales and Pre-Sales             |    106 |   204 |      267 |
| Service Outages and Maintenance |    551 |    96 |      137 |
| Technical Support               |   3306 |   661 |     1734 |

Priority share inside each department (%):

| queue                           |   high |   low |   medium |
|:--------------------------------|-------:|------:|---------:|
| Billing and Payments            |   30.2 |  21.9 |     48   |
| Customer Service                |   18.4 |  34.4 |     47.2 |
| General Inquiry                 |   15.3 |  58.2 |     26.5 |
| Human Resources                 |   11.2 |  49.1 |     39.7 |
| IT Support                      |   47.7 |   9.2 |     43.1 |
| Product Support                 |   29.4 |  19.4 |     51.2 |
| Returns and Exchanges           |   21.9 |  38.2 |     39.8 |
| Sales and Pre-Sales             |   18.4 |  35.4 |     46.3 |
| Service Outages and Maintenance |   70.3 |  12.2 |     17.5 |
| Technical Support               |   58   |  11.6 |     30.4 |

Observations (computed from the table above):
- Highest share of **high** priority: Service Outages and Maintenance (70.3%), Technical Support (58.0%).
- Highest share of **low** priority: General Inquiry (58.2%), Human Resources (49.1%).
- Overall priority mix: medium: 40.5% / high: 38.9% / low: 20.6%. Department priority shares differ descriptively; a formal statistical test would be needed for an inferential claim of dependence.
- Smallest department-priority cell: General Inquiry / high with 41 tickets (across train + test), so per-cell metrics for rare combinations will be unstable.

## 5. Text Length Analysis (train only)
![Text length](../../EDA/Figures_Raneem/Text_Length_Raneem.png)

|       |   Before Preprocessing (whitespace tokens) |   After Preprocessing (whitespace tokens) |
|:------|-------------------------------------------:|------------------------------------------:|
| count |                                   15497    |                                  15497    |
| mean  |                                      58.68 |                                     39.09 |
| std   |                                      26.87 |                                     16.79 |
| min   |                                       4    |                                      3    |
| 25%   |                                      36    |                                     25    |
| 50%   |                                      59    |                                     40    |
| 75%   |                                      82    |                                     54    |
| max   |                                     172    |                                    115    |

Using approximate whitespace-token counts, 95% of training tickets have at most 62 tokens and 99% at most 70. These are descriptive percentiles, not a recommended sequence-length threshold; a tokenizer and modeling objective must be selected later.
- Length counts are approximate whitespace-token measures and can split punctuation-marked forms inconsistently; use a consistent model tokenizer before setting sequence limits.
- Median length falls from 59 to 40 words (mean 58.7 to 39.1), consistent with the combined effects of the existing text preprocessing stages; this EDA does not isolate the contribution of any single preprocessing step.
- Observed training-set processed text spans 3 to 115 whitespace tokens. These descriptive extremes alone cannot establish whether any ticket needs truncation; that depends on a defined downstream model and tokenizer.

## 6. Vocabulary Analysis (train only)
![Vocabulary](../../EDA/Figures_Raneem/Vocabulary_Analysis_Raneem.png)

Unique words: 10768 before preprocessing, 3691 after (65.72% reduction).
Both vocabulary sizes are **approximate whitespace-token types**, lower-cased consistently. Attached punctuation can still create different apparent types (e.g. `issue,` vs `issue`). The observed reduction reflects the upstream processed representation and does not isolate any single cleaning step. No vectorizer settings or modeling suitability are inferred here.

## 7. Most Frequent Words (train only)
![Frequent words](../../EDA/Figures_Raneem/Frequent_Words_Raneem.png)

| Word        |   Frequency |
|:------------|------------:|
| data        |       13371 |
| issue       |       12307 |
| support     |        8350 |
| would       |        7456 |
| system      |        7102 |
| problem     |        6946 |
| update      |        6611 |
| could       |        6446 |
| assistance  |        6041 |
| software    |        5870 |
| provide     |        5650 |
| security    |        5628 |
| customer    |        5596 |
| resolve     |        5471 |
| appreciate  |        5391 |
| integration |        5125 |
| information |        4964 |
| investment  |        4850 |
| tool        |        4532 |
| analytic    |        4395 |

Top words by department:

- **Billing and Payments**: billing (1553), could (960), data (940), would (922), payment (919), support (890), issue (878), provide (814), information (786), customer (669)
- **Customer Service**: data (2227), issue (1354), support (1346), would (1303), could (1164), provide (1037), investment (955), integration (921), customer (920), assistance (900)
- **General Inquiry**: data (249), issue (127), would (126), support (108), integration (95), investment (94), customer (90), could (90), update (88), system (88)
- **Human Resources**: data (254), issue (204), support (171), security (139), system (134), could (133), software (132), access (126), information (123), would (116)
- **IT Support**: issue (1595), data (1367), problem (1018), update (1000), system (990), support (960), software (863), would (844), resolve (752), assistance (733)
- **Product Support**: data (2619), issue (2353), support (1576), would (1317), problem (1278), assistance (1203), update (1161), system (1140), integration (1102), security (1099)
- **Returns and Exchanges**: data (823), issue (500), would (410), support (361), investment (357), could (351), security (325), software (320), information (313), system (308)
- **Sales and Pre-Sales**: data (442), would (296), support (287), could (269), provide (246), information (238), customer (237), integration (232), strategy (204), security (177)
- **Service Outages and Maintenance**: service (673), issue (512), outage (398), system (397), data (363), support (325), update (308), disruption (291), impact (280), problem (270)
- **Technical Support**: issue (4642), data (4087), problem (2649), system (2541), support (2326), update (2285), software (2234), resolve (2067), assistance (1874), would (1873)

Top words by priority:

- **high**: issue (5156), data (5063), system (3293), support (3231), problem (2776), update (2746), would (2655), assistance (2417), software (2406), resolve (2335)
- **low**: data (2748), issue (2351), support (1688), would (1654), could (1511), problem (1360), update (1329), provide (1270), system (1268), assistance (1226)
- **medium**: data (5560), issue (4800), support (3431), would (3147), problem (2810), could (2672), system (2541), update (2536), assistance (2398), customer (2367)

Observations computed from the training word-frequency tables:
- Highest-frequency processed tokens: `data` (13371), `issue` (12307), `support` (8350), `would` (7456), `system` (7102), `problem` (6946), `update` (6611), `could` (6446).
- Tokens shared among the top 10 of all three priority levels: `assistance`, `data`, `issue`, `problem`, `support`, `system`, `update`, `would`.
- Token occurrence counts alone do not show predictive importance or class separability. These observations are descriptive and require later feature-engineering and modeling checks.
- No upstream lemmatization, punctuation handling, or other preprocessing step was modified in this analysis.

## 8. Class Imbalance
- **Department**: 10 classes; largest = Technical Support (5701, 29.43%); smallest = General Inquiry (268, 1.38%); imbalance ratio = 21.27:1 (severe).
- **Priority**: 3 classes; largest = medium (7849, 40.52%); smallest = low (3996, 20.63%); imbalance ratio = 1.96:1 (mild).

Potential impact on models: with imbalanced targets, accuracy can look high while the minority classes are poorly predicted, because the model is rewarded for favouring majority classes. Evaluation should therefore use macro-F1 and per-class precision/recall, not accuracy alone. Class weights can be considered later using training data only; do not change the existing train/test split. No balancing or resampling was applied in this stage.

## 9. Conflicting Labels
- Similar-ticket groups: 4855 of 10355 groups (13870 tickets).
- Groups with label conflicts: 143 (1188 tickets).
  - Department conflict only: 30
  - Priority conflict only: 18
  - Both department and priority: 95
- These counts summarize Stage-4 `group_id` and `label_conflict_group` fields, not new similarity discovery. Current preprocessing (`Reports/Preprocessing/Dataset_Preparation_Hadeel.md`) and EDA reports agree on 143 groups and 1,188 tickets (30 queue-only, 18 priority-only, 95 both). Historical Stage-4 reference (`Archive/Dataset_Preparation_Hadeel.md`): 29 queue-only, 18 priority-only, 98 both, 145 groups and 1,170 tickets; this historical discrepancy remains unresolved and its cause has not been established.
- Conflict-type subtotal matches flagged group total: True.
- **Why the original labels were kept unchanged:** we do not have the original labelling criteria or any reliable reference that determines which label is correct for a conflicting group. Changing or removing labels would introduce our own assumptions. The conflicts are documented here and should be considered when interpreting model errors.

## 10. Validation
- Missing processed texts: 0 (PASS)
- Empty processed texts: 0 (PASS)
- Missing department labels: 0 (PASS)
- Missing priority labels: 0 (PASS)
- Missing source IDs: 0 (PASS)
- Duplicate source IDs: 0 (PASS)
- Train-test ID overlap: 0 (PASS)
- Train-test group overlap: 0 (PASS)
- Train-test text overlap: 0 (PASS)
- Original data files unchanged (hash check): True
- All six figures saved in the expected folder: True
- Word, vocabulary and length analyses used the train set only.
- Conflict category reconciliation: PASS; historical Stage-4 count match: NO (requires investigation).
- Important: this validation documents exact observed overlaps only; it cannot rule out all leakage or prove label correctness.

## 11. Conclusion: Readiness for Feature Engineering
The observed critical checks passed. Historical Stage-4 conflict totals are reported for comparison; the observed discrepancy remains to be investigated. These results support a review for progression to feature engineering; exact-match checks alone cannot exclude every possible form of data leakage. Points to carry forward:
- Class imbalance (department 21.27:1, priority 1.96:1) should be handled at the modelling/evaluation stage, with macro-level metrics.
- Label-conflict groups (143) can introduce ambiguity and should be kept in mind when interpreting model errors; a numeric performance ceiling cannot be inferred from this count alone.
- Approximate vocabulary and length statistics from the training set can be considered when comparing later feature representations, after a consistent tokenizer and model requirements are selected.
- Any item marked REVIEW in the validation section should be resolved before merging.