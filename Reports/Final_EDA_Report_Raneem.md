# Final EDA Report

## 1. Data Description
- Train: 15497 tickets (`train_Hadeel.csv.gz`); Test: 3874 tickets (`test_Hadeel.csv`); total: 19371.
- Train and test were combined temporarily in memory for descriptive analysis only. The combined file was not saved and the original files were not modified.
- Columns: subject, body, answer, type, queue, priority, language, version, tag_1, tag_2, tag_3, tag_4, tag_5, tag_6, tag_7, tag_8, source_row_id, predicted_language, detection_confidence, english_confidence, language_filter_category, filter_reason, detection_evidence, cleaned_subject, cleaned_body, cleaned_text, tokens, lemmatized_text, processed_text, group_id, label_conflict_group, dataset_split.
- Missing/blank cells (all columns): 69115; exact duplicate rows including IDs: 0; empty processed texts: 0.
- Missing/blank-cell counts by column (blank values are preserved by `keep_default_na=False`, so `isna()` alone would undercount them):

```
                          Missing Values (NaN or Blank)  Missing Percentage
subject                                            2634                13.6
body                                                  0                 0.0
answer                                                6                0.03
type                                                  0                 0.0
queue                                                 0                 0.0
priority                                              0                 0.0
language                                              0                 0.0
version                                               0                 0.0
tag_1                                                 0                 0.0
tag_2                                                 6                0.03
tag_3                                                73                0.38
tag_4                                              1950               10.07
tag_5                                              9293               47.97
tag_6                                             15388               79.44
tag_7                                             18082               93.35
tag_8                                             19049               98.34
source_row_id                                         0                 0.0
predicted_language                                    0                 0.0
detection_confidence                                  0                 0.0
english_confidence                                    0                 0.0
language_filter_category                              0                 0.0
filter_reason                                         0                 0.0
detection_evidence                                    0                 0.0
cleaned_subject                                    2634                13.6
cleaned_body                                          0                 0.0
cleaned_text                                          0                 0.0
tokens                                                0                 0.0
lemmatized_text                                       0                 0.0
processed_text                                        0                 0.0
group_id                                              0                 0.0
label_conflict_group                                  0                 0.0
dataset_split                                         0                 0.0
```
- Text length, vocabulary and frequent-word analyses use the **train set only**, so they can safely guide feature engineering without test leakage. Label distributions and conflicts are descriptive and use train + test.

## 2. Department Distribution
![Department distribution](../EDA%26Visualizations/Figures_Raneem/Department_Distribution_Raneem.png)

```
                                 Count  Percentage
queue                                             
Technical Support                 5701       29.43
Product Support                   3583       18.50
Customer Service                  2841       14.67
IT Support                        2323       11.99
Billing and Payments              1899        9.80
Returns and Exchanges              994        5.13
Service Outages and Maintenance    784        4.05
Sales and Pre-Sales                577        2.98
Human Resources                    401        2.07
General Inquiry                    268        1.38
```

There are 10 departments. The largest is **Technical Support** (5701 tickets, 29.43%) and the smallest is **General Inquiry** (268 tickets, 1.38%).

## 3. Priority Distribution
![Priority distribution](../EDA%26Visualizations/Figures_Raneem/Priority_Distribution_Raneem.png)

```
          Count  Percentage
priority                   
medium     7849       40.52
high       7525       38.85
low        3997       20.63
```

There are 3 priority levels. The largest is **medium** (40.52%) and the smallest is **low** (20.63%).

## 4. Department vs Priority
![Department vs priority](../EDA%26Visualizations/Figures_Raneem/Department_Priority_Raneem.png)

Counts:

```
priority                         high  low  medium
queue                                             
Billing and Payments              573  415     911
Customer Service                  522  979    1340
General Inquiry                    41  156      71
Human Resources                    45  197     159
IT Support                       1109  213    1001
Product Support                  1054  696    1833
Returns and Exchanges             218  380     396
Sales and Pre-Sales               106  204     267
Service Outages and Maintenance   551   96     137
Technical Support                3306  661    1734
```

Priority share inside each department (%):

```
priority                         high   low  medium
queue                                              
Billing and Payments             30.2  21.9    48.0
Customer Service                 18.4  34.5    47.2
General Inquiry                  15.3  58.2    26.5
Human Resources                  11.2  49.1    39.7
IT Support                       47.7   9.2    43.1
Product Support                  29.4  19.4    51.2
Returns and Exchanges            21.9  38.2    39.8
Sales and Pre-Sales              18.4  35.4    46.3
Service Outages and Maintenance  70.3  12.2    17.5
Technical Support                58.0  11.6    30.4
```

Observations (computed from the table above):
- Highest share of **high** priority: Service Outages and Maintenance (70.3%) and Technical Support (58.0%).
- Highest share of **low** priority: General Inquiry (58.2%) and Human Resources (49.1%).
- Overall priority mix is 40.5% medium / 38.9% high / 20.6% low. Department priority shares differ descriptively; a formal statistical test would be needed for an inferential claim of dependence.
- Smallest department-priority cell: General Inquiry / high with 41 tickets (across train + test), so per-cell metrics for rare combinations will be unstable.

## 5. Text Length Analysis (train only)
![Text length](../EDA%26Visualizations/Figures_Raneem/Text_Length_Raneem.png)

```
       Before Preprocessing (whitespace tokens)  After Preprocessing (whitespace tokens)
count                                  15497.00                                 15497.00
mean                                      58.57                                    39.04
std                                       26.83                                    16.75
min                                        4.00                                     3.00
25%                                       36.00                                    25.00
50%                                       59.00                                    39.00
75%                                       82.00                                    54.00
max                                      172.00                                   115.00
```

Using approximate whitespace-token counts, 95% of training tickets have at most 62 tokens and 99% at most 70. These are descriptive percentiles, not a recommended sequence-length threshold; a tokenizer and modeling objective must be selected later.
- Length counts are approximate whitespace-token measures and can split punctuation-marked forms inconsistently; use a consistent model tokenizer before setting sequence limits.
- Median length falls from 59 to 39 words (mean 58.6 to 39.0), consistent with the combined effects of the existing text preprocessing stages; this EDA does not isolate the contribution of any single preprocessing step.
- Observed training-set processed text spans 3 to 115 whitespace tokens. These descriptive extremes alone cannot establish whether any ticket needs truncation; that depends on a defined downstream model and tokenizer.

## 6. Vocabulary Analysis (train only)
![Vocabulary](../EDA%26Visualizations/Figures_Raneem/Vocabulary_Analysis_Raneem.png)

Unique words: 10897 before preprocessing, 3777 after (65.34% reduction).
Both vocabulary sizes are **approximate whitespace-token types**, lower-cased consistently. Attached punctuation can still create different apparent types (e.g. `issue,` vs `issue`). The observed reduction reflects the upstream processed representation and does not isolate any single cleaning step. No vectorizer settings or modeling suitability are inferred here.

## 7. Most Frequent Words (train only)
![Frequent words](../EDA%26Visualizations/Figures_Raneem/Frequent_Words_Raneem.png)

```
             Frequency
Word                  
issue            12352
datum             8670
support           8280
would             7400
system            7154
problem           7089
update            6609
could             6393
assistance        6024
software          5745
provide           5573
customer          5536
resolve           5498
security          5494
appreciate        5330
integration       5067
information       4893
investment        4640
?                 4634
tool              4587
```

Top words by department:

- **Billing and Payments**: billing (1607), could (954), payment (930), would (912), support (909), issue (886), information (808), provide (800), ? (755), service (658)
- **Customer Service**: datum (1478), issue (1365), support (1309), would (1286), could (1128), provide (1027), ? (969), integration (958), assistance (909), investment (876)
- **General Inquiry**: datum (180), would (135), support (112), issue (110), customer (97), could (96), integration (96), security (94), strategy (86), update (85)
- **Human Resources**: datum (198), issue (185), support (177), ? (144), could (143), software (143), would (137), system (133), security (133), provide (126)
- **IT Support**: issue (1599), problem (1029), system (1015), update (999), support (926), datum (881), software (866), would (827), assistance (737), resolve (734)
- **Product Support**: issue (2416), datum (1687), support (1536), problem (1321), would (1276), assistance (1186), system (1159), update (1152), security (1108), integration (1056)
- **Returns and Exchanges**: datum (536), issue (527), would (409), support (372), could (358), security (341), update (323), investment (322), software (312), information (305)
- **Sales and Pre-Sales**: would (300), support (291), datum (284), could (270), provide (242), information (237), ? (230), customer (230), strategy (219), integration (208)
- **Service Outages and Maintenance**: service (661), issue (508), system (408), outage (402), support (322), disruption (310), update (295), impact (291), problem (273), resolve (271)
- **Technical Support**: issue (4617), problem (2695), datum (2574), system (2536), support (2326), update (2263), software (2182), resolve (2088), would (1882), assistance (1856)

Top words by priority:

- **high**: issue (5111), system (3307), support (3190), datum (3163), problem (2837), update (2704), would (2675), assistance (2394), resolve (2341), software (2336)
- **low**: issue (2395), datum (1919), support (1745), would (1656), could (1489), problem (1406), update (1344), system (1270), provide (1251), customer (1242)
- **medium**: issue (4846), datum (3588), support (3345), would (3069), problem (2846), could (2620), system (2577), update (2561), assistance (2391), software (2295)

Observations computed from the training word-frequency tables:
- Highest-frequency processed tokens: `issue` (12352), `datum` (8670), `support` (8280), `would` (7400), `system` (7154), `problem` (7089), `update` (6609), `could` (6393).
- Tokens shared among the top 10 of all three priority levels: `datum`, `issue`, `problem`, `support`, `system`, `update`, `would`.
- Token occurrence counts alone do not show predictive importance or class separability. These observations are descriptive and require later feature-engineering and modeling checks.
- No upstream lemmatization, punctuation handling, or other preprocessing step was modified in this analysis.

## 8. Class Imbalance
- **Department**: 10 classes; largest = Technical Support (5701, 29.43%); smallest = General Inquiry (268, 1.38%); imbalance ratio = 21.27:1 (severe).
- **Priority**: 3 classes; largest = medium (7849, 40.52%); smallest = low (3997, 20.63%); imbalance ratio = 1.96:1 (mild).

Potential impact on models: with imbalanced targets, accuracy can look high while the minority classes are poorly predicted, because the model is rewarded for favouring majority classes. Evaluation should therefore use macro-F1 and per-class precision/recall, not accuracy alone. Class weights can be considered later using training data only; do not change the existing train/test split. No balancing or resampling was applied in this stage.

## 9. Conflicting Labels
- Similar-ticket groups: 4866 of 10366 groups (13871 tickets).
- Groups with label conflicts: 145 (1170 tickets).
  - Department conflict only: 29
  - Priority conflict only: 18
  - Both department and priority: 98
- These counts summarize Stage-4 `group_id` and `label_conflict_group` fields, not new similarity discovery. They are checked automatically against the Stage-4 report reference: 29 queue-only, 18 priority-only, 98 both, 145 groups and 1,170 tickets.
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
- Conflict category reconciliation: PASS; Stage-4 reference cross-check: PASS.
- Important: this validation documents exact observed overlaps only; it cannot rule out all leakage or prove label correctness.

## 11. Conclusion: Readiness for Feature Engineering
The observed critical checks passed and the Stage-4 conflict totals match the reference figures. These results support a review for progression to feature engineering; exact-match checks alone cannot exclude every possible form of data leakage. Points to carry forward:
- Class imbalance (department 21.27:1, priority 1.96:1) should be handled at the modelling/evaluation stage, with macro-level metrics.
- Label-conflict groups (145) can introduce ambiguity and should be kept in mind when interpreting model errors; a numeric performance ceiling cannot be inferred from this count alone.
- Approximate vocabulary and length statistics from the training set can be considered when comparing later feature representations, after a consistent tokenizer and model requirements are selected.
- Any item marked REVIEW in the validation section should be resolved before merging.