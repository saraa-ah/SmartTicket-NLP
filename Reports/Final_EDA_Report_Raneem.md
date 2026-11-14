# Final EDA Report

## 1. Data Description
- Train: 15497 tickets (`train_Hadeel.csv.gz`); Test: 3874 tickets (`test_Hadeel.csv`); total: 19371.
- Train and test were combined temporarily in memory for descriptive analysis only. The combined file was not saved and the original files were not modified.
- Columns: subject, body, answer, type, queue, priority, language, version, tag_1, tag_2, tag_3, tag_4, tag_5, tag_6, tag_7, tag_8, source_row_id, predicted_language, detection_confidence, english_confidence, language_filter_category, filter_reason, detection_evidence, cleaned_subject, cleaned_body, cleaned_text, tokens, lemmatized_text, processed_text, group_id, label_conflict_group, dataset_split.
- Missing values (all columns): 0; duplicate rows: 0; empty processed texts: 0.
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
- Overall priority mix is 40.5% medium / 38.9% high / 20.6% low, so departments whose mix differs strongly from this have a characteristic priority profile. Department and priority are therefore **not independent**: the department label carries information about priority (and the text may carry it too).
- Smallest department-priority cell: General Inquiry / high with 41 tickets (across train + test), so per-cell metrics for rare combinations will be unstable.

## 5. Text Length Analysis (train only)
![Text length](../EDA%26Visualizations/Figures_Raneem/Text_Length_Raneem.png)

```
       Before Preprocessing  After Preprocessing
count              15497.00             15497.00
mean                  58.57                39.04
std                   26.83                16.75
min                    4.00                 3.00
25%                   36.00                25.00
50%                   59.00                39.00
75%                   82.00                54.00
max                  172.00               115.00
```

After preprocessing, 95% of train tickets have at most 62 words and 99% at most 70 words. These figures can inform a maximum sequence length or truncation threshold later.
- Median length falls from 59 to 39 words (mean 58.6 to 39.0), which is the effect of stopword removal; the distribution keeps its shape.
- Tickets are short and fairly uniform (max 115 words after preprocessing, minimum 3), so no extreme outliers need special handling and very short tickets carry little text.

## 6. Vocabulary Analysis (train only)
![Vocabulary](../EDA%26Visualizations/Figures_Raneem/Vocabulary_Analysis_Raneem.png)

Unique words: 10897 before preprocessing, 3777 after (65.34% reduction).
Caveat: the 'before' vocabulary is built by splitting raw subject + body on whitespace and lower-casing, so punctuation attached to words (for example `issue,` vs `issue`) counts as separate types. Part of the reduction therefore comes from tokenisation, lemmatisation and punctuation handling, not only from stopword removal. The 'after' vocabulary (about 3.8k types) is small enough for a bag-of-words / TF-IDF representation.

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

Observations:
- The most frequent words (issue, support, system, problem, update, assistance, would, could) appear near the top in almost every department and every priority level, so on their own they carry little discriminative value. This is typical of templated support tickets.
- Some words are clearly department-specific: for example *billing* and *payment* for Billing and Payments, and *service*, *outage*, *disruption*, *impact* for Service Outages and Maintenance. These are the kind of terms feature engineering should be able to exploit.
- The three priority levels share nearly the same top words, so priority is unlikely to be separable by frequent words alone; it will need weighting such as TF-IDF or the department/context signal.
- Preprocessing artefacts to be aware of: *datum* is the spaCy lemma of *data*, and `?` appears as a frequent token because `?` and `!` were deliberately kept. *would*, *could* and similar modal words are frequent because they were protected from stopword removal on purpose. None of these were changed in this stage.

## 8. Class Imbalance
- **Department**: 10 classes; largest = Technical Support (5701, 29.43%); smallest = General Inquiry (268, 1.38%); imbalance ratio = 21.27:1 (severe).
- **Priority**: 3 classes; largest = medium (7849, 40.52%); smallest = low (3997, 20.63%); imbalance ratio = 1.96:1 (mild).

Potential impact on models: with imbalanced targets, accuracy can look high while the minority classes are poorly predicted, because the model is rewarded for favouring majority classes. Evaluation should therefore use macro-F1 and per-class precision/recall, not accuracy alone. Class weights or stratified splits can be considered later. No balancing or resampling was applied in this stage.

## 9. Conflicting Labels
- Similar-ticket groups: 4866 of 10366 groups (13871 tickets).
- Groups with label conflicts: 145 (1170 tickets).
  - Department conflict only: 29
  - Priority conflict only: 18
  - Both department and priority: 98
- These numbers come from the group and conflict columns produced by Hadeel's pipeline; no similarity analysis was re-run.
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

## 11. Conclusion: Readiness for Feature Engineering
The preprocessed data has complete labels and texts, clean train/test separation (see validation above) and unchanged source files, so it can proceed to feature engineering. Points to carry forward:
- Class imbalance (department 21.27:1, priority 1.96:1) should be handled at the modelling/evaluation stage, with macro-level metrics.
- Label-conflict groups (145) place a ceiling on achievable accuracy and should be kept in mind when reading errors.
- Vocabulary and length statistics from the train set can guide vectorizer settings and sequence length.
- Any item marked REVIEW in the validation section should be resolved before merging.