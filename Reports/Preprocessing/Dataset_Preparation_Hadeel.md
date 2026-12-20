# NLP Processing & Dataset Preparation Report (Stage 4)

*Generated automatically by `Preprocessing/Dataset_Preparation_Hadeel.py` on 2026-12-20 13:04:56. Every number below was computed by that execution.*

## 1. Project and Stage Information

- Project: SmartTicket-NLP. Stage 4: NLP Processing & Dataset Preparation. Contributor: Hadeel.
- Implemented: spaCy tokenization and lemmatization, domain-aware stopword handling, label and conflict analysis, near-duplicate grouping, group-aware stratified 80/20 train/test split, validation and reporting.
- Not implemented (later stages): TF-IDF/CountVectorizer features, feature selection, class balancing, model training and evaluation.

## 2. Input Dataset

| Item | Value |
|---|---|
| Input file | `Rerun_Results/Data/Processed/text_cleaning_processed_Safa.csv.gz` |
| Rows / columns | 19,371 / 26 |
| Empty `cleaned_subject` rows | 2,634 |
| Empty `cleaned_text` rows | 0 |
| Unique `source_row_id` | 19,371 |
| Loading | `pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)` |
| Input SHA-256 | `48f0e271e295701d0bdb369e60c93fe264eeee16de7e3dde54940bbe62c4402b` |

## 3. Operations Performed (in order)

1. Loaded and validated the Stage 3 file. 2. Inspected labels. 3. Ran spaCy on all rows. 4. Built similarity graphs and compared grouping strategies. 5. Applied the frozen grouping configuration. 6. Split 80/20 with `StratifiedGroupKFold`. 7. Analysed conflicting labels (no label was changed). 8. Validated, wrote, re-read and re-validated the files.

## 4. Input Validation

| Check | Result | Detail |
|---|---|---|
| Required columns exist | PASS | 6 required columns found |
| Dataset is not empty | PASS | 19,371 rows |
| source_row_id is unique | PASS | 19,371 unique of 19,371 |
| source_row_id is numeric with no missing values | PASS |  |
| cleaned_subject: all values are strings | PASS |  |
| cleaned_body: all values are strings | PASS |  |
| cleaned_text: all values are strings | PASS |  |
| cleaned_text has no empty rows | PASS | 0 empty rows |
| Empty cleaned_subject rows (informational) | PASS | 2,634 rows; kept as empty strings |
| queue: no NaN after loading | PASS |  |
| priority: no NaN after loading | PASS |  |

## 5. Label Distribution

### Queue

- Data type: `str`; missing: 0; empty: 0; padded: 0
- Format variants of the same label: none found
- Unique classes: 10
- Majority class: **Technical Support** (5,701 rows, 29.43%)
- Minority class: **General Inquiry** (268 rows, 1.38%)
- Majority/minority ratio: 21.27
- Rare classes (< 2% of rows): General Inquiry
- No class was renamed, merged or removed.

| class | count | percent |
|---|---|---|
| Technical Support | 5,701 | 29.43 |
| Product Support | 3,583 | 18.50 |
| Customer Service | 2,841 | 14.67 |
| IT Support | 2,323 | 11.99 |
| Billing and Payments | 1,899 | 9.80 |
| Returns and Exchanges | 994 | 5.13 |
| Service Outages and Maintenance | 784 | 4.05 |
| Sales and Pre-Sales | 577 | 2.98 |
| Human Resources | 401 | 2.07 |
| General Inquiry | 268 | 1.38 |

### Priority

- Data type: `str`; missing: 0; empty: 0; padded: 0
- Format variants of the same label: none found
- Unique classes: 3
- Majority class: **medium** (7,849 rows, 40.52%)
- Minority class: **low** (3,997 rows, 20.63%)
- Majority/minority ratio: 1.96
- Rare classes (< 2% of rows): none
- No class was renamed, merged or removed.

| class | count | percent |
|---|---|---|
| medium | 7,849 | 40.52 |
| high | 7,525 | 38.85 |
| low | 3,997 | 20.63 |

### Queue x Priority (all rows)

| queue | high | low | medium |
|---|---|---|---|
| Billing and Payments | 573 | 415 | 911 |
| Customer Service | 522 | 979 | 1,340 |
| General Inquiry | 41 | 156 | 71 |
| Human Resources | 45 | 197 | 159 |
| IT Support | 1,109 | 213 | 1,001 |
| Product Support | 1,054 | 696 | 1,833 |
| Returns and Exchanges | 218 | 380 | 396 |
| Sales and Pre-Sales | 106 | 204 | 267 |
| Service Outages and Maintenance | 551 | 96 | 137 |
| Technical Support | 3,306 | 661 | 1,734 |

- Cells: 30; empty cells: 0; smallest cell: 41 rows; cells with < 100 rows: 4.
- Queue imbalance ratio 21.27; priority imbalance ratio 1.96. No balancing, class weights or resampling were applied; this belongs to the modelling stage and must use training data only.

## 6. NLP Processing Methodology

- spaCy `en_core_web_sm` (parser and NER disabled), `nlp.pipe(batch_size=256)`, applied to `cleaned_text`. spaCy is pretrained and learns nothing from this dataset, so processing all rows before the split cannot leak information.
- `tokens`: JSON array of surface tokens. Placeholders (`<name>`, `<tel_num>`, `<acc_num>`, `<email>`) are merged into single tokens. Whitespace tokens are skipped.
- `lemmatized_text`: spaCy lemma of every token (lower-case); digits/versions/identifiers/placeholders keep their lowercase surface form.
- `processed_text`: lemmas after stopword handling; only `?` and `!` punctuation kept.
- Known weakness: Stage 3 lower-cases the text, which lowers tagger accuracy and can affect some lemmas.

## 7. Tokenization and Lemmatization Results

**source_row_id 1** (first 300 characters of `cleaned_text`)

- cleaned_text: `account disruption dear customer support team, i am writing to report a significant problem with the centralized account management portal, which currently appears to be offline. this outage is blocking access to account settings, leading to substantial inconvenience. i have attempted to log in mult`
- tokens: `["account", "disruption", "dear", "customer", "support", "team", ",", "i", "am", "writing", "to", "report", "a", "significant", "problem", "with", "the", "centralized", "account", "management", "portal", ",", "which", "currently", "appears"] ...`
- lemmatized_text: `account disruption dear customer support team , i be write to report a significant problem with the centralized account management portal , which currently appear ...`
- processed_text: `account disruption dear customer support team write report significant problem centralized account management portal which currently appear offline outage block access account setting lead substantial ...`


**source_row_id 2** (first 300 characters of `cleaned_text`)

- cleaned_text: `query about smart home system integration features dear customer support team, i hope this message reaches you well. i am reaching out to request detailed information about the capabilities of your smart home integration products listed on your website. as a potential customer aiming to develop a se`
- tokens: `["query", "about", "smart", "home", "system", "integration", "features", "dear", "customer", "support", "team", ",", "i", "hope", "this", "message", "reaches", "you", "well", ".", "i", "am", "reaching", "out", "to"] ...`
- lemmatized_text: `query about smart home system integration feature dear customer support team , i hope this message reach you well . i be reach out to ...`
- processed_text: `query smart home system integration feature dear customer support team hope message reach reach out request detailed information capability smart home integration product list website ...`


**source_row_id 3** (first 300 characters of `cleaned_text`)

- cleaned_text: `inquiry regarding invoice details dear customer support team, i hope this message finds you well. i am reaching out to request clarification about the billing and payment procedures linked to my account. recently, i observed some inconsistencies in the charges applied and would like to ensure i full`
- tokens: `["inquiry", "regarding", "invoice", "details", "dear", "customer", "support", "team", ",", "i", "hope", "this", "message", "finds", "you", "well", ".", "i", "am", "reaching", "out", "to", "request", "clarification", "about"] ...`
- lemmatized_text: `inquiry regard invoice detail dear customer support team , i hope this message find you well . i be reach out to request clarification about ...`
- processed_text: `inquiry invoice detail dear customer support team hope message find reach out request clarification billing payment procedure link account recently observe inconsistency charge apply would ...`


- Input: `i can't log in and it doesn't work`
  - lemmas: `i can not log in and it do not work`
  - processed: `can not log not work`

- Input: `the printer cannot connect, no connection at all`
  - lemmas: `the printer can not connect , no connection at all`
  - processed: `printer can not connect no connection all`

- Input: `error 0x80070005 on ubuntu 22.04 lts`
  - lemmas: `error 0x80070005 on ubuntu 22.04 lt`
  - processed: `error 0x80070005 ubuntu 22.04 lt`

- Input: `please call <name> at <tel_num> about <acc_num>`
  - lemmas: `please call <name> at <tel_num> about <acc_num>`
  - processed: `please call <name> <tel_num> <acc_num>`

- Input: `the servers were crashing and the users had problems`
  - lemmas: `the server be crash and the user have problem`
  - processed: `server crash user problem`

- Input: `this is urgent! the system never starts without a password`
  - lemmas: `this be urgent ! the system never start without a password`
  - processed: `urgent ! system never start without password`

- Input: `this is a serious problem and we are using the old system`
  - lemmas: `this be a serious problem and we be use the old system`
  - processed: `serious problem use old system`

- Tokens in `tokens`: 1,266,551; tokens kept in `processed_text`: 758,331; share removed: 40.1%.
- Vocabulary (all rows): 4,119 lemma types, 4,002 in `processed_text`.

## 8. Stopword Corrections

Stopword list = spaCy default list minus protected terms plus `EXTRA_STOPWORDS` (empty). spaCy default: 326 words; 107 are protected; final list 219.

Protected categories:

- Negation: cannot, n't, neither, never, no, nobody, none, nor, not, nothing, nowhere, nt, n’t, without
- Intent and modality: although, because, but, can, could, else, however, if, instead, may, might, must, need, only, please, should, unless, want, whether, will, would
- Urgency and time: after, again, already, always, anymore, before, during, ever, first, immediately, last, next, now, often, once, serious, since, sometimes, soon, still, until, yet
- Troubleshooting, degree and question words: across, all, another, any, back, become, between, both, down, each, enough, every, few, full, how, keep, less, make, many, more, most, much, off, other, out, over, per, same, seem, several, such, through, too, under, up, very, via, what, when, where, which, who, whom, why, within
- Domain terms added in this version: amount, bottom, call, empty, front, move, name, show, side, top, use, used, uses, using

Corrections relative to the previous version: `serious` (urgency) and the domain terms listed above are now protected. A protected token is kept as its lemma if the lemma is protected (`using`/`used` -> `use`, `n't` -> `not`) and otherwise as its lowercase surface form, so surface form and lemma can no longer disagree. Frequent words are not removed merely for being frequent.

Automated protected-word check on every row: expected and found counts of all protected words are compared exactly (see section 15).

## 9. Conflicting Label Analysis

Labels are never changed, never majority-voted, and conflicting groups are never deleted. A label would be treated as objectively wrong only if it is not one of the 10 known queues or 3 known priorities; invalid label rows found: 0.

**Final grouping** (selected strategy): 143 groups (1,188 rows) contain different labels: queue only 30, priority only 18, both 95. Groups containing exactly identical text with different labels: 0. All conflicting groups are kept inside one split (checked). Current preprocessing and EDA reports (`Reports/EDA/Final_EDA_Report_Hadeel.md`) agree on these counts, whereas an archived historical Stage 4 reference (`Archive/Dataset_Preparation_Hadeel.md`) reported 145 groups and 1,170 rows; that historical discrepancy remains unresolved.

**Re-derivation of the earlier 19 groups** (binary hashed word 1-2-grams, cosine >= 0.70): 19 groups, 90 rows (queue only 3, priority only 3, both 13; identical text with different labels: 0).

| group | rows | queue_conflict | priority_conflict | identical_text_with_different_labels | ids |
|---|---|---|---|---|---|
| G1098 | 4 | True | True | False | 1663,3483,6991,9565 |
| G2200 | 5 | True | False | False | 3425,3763,5498,8099,9620 |
| G5150 | 5 | True | True | False | 10421,10678,11204,13508,17797 |
| G5223 | 7 | False | True | False | 10527,13228,16221,18278,19562,21226,25897 |
| G5415 | 2 | True | True | False | 10797,22771 |
| G5422 | 6 | False | True | False | 10807,13637,13723,20102,23429,25340 |
| G5437 | 3 | True | True | False | 10829,14812,14974 |
| G5574 | 12 | True | True | False | 11032,12815,13299,15695,17686,20612,21386,21580,23545,23620,26262,27859 |
| G5865 | 3 | False | True | False | 11448,24866,28202 |
| G6376 | 6 | True | True | False | 12195,17517,19663,19962,22343,23629 |
| G6409 | 8 | True | True | False | 12242,18764,19114,19792,20682,23122,24059,27837 |
| G6452 | 7 | True | True | False | 12310,15444,18056,21339,22202,23703,27342 |
| G6713 | 3 | True | True | False | 12693,22326,26431 |
| G7255 | 2 | True | True | False | 13542,19386 |
| G8093 | 4 | True | True | False | 14828,23291,24473,24495 |
| G8912 | 3 | True | True | False | 16295,18840,26783 |
| G8973 | 4 | True | True | False | 16409,20120,26036,26330 |
| G9418 | 4 | True | False | False | 17201,17732,23384,23691 |
| G10270 | 2 | True | False | False | 18797,27763 |

**Reason for preserving the original queue and priority labels:** This dataset was obtained from an external source (original dataset title, source URL, and license are not recorded in the repository and remain unverified), and the team does not have the original annotation guidelines, decision rules, or independently verified ground-truth labels used by its creators. Therefore, the available ticket text and similarity scores are insufficient evidence to determine which queue or priority label is correct when similar tickets have different labels. A disagreement within a similarity group is a signal for documentation, not proof that any individual label is wrong. To avoid introducing unsupported corrections or selection bias, no conflicting labels were changed by manual judgement, majority voting, or automated reassignment; no records were removed solely because of label disagreement. These unresolved inconsistencies are documented as a dataset limitation and may affect model performance and interpretation.

## 10. Near-Duplicate Grouping Methodology

Similarity measures (cosine of L2-normalised TF-IDF vectors, used only to build groups, never saved and never features): `W1_proc` word unigrams on `processed_text`; `W12_clean` word 1-2-grams on `cleaned_text`; `C35_clean` character 3-5-grams (`char_wb`) on `cleaned_text`. Exact duplicates (identical normalised `cleaned_text` or `cleaned_body`) are always merged. A pair is linked if any measure reaches the threshold; groups are connected components.

Strategies compared (text similarity and labels only; no model was trained and no model score was used):

| Strategy | Groups | Largest group | Rows in multi-row groups | Test share (%) | Max queue share gap (pp) | Max priority share gap (pp) | Smallest test cell |
|---|---|---|---|---|---|---|---|
| A: word 1-2-grams, cleaned text >= 0.70 (closest to the old method) | 16,131 | 5 | 5,510 | 20.0 | 0.05 | 0.03 | 8 |
| B: word unigrams, processed text >= 0.70 | 11,007 | 102 | 13,000 | 20.0 | 0.05 | 0.03 | 9 |
| C: all three measures >= 0.60 | 7,615 | 1,134 | 16,102 | 20.0 | 0.04 | 0.02 | 8 |
| D: all three measures >= 0.65 | 9,124 | 370 | 15,041 | 20.0 | 0.02 | 0.01 | 8 |
| E: all three measures >= 0.70 (SELECTED) | 10,356 | 201 | 13,870 | 20.0 | 0.04 | 0.07 | 8 |

Residual similarity of the TEST rows to the TRAIN rows under each strategy (count and share of test rows whose most similar train row reaches the threshold):

| Strategy | measure | >= 0.60 | >= 0.70 | >= 0.80 | >= 0.90 | >= 0.95 |
|---|---|---|---|---|---|---|
| A | W1_proc | 2,257 (58.25%) | 1,622 (41.86%) | 862 (22.25%) | 167 (4.31%) | 32 (0.83%) |
| A | W12_clean | 710 (18.32%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| A | C35_clean | 2,369 (61.14%) | 1,700 (43.87%) | 900 (23.23%) | 90 (2.32%) | 6 (0.15%) |
| B | W1_proc | 954 (24.62%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| B | W12_clean | 23 (0.59%) | 4 (0.10%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| B | C35_clean | 1,050 (27.10%) | 229 (5.91%) | 14 (0.36%) | 2 (0.05%) | 0 (0.00%) |
| C | W1_proc | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| C | W12_clean | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| C | C35_clean | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| D | W1_proc | 362 (9.34%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| D | W12_clean | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| D | C35_clean | 411 (10.61%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| E | W1_proc | 767 (19.80%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| E | W12_clean | 1 (0.03%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| E | C35_clean | 817 (21.09%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

**Frozen configuration:** `GROUPING_SPEC = (('W1_proc', 0.7), ('W12_clean', 0.7), ('C35_clean', 0.7))`.

- Strategy A: largest group 5 rows, 16,131 groups, 5,510 rows in multi-row groups.
- Strategy B: largest group 102 rows, 11,007 groups, 13,000 rows in multi-row groups.
- Strategy C: largest group 1,134 rows, 7,615 groups, 16,102 rows in multi-row groups.
- Strategy D: largest group 370 rows, 9,124 groups, 15,041 rows in multi-row groups.
- Strategy E: largest group 201 rows, 10,356 groups, 13,870 rows in multi-row groups.
- Strategy A, test rows with a train neighbour >= 0.70 -> W1_proc: 1,622 (41.86%); W12_clean: 0 (0.00%); C35_clean: 1,700 (43.87%); >= 0.60 -> W1_proc: 2,257 (58.25%); W12_clean: 710 (18.32%); C35_clean: 2,369 (61.14%).
- Strategy B, test rows with a train neighbour >= 0.70 -> W1_proc: 0 (0.00%); W12_clean: 4 (0.10%); C35_clean: 229 (5.91%); >= 0.60 -> W1_proc: 954 (24.62%); W12_clean: 23 (0.59%); C35_clean: 1,050 (27.10%).
- Strategy C, test rows with a train neighbour >= 0.70 -> W1_proc: 0 (0.00%); W12_clean: 0 (0.00%); C35_clean: 0 (0.00%); >= 0.60 -> W1_proc: 0 (0.00%); W12_clean: 0 (0.00%); C35_clean: 0 (0.00%).
- Strategy D, test rows with a train neighbour >= 0.70 -> W1_proc: 0 (0.00%); W12_clean: 0 (0.00%); C35_clean: 0 (0.00%); >= 0.60 -> W1_proc: 362 (9.34%); W12_clean: 0 (0.00%); C35_clean: 411 (10.61%).
- Strategy E, test rows with a train neighbour >= 0.70 -> W1_proc: 0 (0.00%); W12_clean: 0 (0.00%); C35_clean: 0 (0.00%); >= 0.60 -> W1_proc: 767 (19.80%); W12_clean: 1 (0.03%); C35_clean: 817 (21.09%).

The selected strategy is the one defined in the script; changing it requires re-running the whole script and re-validating. Whether a stricter strategy (for example C) is preferable is a team decision: it removes more residual similarity below 0.70 but creates a very large group.

## 11. Train/Test Split Methodology

- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, stratified by the joint `(queue, priority)` label, fold 0 = test (about 20%), the other four folds = train (about 80%).
- Whole groups stay in one split; no valid ticket was removed; no label was changed.
- The split depends only on text similarity, labels and the seed. Test performance was never used.
- For model development use group-aware cross-validation inside the training file with the `group_id` column (for example `StratifiedGroupKFold` on `group_id`). The test file is reserved for the final evaluation.

## 12. Actual Training and Testing Sizes

| Split | Rows | Share (%) | Target (%) | Groups |
|---|---|---|---|---|
| Train | 15,497 | 80.00 | 80.00 | 8,303 |
| Test | 3,874 | 20.00 | 20.00 | 2,053 |

Total: 19,371 rows (input 19,371).

## 13. Queue and Priority Distributions

### Queue

| class | train_n | train_pct | test_n | test_pct |
|---|---|---|---|---|
| Billing and Payments | 1,520 | 9.81 | 379 | 9.78 |
| Customer Service | 2,273 | 14.67 | 568 | 14.66 |
| General Inquiry | 214 | 1.38 | 54 | 1.39 |
| Human Resources | 321 | 2.07 | 80 | 2.07 |
| IT Support | 1,859 | 12.00 | 464 | 11.98 |
| Product Support | 2,867 | 18.50 | 716 | 18.48 |
| Returns and Exchanges | 794 | 5.12 | 200 | 5.16 |
| Sales and Pre-Sales | 461 | 2.97 | 116 | 2.99 |
| Service Outages and Maintenance | 627 | 4.05 | 157 | 4.05 |
| Technical Support | 4,561 | 29.43 | 1,140 | 29.43 |

### Priority

| class | train_n | train_pct | test_n | test_pct |
|---|---|---|---|---|
| high | 6,021 | 38.85 | 1,504 | 38.82 |
| low | 3,199 | 20.64 | 798 | 20.60 |
| medium | 6,277 | 40.50 | 1,572 | 40.58 |

### Queue x Priority (counts)

| queue | priority | train | test | total |
|---|---|---|---|---|
| Billing and Payments | high | 459 | 114 | 573 |
| Billing and Payments | low | 332 | 83 | 415 |
| Billing and Payments | medium | 729 | 182 | 911 |
| Customer Service | high | 418 | 104 | 522 |
| Customer Service | low | 783 | 196 | 979 |
| Customer Service | medium | 1,072 | 268 | 1,340 |
| General Inquiry | high | 33 | 8 | 41 |
| General Inquiry | low | 125 | 31 | 156 |
| General Inquiry | medium | 56 | 15 | 71 |
| Human Resources | high | 36 | 9 | 45 |
| Human Resources | low | 158 | 39 | 197 |
| Human Resources | medium | 127 | 32 | 159 |
| IT Support | high | 887 | 222 | 1,109 |
| IT Support | low | 171 | 42 | 213 |
| IT Support | medium | 801 | 200 | 1,001 |
| Product Support | high | 843 | 211 | 1,054 |
| Product Support | low | 557 | 139 | 696 |
| Product Support | medium | 1,467 | 366 | 1,833 |
| Returns and Exchanges | high | 174 | 44 | 218 |
| Returns and Exchanges | low | 304 | 76 | 380 |
| Returns and Exchanges | medium | 316 | 80 | 396 |
| Sales and Pre-Sales | high | 85 | 21 | 106 |
| Sales and Pre-Sales | low | 163 | 41 | 204 |
| Sales and Pre-Sales | medium | 213 | 54 | 267 |
| Service Outages and Maintenance | high | 441 | 110 | 551 |
| Service Outages and Maintenance | low | 77 | 19 | 96 |
| Service Outages and Maintenance | medium | 109 | 28 | 137 |
| Technical Support | high | 2,645 | 661 | 3,306 |
| Technical Support | low | 529 | 132 | 661 |
| Technical Support | medium | 1,387 | 347 | 1,734 |

Rare-class limitation: the smallest test cell has 8 rows, so per-cell and per-class metrics for the rare classes (for example General Inquiry) are statistically unstable; report macro-F1 together with per-class results.

## 14. Data Leakage Checks

- Exact duplicates and near-duplicate groups never cross train/test (checks in section 15).
- Residual similarity of the final split, grouping measures (zero at or above the grouping threshold by construction; lower thresholds show what remains):

| measure | >= 0.60 | >= 0.70 | >= 0.80 | >= 0.90 | >= 0.95 |
|---|---|---|---|---|---|
| W1_proc | 767 (19.80%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| W12_clean | 1 (0.03%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| C35_clean | 817 (21.09%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

- The independent similarity measures (not used for grouping) are evaluated by `Preprocessing/Validate_Preprocessing_Hadeel.py`; see `Reports/Preprocessing/Validate_Preprocessing_Hadeel.md`.
- **Residual train/test similarity and label disagreements:** High similarity between a training ticket and a testing ticket does not, by itself, establish that either ticket has an incorrect queue or priority label. Because the original dataset annotation criteria and verified ground truth are unavailable, the team did not relabel or delete these tickets based only on similarity. The group-aware split prevents overlap under the selected grouping rules, but independent similarity checks may still flag related tickets. Such cases are reported as a limitation and a potential residual leakage risk, not as confirmed label errors or a guarantee of leakage-free evaluation. The held-out test set is preserved for final evaluation rather than adjusted in response to individual test examples.
- No semantic-similarity guarantee is claimed: paraphrases that share few words, and tickets generated from the same template, can still resemble each other.
- Columns excluded from model inputs (kept only for audit/traceability):

| Column | Reason |
|---|---|
| `answer` | written after the ticket is handled (post-resolution) |
| `type` | not verified to exist when a ticket is submitted |
| `tag_1` | not verified to exist when a ticket is submitted |
| `tag_2` | not verified to exist when a ticket is submitted |
| `tag_3` | not verified to exist when a ticket is submitted |
| `tag_4` | not verified to exist when a ticket is submitted |
| `tag_5` | not verified to exist when a ticket is submitted |
| `tag_6` | not verified to exist when a ticket is submitted |
| `tag_7` | not verified to exist when a ticket is submitted |
| `tag_8` | not verified to exist when a ticket is submitted |
| `language` | unreliable metadata (disagrees with detected language) |
| `version` | metadata, no text content |
| `source_row_id` | identifier, for traceability only |
| `predicted_language` | language-detection metadata |
| `detection_confidence` | language-detection metadata |
| `english_confidence` | language-detection metadata |
| `language_filter_category` | language-detection metadata |
| `filter_reason` | language-detection metadata |
| `detection_evidence` | language-detection metadata |
| `group_id` | split/cross-validation grouping key, not a feature |
| `label_conflict_group` | audit flag, not a feature |
| `queue` | target (never an input for predicting priority) |
| `priority` | target (never an input for predicting queue) |

- Recommended text inputs: `cleaned_text`, `processed_text`, `cleaned_subject`, `cleaned_body`.
- The original `language` column disagrees with `predicted_language` in 3,271 rows (16.9%); it is excluded from model inputs.

## 15. Automated Validation Results

Totals: 113 PASS, 1 WARNING, 0 FAIL.

| Check | Result | Detail |
|---|---|---|
| Required columns exist | PASS | 6 required columns found |
| Dataset is not empty | PASS | 19,371 rows |
| source_row_id is unique | PASS | 19,371 unique of 19,371 |
| source_row_id is numeric with no missing values | PASS |  |
| cleaned_subject: all values are strings | PASS |  |
| cleaned_body: all values are strings | PASS |  |
| cleaned_text: all values are strings | PASS |  |
| cleaned_text has no empty rows | PASS | 0 empty rows |
| Empty cleaned_subject rows (informational) | PASS | 2,634 rows; kept as empty strings |
| queue: no NaN after loading | PASS |  |
| priority: no NaN after loading | PASS |  |
| queue: no missing values | PASS | 0 missing |
| queue: no empty labels | PASS | 0 empty |
| queue: no leading/trailing spaces | PASS | 0 rows |
| queue: no capitalization/format variants | PASS | none |
| queue: only the expected 10 class names | PASS | 10 classes |
| priority: no missing values | PASS | 0 missing |
| priority: no empty labels | PASS | 0 empty |
| priority: no leading/trailing spaces | PASS | 0 rows |
| priority: no capitalization/format variants | PASS | none |
| priority: only the expected 3 class names | PASS | 3 classes |
| Joint (queue, priority) stratification feasible | PASS | smallest cell = 41 rows, folds = 5 |
| Example: i can't log in and it doesn't work | PASS | behaves as designed |
| Example: the printer cannot connect, no connection at all | PASS | behaves as designed |
| Example: error 0x80070005 on ubuntu 22.04 lts | PASS | behaves as designed |
| Example: please call <name> at <tel_num> about <acc_num> | PASS | behaves as designed |
| Example: the servers were crashing and the users had prob | PASS | behaves as designed |
| Example: this is urgent! the system never starts without  | PASS | behaves as designed |
| Example: this is a serious problem and we are using the o | PASS | behaves as designed |
| all rows: original Stage 3 columns unchanged | PASS |  |
| all rows: tokens: all values are strings | PASS |  |
| all rows: lemmatized_text: all values are strings | PASS |  |
| all rows: processed_text: all values are strings | PASS |  |
| all rows: tokens: valid JSON arrays of strings | PASS |  |
| all rows: tokens: no empty token lists | PASS |  |
| all rows: tokens: no whitespace-only tokens | PASS |  |
| all rows: lemmatized_text: token count equals tokens count | PASS |  |
| all rows: lemmatized_text/processed_text: single spaces, no outer spaces | PASS |  |
| all rows: processed_text: no empty rows | PASS | 0 empty rows |
| all rows: placeholder <email> preserved | PASS | cleaned_text=2, processed_text=2 |
| all rows: placeholder <name> preserved | PASS | cleaned_text=12, processed_text=12 |
| all rows: placeholder <tel_num> preserved | PASS | cleaned_text=234, processed_text=234 |
| all rows: placeholder <acc_num> preserved | PASS | cleaned_text=60, processed_text=60 |
| all rows: protected words (negation, urgency, intent, domain terms): exact counts kept | PASS | 86,277 protected tokens checked, 0 mismatches |
| all rows: urgency word 'serious' never removed | PASS | 0 occurrences lost |
| Largest group <= 5% of rows | PASS | largest group 201 rows; 10,356 groups |
| Invalid label values | PASS | 0 rows |
| Conflicting-label groups (informational, labels preserved) | PASS | 143 groups, 1,188 rows |
| All rows accounted for | PASS | 19,371 vs 19,371 |
| Train and test are disjoint by source_row_id | PASS | 0 shared ids |
| Every input record is in exactly one split | PASS |  |
| train size close to 80% | PASS | 15,497 rows = 80.00% |
| test size close to 20% | PASS | 3,874 rows = 20.00% |
| Train and test schemas identical | PASS | 31 columns |
| No leakage group crosses train/test | PASS | 0 groups cross |
| No exact duplicate cleaned_text across train/test | PASS | 0 shared texts |
| No exact duplicate cleaned_body across train/test | PASS | 0 shared bodies |
| train: queue and priority unchanged vs input | PASS |  |
| test: queue and priority unchanged vs input | PASS |  |
| train: every queue class present | PASS | all classes present |
| test: every queue class present | PASS | all classes present |
| train: every priority class present | PASS | all classes present |
| test: every priority class present | PASS | all classes present |
| train: every (queue, priority) combination present | PASS | 0 missing |
| test: every (queue, priority) combination present | PASS | 0 missing |
| Smallest test (queue, priority) cell >= 10 | WARNING | smallest test cell has 8 rows (per-cell metrics will be noisy) |
| Conflicting-label groups kept together | PASS | 0 split across train/test |
| No test row reaches a grouping threshold against train (grouping measures) | PASS | 0 rows |
| train: original Stage 3 columns unchanged | PASS |  |
| train: tokens: all values are strings | PASS |  |
| train: lemmatized_text: all values are strings | PASS |  |
| train: processed_text: all values are strings | PASS |  |
| train: tokens: valid JSON arrays of strings | PASS |  |
| train: tokens: no empty token lists | PASS |  |
| train: tokens: no whitespace-only tokens | PASS |  |
| train: lemmatized_text: token count equals tokens count | PASS |  |
| train: lemmatized_text/processed_text: single spaces, no outer spaces | PASS |  |
| train: processed_text: no empty rows | PASS | 0 empty rows |
| train: placeholder <email> preserved | PASS | cleaned_text=2, processed_text=2 |
| train: placeholder <name> preserved | PASS | cleaned_text=6, processed_text=6 |
| train: placeholder <tel_num> preserved | PASS | cleaned_text=193, processed_text=193 |
| train: placeholder <acc_num> preserved | PASS | cleaned_text=52, processed_text=52 |
| train: protected words (negation, urgency, intent, domain terms): exact counts kept | PASS | 68,914 protected tokens checked, 0 mismatches |
| train: urgency word 'serious' never removed | PASS | 0 occurrences lost |
| test: original Stage 3 columns unchanged | PASS |  |
| test: tokens: all values are strings | PASS |  |
| test: lemmatized_text: all values are strings | PASS |  |
| test: processed_text: all values are strings | PASS |  |
| test: tokens: valid JSON arrays of strings | PASS |  |
| test: tokens: no empty token lists | PASS |  |
| test: tokens: no whitespace-only tokens | PASS |  |
| test: lemmatized_text: token count equals tokens count | PASS |  |
| test: lemmatized_text/processed_text: single spaces, no outer spaces | PASS |  |
| test: processed_text: no empty rows | PASS | 0 empty rows |
| test: placeholder <email> preserved | PASS | cleaned_text=0, processed_text=0 |
| test: placeholder <name> preserved | PASS | cleaned_text=6, processed_text=6 |
| test: placeholder <tel_num> preserved | PASS | cleaned_text=41, processed_text=41 |
| test: placeholder <acc_num> preserved | PASS | cleaned_text=8, processed_text=8 |
| test: protected words (negation, urgency, intent, domain terms): exact counts kept | PASS | 17,363 protected tokens checked, 0 mismatches |
| test: urgency word 'serious' never removed | PASS | 0 occurrences lost |
| Saved train: can be reopened | PASS | 15,497 rows |
| Saved train: row count and columns match | PASS |  |
| Saved train: source_row_id matches | PASS |  |
| Saved train: labels, text, NLP and group columns match | PASS |  |
| Saved train: no NaN in text columns after loading | PASS |  |
| Saved train: 25 MiB format rule respected | PASS | serialized 47.14 MiB -> train_Hadeel.csv.gz |
| Saved test: can be reopened | PASS | 3,874 rows |
| Saved test: row count and columns match | PASS |  |
| Saved test: source_row_id matches | PASS |  |
| Saved test: labels, text, NLP and group columns match | PASS |  |
| Saved test: no NaN in text columns after loading | PASS |  |
| Saved test: 25 MiB format rule respected | PASS | serialized 11.83 MiB -> test_Hadeel.csv |
| No dataset exists in both .csv and .csv.gz form | PASS | none |
| No validation dataset file present | PASS | none |

## 16. Output Files

| File | Format | Rows | Columns | UTF-8 size (MiB) | File size (MiB) | SHA-256 |
|---|---|---|---|---|---|---|
| `Rerun_Results/Data/Processed/train_Hadeel.csv.gz` | .csv.gz | 15,497 | 31 | 47.14 | 7.84 | `dc9829efa9523e2b1cb93a0d7fd1bfa52c78eeb75402277bb9915666befa37ec` |
| `Rerun_Results/Data/Processed/test_Hadeel.csv` | .csv | 3,874 | 31 | 11.83 | 11.83 | `1abd372b9c9dcb14e9d47659b9ecea2d7147854b82bc52f733169565a7894740` |

Format rule: each dataset is saved as `.csv` when its UTF-8 size is <= 25 MiB and as `.csv.gz` otherwise; the rule is applied independently, and only one copy of each dataset exists. Read with `pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)`. Both files have the same 31 columns: the 26 Stage 3 columns, `tokens`, `lemmatized_text`, `processed_text`, `group_id`, `label_conflict_group`.

## 17. Execution Environment and Reproducibility Manifest

- Python 3.13.18 on Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43
- Random seed: 42; folds: 5; test fold: 0

```json
{
  "grouping_spec": [
    [
      "W1_proc",
      0.7
    ],
    [
      "W12_clean",
      0.7
    ],
    [
      "C35_clean",
      0.7
    ]
  ],
  "input": {
    "file": "Rerun_Results/Data/Processed/text_cleaning_processed_Safa.csv.gz",
    "rows": 19371,
    "sha256": "48f0e271e295701d0bdb369e60c93fe264eeee16de7e3dde54940bbe62c4402b"
  },
  "min_edge_similarity": 0.6,
  "n_folds": 5,
  "outputs": {
    "test": {
      "columns": 31,
      "file": "Rerun_Results/Data/Processed/test_Hadeel.csv",
      "file_bytes": 12399500,
      "rows": 3874,
      "sha256": "1abd372b9c9dcb14e9d47659b9ecea2d7147854b82bc52f733169565a7894740"
    },
    "train": {
      "columns": 31,
      "file": "Rerun_Results/Data/Processed/train_Hadeel.csv.gz",
      "file_bytes": 8221628,
      "rows": 15497,
      "sha256": "dc9829efa9523e2b1cb93a0d7fd1bfa52c78eeb75402277bb9915666befa37ec"
    }
  },
  "packages": {
    "en_core_web_sm": "3.8.0",
    "numpy": "2.5.3",
    "pandas": "3.0.5",
    "scikit-learn": "1.9.1",
    "scipy": "1.18.1",
    "spacy": "3.8.18"
  },
  "python": "3.13.18",
  "random_state": 42,
  "script": "Preprocessing/Dataset_Preparation_Hadeel.py",
  "size_limit_bytes": 26214400,
  "spacy_model": "en_core_web_sm",
  "test_fold": 0
}
```

## 18. Warnings, Limitations and Final Result

Warnings raised by the checks:

- Smallest test (queue, priority) cell >= 10: smallest test cell has 8 rows (per-cell metrics will be noisy)

Limitations:

- Grouping depends on the similarity measures and thresholds; it reduces but cannot prove the absence of leakage.
- Stratification is approximate because whole groups move together.
- Lemmatization quality is limited by lower-cased input and the small spaCy model.
- Protected-term lists are a judgement and can be edited at the top of the script.
- Label noise in near-duplicate groups is documented, not corrected.
- Results depend on the installed package versions listed above.
- The held-out test set is excluded from classifier training, transformation fitting, hyperparameter tuning, and model selection, while participating in documented downstream preprocessing/validation steps (German text correction, approved manual exclusion of `source_row_id = 9697`, descriptive validation, and final held-out scoring; final modeling dataset: 19,370 rows = 15,497 train + 3,873 test).

Final status: **PASSED WITH WARNINGS**
