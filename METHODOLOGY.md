# Methodology

## 1. Task
Two independent multi-class text-classification targets from `subject` + `description`: queue (10 classes, imbalance 21.27:1) and priority (3 classes, 1.96:1).

## 2. Data preparation
28,587 raw tickets, 19,371 English candidates (Lingua; 8,883 non-English and 333 uncertain excluded), no exact duplicates, text cleaning (case, URLs, e-mails, markup; placeholders and `? ! , . - _ / '` kept), spaCy tokenisation and lemmatisation with a protected stop-word list, near-duplicate grouping by cosine similarity (threshold 0.70), `StratifiedGroupKFold` 80/20 split on (queue, priority) grouped by `group_id`, reviewed German-term dictionary (300 tickets), one approved manual exclusion (source_row_id 9697), and 43 automatic validation checks. Final: 15,497 train and 3,873 test tickets.

## 3. Features
TF-IDF unigrams+bigrams (`lowercase=False`, `token_pattern=\S+`, `min_df=2`, `max_df=0.95`, sublinear tf, L2, float32), fitted on training data only: 47,713 features. Priority additionally uses five numeric features (`word_count`, `char_count`, `subject_length`, `body_length`, `has_subject`) scaled by a training-only StandardScaler (min-max with clipping for Naive Bayes): 47,718 features. Task 2 (n-grams, chi-square) and Task 5 (experiments A-I) chose this configuration by 3-fold group-aware CV with an SGD baseline.

## 4. Models and selection
Logistic Regression (Sara), Linear SVM (Hadeel), Multinomial Naive Bayes (Remas), Random Forest (Safa); shared saved 3-fold group-aware folds; class-balanced weights; hyperparameters by mean CV macro-F1. Winners frozen in `Models/Model_Comparison/cv_selection.json` before test scoring: **Linear SVM** (queue), **Logistic Regression** (priority).

## 5. Evaluation
Held-out test macro-F1 (primary), accuracy, macro precision/recall, weighted-F1, per-class reports and confusion matrices; compatibility audit of all eight saved models; SHA-256 manifest.

## 6. Leakage controls
Group-aware splits; fitting inside training folds only; test set transform-only; documented list of the (label-independent) steps in which the test set was touched (see README section 2).

## 7. What was deliberately not done
No label rewriting, no tuning on the test set, no change of the methodology to improve metrics. The final repair changed only portability, packaging, reporting and added the application.
