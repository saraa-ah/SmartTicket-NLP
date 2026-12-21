# Model One | Logistic Regression

Training included 15,497 tickets from 8,303 groups. Each target used its own three saved group-aware folds from `Models/Shared`. Only validation scores guided tuning. This training run used no test data.

## Selected settings

| Target | Classes | C | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| queue | 10 | 10 | 0.3891 ± 0.0091 | 0.3880 ± 0.0122 | 0.3185 ± 0.0051 | 0.3341 ± 0.0095 |
| priority | 3 | 1 | 0.4452 ± 0.0048 | 0.4245 ± 0.0026 | 0.4254 ± 0.0015 | 0.4247 ± 0.0022 |

Values are unweighted fold means ± population standard deviations (ddof = 0). Precision, recall and F1 give each class equal weight. Undefined scores use zero.

We tested C in [0.01, 0.1, 1.0, 10.0] with L2 regularization, lbfgs, a tolerance of 0.0001 and a limit of 3,000 iterations. We selected the highest mean Macro F1 separately for each target. Ties favor lower Macro F1 standard deviation, then smaller C.

## Overfitting analysis

For each fold, we scored the same fitted model on its training tickets and on tickets from unseen validation groups. The gap is training Macro F1 minus validation Macro F1 in percentage points. Each row averages the three folds. Bold C values mark the selections based on validation Macro F1.

| Target | C | Training Macro F1 | Validation Macro F1 | Gap (pp) |
|---|---:|---:|---:|---:|
| queue | 0.01 | 37.26% | 22.14% | +15.13 |
| queue | 0.1 | 51.06% | 27.17% | +23.89 |
| queue | 1 | 85.53% | 32.98% | +52.55 |
| queue | **10** | 99.47% | 33.41% | +66.07 |
| priority | 0.01 | 49.64% | 38.14% | +11.50 |
| priority | 0.1 | 69.26% | 41.81% | +27.45 |
| priority | **1** | 92.25% | 42.47% | +49.78 |
| priority | 10 | 99.92% | 42.26% | +57.67 |

- **Queue** at C = 10 had fold gaps from +65.00 to +67.41 points. Raising C from 1 to 10 changed training Macro F1 by +13.94 points and validation Macro F1 by +0.43 points.
- **Priority** at C = 1 had fold gaps from +49.66 to +50.00 points. Raising C from 1 to 10 changed training Macro F1 by +7.67 points and validation Macro F1 by -0.21 points.

Both selected models scored higher on training tickets in every fold. This pattern is consistent with overfitting. Training scores overstate performance on unseen ticket groups. Sparse bigrams may capture wording specific to individual groups, although these scores alone cannot establish the cause.

Larger C weakens L2 regularization. We used the gaps for diagnosis only. Model comparison uses validation scores. The test set remains reserved for final evaluation.

[Training and validation scores for every fold](../results/overfitting_by_fold.csv)

## Features and class imbalance

Each fold learned its vocabulary and IDF from training rows of `processed_text` only. Both models use the project's bigram configuration (unigrams and bigrams, min_df = 2, max_df = 0.95, sublinear TF and L2 normalization). Queue uses only text. Priority appends five features from `Features/Remas/extra_features_train.csv` in this order.

`word_count`, `char_count`, `subject_length`, `body_length`, `has_subject`.

For Priority, StandardScaler learned means and variances from each training fold. Validation used only transform. No resampling was performed. With `class_weight='balanced'`, each class received a weight of n_samples / (n_classes × class_count), recomputed from the labels of each fit. This reduces majority-class influence without changing validation frequencies. All candidates used balancing, so the scores do not isolate its effect.

## Fold checks

Training IDs and group order matched the Shared, Safa and Remas row lists and the numeric CSV. Each pair partitioned all rows with zero shared source IDs, groups or exact processed texts. Each ticket appeared in validation once per target. All classes occurred on both sides of every fold.

| Target | Fold | Train rows | Validation rows | Features |
|---|---:|---:|---:|---:|
| queue | 1 | 10,331 | 5,166 | 36,453 |
| queue | 2 | 10,331 | 5,166 | 36,922 |
| queue | 3 | 10,332 | 5,165 | 36,634 |
| priority | 1 | 10,331 | 5,166 | 36,617 |
| priority | 2 | 10,331 | 5,166 | 36,898 |
| priority | 3 | 10,332 | 5,165 | 36,652 |

## Final training and verification

After selection, each transformation and classifier was refitted on all training rows. The two reference training matrices from `Features/Safa` were used only for verification. Feature order matched `selected_feature_config.json`.

- queue used 47,712 features. Maximum absolute difference from the reference matrix was 0.
- priority used 47,717 features. Maximum absolute difference from the reference matrix was 0.

Both saved bundles reproduced all training-row predictions after reloading. This check verifies serialization only.

See [fold results](../results/cv_fold_results.csv), [all settings](../results/cv_metrics_by_C.csv) and [selected hyperparameters](../results/best_hyperparameters.json).
