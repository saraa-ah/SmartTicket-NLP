# Language Filtering Validation Report

## Method
- Stratified random sample: 100 accepted and 100 excluded
- Random seed: 42
- Ground truth: manually reviewed body text
- Uncertain records excluded from metric calculation

## Sample Results

| Metric | Value |
|---|---:|
| Accuracy | 99.50% |
| Precision | 100.00% |
| Recall | 99.01% |
| F1-score | 99.50% |

## Confusion Matrix

| | Actual English | Actual Non-English |
|---|---:|---:|
| Predicted English | 100 | 0 |
| Predicted Non-English | 1 | 99 |

## Estimated Dataset-Level Metrics

| Metric | Estimate |
|---|---:|
| Accuracy | 99.68% |
| Precision | 100.00% |
| Recall | 99.53% |
| F1-score | 99.76% |

## Review Summary
- Reviewed records: 200
- Uncertain records: 0
- Total sampled: 200

## Limitations
- Estimates are based on a sample, not all records.
- The sample is stratified, so unweighted sample metrics
  do not represent the original class proportions.
- Weighted estimates account for accepted/excluded group sizes.
- Uncertain labels are excluded and may bias estimates.
- No confidence intervals are calculated.
- The original language column is not treated as ground truth.
