# Final Preprocessing Validation — Hadeel

> **Document Status (Historical Copy):** This file is an earlier preprocessing-directory copy. The canonical validation report is [`Reports/EDA/Final_Preprocessing_Validation_Hadeel.md`](../EDA/Final_Preprocessing_Validation_Hadeel.md).

Input: train_Hadeel_english_corrected.csv.gz and test_Hadeel_model_ready.csv. EDA is read-only; no upstream files or labels were modified.

## Critical checks

- **PASS** — Missing processed texts: 0
- **PASS** — Empty processed texts: 0
- **PASS** — Missing department labels: 0
- **PASS** — Missing priority labels: 0
- **PASS** — Missing source IDs: 0
- **PASS** — Duplicate source IDs: 0
- **PASS** — Train-test ID overlap: 0
- **PASS** — Train-test group overlap: 0
- **PASS** — Train-test text overlap: 0
- **PASS** — Input SHA/MD5 checksums unchanged during execution.
- **PASS** — All six requested figure paths exist.
- **INFO** — Historical Stage-4 conflict count match: False; the discrepancy requires reconciliation with the historical grouping method.
- **PASS** — Text length, word frequency and vocabulary analyses use the training set only.

## Scope and limitations

- Only exact train/test ID, group and processed-text overlaps are checked; near-duplicates or other leakage mechanisms are not ruled out.
- Blank values in noncritical metadata are reported descriptively; only critical text, label, and identifier problems cause failure.
- Text lengths and vocabulary use whitespace tokenization and should be treated as approximate.
- If a critical check fails, execution stops and these reports are not regenerated.
