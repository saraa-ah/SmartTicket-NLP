# Manual Test Exclusion — source_row_id 9697

## Purpose

This step applies the approved manual exclusion of one reviewed ticket
from the held-out Test dataset.

This is an explicit manual exception. It is not an automatic duplicate
removal rule, does not change the frozen grouping thresholds, and does
not modify the Training dataset.

## Execution details

- Input file: `Rerun_Results/Data/Processed/test_Hadeel_english_corrected.csv`
- Output file: `Rerun_Results/Data/Processed/test_Hadeel_model_ready.csv`
- Identifier column: `source_row_id`
- Excluded identifier: `9697`
- Records found before exclusion: 3874
- Matching records found: 1
- Records excluded: 1
- Records remaining: 3873

## Validation

- Exactly one matching record was found.
- Exactly one record was removed from Test.
- The excluded identifier is absent from the saved output.
- The output contains unique `source_row_id` values.
- The saved output was reloaded and validated successfully.
- The Training dataset was not modified by this script.

## Rationale

The exclusion is an approved manual risk-control decision following
review of a known similar-ticket pair. The pair did not meet the frozen
Stage 4 direct-link thresholds. Therefore, this action is documented
as a manual exception rather than an automatic grouping or threshold change.

## File integrity

- Input SHA-256: `de1cee83c52726814cc77cb83f04a61859f0121dca6e582f33b3e91f552784ba`
- Output SHA-256: `c3e0ae4dbf32bc6619132e5e7edb59274e0665a6fa8cb52e2aad49a792c7521a`
