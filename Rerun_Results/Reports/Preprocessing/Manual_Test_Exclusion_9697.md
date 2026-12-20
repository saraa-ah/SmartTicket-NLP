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

- Input SHA-256: `f3de95f0fa0ea5c6022cbc5ad5b3e43cf1c60b0eb755f2e21bc1b2735b9a7c76`
- Output SHA-256: `7e287f7dfa7c2b2a11f9174d323eae6cbdbe47fa9342355502a7657e3d9e921d`
