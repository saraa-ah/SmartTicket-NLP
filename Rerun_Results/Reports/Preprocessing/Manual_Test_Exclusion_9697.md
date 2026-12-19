# Manual Test Exclusion Record

- Decision: approved manual exclusion of one ticket from the held-out Test set.
- Ticket identifier: `9697` (`source_row_id`).
- Scope: Test only; Train and Stage 3 source data are unchanged.
- Timing: after Stage 4 grouped split and German text correction, before preprocessing validation and Feature Engineering.
- Rationale: documented manual risk-control decision after review of the known similar ticket pair; the pair did not meet the frozen Stage 4 direct-link thresholds, so this exclusion is an explicit manual exception, not an outcome of automatic grouping or a change to its thresholds.
- Rows before: 3,874.
- Rows removed: 1.
- Rows after: 3,873.
- Input SHA-256: `5b1c7c8921b8d2705443023b9030a03ab594138d48a1b372b2908d50c705c51d`.
- Output SHA-256: `d34a475fc81a04a05412caf3e42b15df8828ba3ca7709ff5595dcbc53686b094`.
- Validation: PASS; exactly one matching row removed, no other row intentionally modified.
