# EDA Report (automatic)

_Generated automatically by `generate_reports.py` on 2026-12-21 22:33:57 Jordan Standard Time. All values are computed from the files listed under **Sources**; nothing is hard-coded._

**Sources**
- `Data/Processed/train_Hadeel_english_corrected.csv.gz`
- `Data/Processed/test_Hadeel_model_ready.csv`

The modeling dataset has **19,370** tickets (15,497 train, 3,873 test).

## Queue distribution

| queue | count | percent |
|---|---|---|
| Technical Support | 5,701 | 29.4300 |
| Product Support | 3,583 | 18.5000 |
| Customer Service | 2,840 | 14.6600 |
| IT Support | 2,323 | 11.9900 |
| Billing and Payments | 1,899 | 9.8000 |
| Returns and Exchanges | 994 | 5.1300 |
| Service Outages and Maintenance | 784 | 4.0500 |
| Sales and Pre-Sales | 577 | 2.9800 |
| Human Resources | 401 | 2.0700 |
| General Inquiry | 268 | 1.3800 |

Imbalance ratio (largest/smallest): **21.27:1**

## Priority distribution

| priority | count | percent |
|---|---|---|
| medium | 7,849 | 40.5200 |
| high | 7,525 | 38.8500 |
| low | 3,996 | 20.6300 |

Imbalance ratio: **1.96:1**

## Text length (training set only)

| measure | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| raw_cleaned_tokens | 15497.00 | 58.79 | 26.99 | 4.00 | 36.00 | 59.00 | 82.00 | 175.00 |
| processed_tokens | 15497.00 | 39.09 | 16.79 | 3.00 | 25.00 | 40.00 | 54.00 | 115.00 |

Vocabulary (whitespace types, training only): cleaned **9,971** -> processed **3,691**.

## Queue x Priority cross-tabulation

| queue | high | low | medium |
|---|---|---|---|
| Billing and Payments | 573 | 415 | 911 |
| Customer Service | 522 | 978 | 1,340 |
| General Inquiry | 41 | 156 | 71 |
| Human Resources | 45 | 197 | 159 |
| IT Support | 1,109 | 213 | 1,001 |
| Product Support | 1,054 | 696 | 1,833 |
| Returns and Exchanges | 218 | 380 | 396 |
| Sales and Pre-Sales | 106 | 204 | 267 |
| Service Outages and Maintenance | 551 | 96 | 137 |
| Technical Support | 3,306 | 661 | 1,734 |

![EDA overview](eda_overview.png)

## Observations (derived from the numbers above)

- The majority queue is **Technical Support** (29.43%), the smallest is **General Inquiry** (1.38%): macro-averaged metrics are required.
- Priority is milder: 1.96:1.
- Detailed figures by the EDA author are in `EDA/Figures_Raneem/`; the original narrative report is `Reports/EDA/Final_EDA_Report_Hadeel.md`.
