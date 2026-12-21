# Final Pipeline Report (automatic)

_Generated automatically by `generate_reports.py` on 2026-12-21 18:11:54 +03. All values are computed from the files listed under **Sources**; nothing is hard-coded._

**Sources**
- `Reports/Execution_Logs/unified_pipeline_20261221_175512.json`
- `Reports/Execution_Logs/environment_validation.json`

- Run id: `20261221_175512`
- Finished: 2026-12-21T18:08:52.985777+03:00
- Python: 3.13.18 on Linux-6.18.44-fc-v3140-x86_64-with-glibc2.39
- Total stage time: **820.4 s**
- Final status: **PASS**
- Environment validation: **PASS**

## Stage durations and status

| stage | script | elapsed_seconds | exit_code | status |
|---|---|---|---|---|
| 0/7 - Environment validation | validate_environment.py | 2.0 | 0 | PASS |
| 1/7 - Preprocessing (7 team stages) | run_preprocessing_pipeline.py | 443.2 | 0 | PASS |
| 2/7 - Exploratory Data Analysis | EDA/EDA_Raneem.py | 3.8 | 0 | PASS |
| 3/7 - Feature Engineering (6 team stages) | run_feature_engineering_pipeline.py | 79.6 | 0 | PASS |
| 4/7 - CV splits, model training, CV comparison, final evaluation | run_models_pipeline.py | 279.7 | 0 | PASS |
| 5/7 - Inference artifact export | Application/export_inference_bundle.py | 4.7 | 0 | PASS |
| 6/7 - Automatic report generation | generate_reports.py | 4.9 | 0 | PASS |
| 7/7 - Output validation | validate_outputs.py | 2.5 | 0 | PASS |

## Section reports

| report | status |
|---|---|
| preprocessing | PASS |
| eda | GENERATED |
| feature_engineering | PASS |
| model_training | PASS |
| model_evaluation | PASS |

## Dependency versions

| package | version |
|---|---|
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| matplotlib | 3.11.2 |
| spacy | 3.8.18 |
| en-core-web-sm | 3.8.0 |
| lingua-language-detector | 2.2.0 |
| tabulate | 0.10.0 |
| streamlit | 1.68.0 |
| pytest | 9.2.0 |

## Errors and warnings

None.
