# Testing Report

Suite: `tests/` (pytest 9.2.0, Python 3.13.18, Linux). **Result: 48 passed, 0 failed** (8.4 s; log `Reports/Execution_Logs/pytest_linux_final.log`; earlier run `pytest_linux_20261221_181209.log`).

**Not covered:** the suite has not been run on Windows. The tests use the real project data, artifacts and models; no predictions are mocked.

Run: `.venv/bin/python -m pytest -q tests` (Windows: `.venv\Scripts\python -m pytest -q tests`).

| Test file | Tests | Covers |
|---|---:|---|
| `test_app_and_pipeline.py` | 7 | Streamlit start-up and real prediction (AppTest), report/CSV consistency, pipeline integrity |
| `test_data.py` | 10 | Dataset loading, schema, label sets, id alignment, train/test separation |
| `test_features.py` | 6 | Feature definitions, TF-IDF configuration, scaler fitted on training only, matrix dimensions |
| `test_inference.py` | 6 | Real predictions, determinism, empty input, no fitting at inference, parity with training preprocessing |
| `test_models.py` | 11 | Model loading, compatibility, reproduction of reported test macro-F1, CV selection |
| `test_preprocessing.py` | 8 | Text cleaning, tokenisation, stop-words, lemmas, group separation |

## All tests

### test_app_and_pipeline.py
- `test_streamlit_app_starts_and_predicts`
- `test_generated_reports_match_csv`
- `test_pipeline_runner_steps_exist`
- `test_no_posix_only_guard_or_absolute_paths`
- `test_windows_scripts_present`
- `test_environment_validation_script_passes`
- `test_evaluation_manifest_consistency`

### test_data.py
- `test_raw_dataset_loads`
- `test_final_dimensions`
- `test_required_columns_and_types`
- `test_no_missing_in_key_columns`
- `test_ids_unique`
- `test_label_sets`
- `test_train_test_separation`
- `test_manual_exclusion_of_ticket_9697`
- `test_processed_text_not_empty`
- `test_shared_cv_row_ids_match_training_set`

### test_features.py
- `test_numeric_feature_files_aligned`
- `test_numeric_features_definition`
- `test_tfidf_configuration_and_training_only_fit`
- `test_feature_dimensions`
- `test_scaler_is_fitted_on_training_data_only`
- `test_column_selector_transformer`

### test_inference.py
- `test_predictions_on_real_dataset_tickets`
- `test_predict_does_not_fit_anything`
- `test_predictions_are_deterministic`
- `test_billing_ticket_is_routed_to_billing`
- `test_empty_input_rejected`
- `test_feature_dimension_guard`

### test_models.py
- `test_model_loads_without_version_warning[key0]`
- `test_model_loads_without_version_warning[key1]`
- `test_model_loads_without_version_warning[key2]`
- `test_model_loads_without_version_warning[key3]`
- `test_model_loads_without_version_warning[key4]`
- `test_model_loads_without_version_warning[key5]`
- `test_model_loads_without_version_warning[key6]`
- `test_model_loads_without_version_warning[key7]`
- `test_selected_models_frozen`
- `test_reported_test_f1_is_reproduced`
- `test_cv_splits_have_no_group_overlap`

### test_preprocessing.py
- `test_cleaning_casefold_and_whitespace`
- `test_cleaning_removes_br_url_email_and_escapes`
- `test_cleaning_preserves_placeholders_and_punctuation`
- `test_cleaning_handles_missing`
- `test_cleaning_does_not_tokenise_or_lemmatise`
- `test_spacy_tokenization_stopwords_lemmas`
- `test_preprocessing_reproduces_stored_processed_text`
- `test_missing_subject_is_handled`

## Other verification

- `validate_outputs.py`: 33 PASS / 0 FAIL (`Reports/Execution_Logs/output_validation.json`).
- `validate_environment.py`: 27 PASS / 0 WARN / 0 FAIL on Linux (`environment_validation.json`).
- Parity check of the application's preprocessing against stored columns: 1,200 train/test tickets, 0 mismatches; end-to-end agreement of 300 saved-model predictions.
- Real browser run of the Streamlit server with a prediction (screenshot `streamlit_app_screenshot_linux.png`).
