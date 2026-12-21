# Changelog

## Final repair (2026-12-21)
### Added
* `Application/app.py`, `Application/inference.py`, `Application/export_inference_bundle.py` - Streamlit app (none existed before).
* `setup_windows.ps1`, `run_pipeline_windows.ps1`, `run_app_windows.ps1`, `WINDOWS_SETUP.md`.
* `validate_environment.py`, `validate_outputs.py`, `generate_reports.py` (outputs in `Reports/Auto/`).
* `tests/` pytest suite; `.gitattributes` (LF for text files so SHA-256 manifests survive Windows checkouts).
* `Reports/Execution_Logs/` evidence; `Reports/Team_Contribution_Verification.md`.
* Documentation: rewritten `README.md`, `METHODOLOGY.md`, `PROJECT_STRUCTURE.md`, `EXECUTION_AND_VALIDATION_REPORT.md`, `TESTING_REPORT.md`, Word documentation, presentation and speaker guide.
### Changed
* `run_unified_pipeline.py`: cross-platform; archives (moves) an existing `Rerun_Results/` instead of aborting; adds environment validation, inference export, report generation and output validation stages; writes text log + JSON metadata.
* `run_preprocessing_pipeline.py`, `run_feature_engineering_pipeline.py`, `run_models_pipeline.py`: removed the `os.name == "posix"` guard (Windows blocker), run children with UTF-8 mode.
* `05_Feature_Evaluation_Safa.py`: loads `04_Feature_Integration_Raneem.py` by path; the temporary `04_Feature_Integration.py` alias copy made by the runner is gone.
* `Evaluation/evaluate_models.py`, `Models/Model_Comparison/compare_models.py`: SHA-256 of text artifacts is CRLF-tolerant; ID-order hash uses an explicit `\n` line terminator (pandas would otherwise write `\r\n` on Windows and break the manifest check).
* `requirements.txt`: added `streamlit==1.68.0`, `pytest==9.2.0`; per-model requirement files are superseded (they pinned older versions: e.g. Model_One scikit-learn 1.8.0 / Python 3.12, Random Forest joblib 1.5.3).
### Preserved
* All team scripts, datasets, features, models, reports, `Archive/`, git history. The previous `Rerun_Results/` was moved to `Archive/Rerun_Results_before_full_run_<timestamp>/`.
### Known differences after regeneration
* Language-detection confidence columns (`detection_confidence`, `english_confidence`) differ from the previous run by at most 3e-15 (floating-point noise) in about 10% of rows; every text, label, group and split value is identical.

### Added (documentation, final delivery)
* `Deliverables/SmartTicket-NLP-Project-Documentation.docx`, `SmartTicket-NLP-Project-Presentation.pptx`, `Presentation-Speaker-Guide.docx` and their build scripts (`Deliverables/build/`: `collect_facts.py`, `make_figures.py`, `build_docx.js`, `build_pptx.js`, `build_guide.py`, `tocpass.py`).
* `README.md` rewritten (original kept as `Archive/README_original_before_final_repair.md`); `PROJECT_STRUCTURE.md`, `METHODOLOGY.md`, `EXECUTION_AND_VALIDATION_REPORT.md`, `TESTING_REPORT.md`, `Reports/Preservation_Audit.md`.
