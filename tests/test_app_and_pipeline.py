"""Streamlit application start-up, report/CSV consistency, and pipeline integrity."""
import json
import re
import subprocess
import sys

import pandas as pd


def test_streamlit_app_starts_and_predicts(root):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(root / "Application/app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    at.text_input[0].set_value("Charged twice for invoice")
    at.text_area[0].set_value("I was charged twice for my last payment and need a refund of the duplicate charge on my invoice.")
    [b for b in at.button if "Predict" in b.label][0].click()
    at.run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Predicted Queue" in html and "Predicted Priority" in html
    assert "Billing and Payments" in html


def test_generated_reports_match_csv(root):
    comp = pd.read_csv(root / "Evaluation/test_comparison.csv")
    md = (root / "Reports/Auto/model_evaluation_report.md").read_text(encoding="utf-8")
    for v in comp.macro_f1:
        assert f"{v:.4f}" in md
    cv = pd.read_csv(root / "Models/Model_Comparison/cv_comparison.csv")
    tr = (root / "Reports/Auto/model_training_report.md").read_text(encoding="utf-8")
    for v in cv.mean_macro_f1:
        assert f"{v:.4f}" in tr


def test_pipeline_runner_steps_exist(root):
    sys.path.insert(0, str(root))
    import run_preprocessing_pipeline as rp
    import run_feature_engineering_pipeline as rf
    import run_models_pipeline as rm
    assert [s[1] for s in rp.STEPS][0].endswith("language_filtering_sara.py")
    assert len(rp.STEPS) == 7 and all((root / s[1]).is_file() for s in rp.STEPS)
    assert len(rf.STEPS) == 6 and all(p.is_file() for _, p in rf.STEPS)
    assert len(rm.STEPS) == 7 and all(p.is_file() for _, p in rm.STEPS)


def test_no_posix_only_guard_or_absolute_paths(root):
    offenders = []
    for p in list(root.glob("*.py")) + list(root.glob("Application/*.py")) + list(root.glob("Evaluation/*.py")):
        text = p.read_text(encoding="utf-8")
        if re.search(r'os\.name\s*!=\s*["\']posix["\']', text) or "/home/hadee" in text:
            offenders.append(p.name)
    assert not offenders, offenders


def test_windows_scripts_present(root):
    for name in ("setup_windows.ps1", "run_pipeline_windows.ps1", "run_app_windows.ps1"):
        text = (root / name).read_text(encoding="utf-8")
        assert ".venv" in text and "Set-ExecutionPolicy" not in text


def test_environment_validation_script_passes(root):
    r = subprocess.run([sys.executable, str(root / "validate_environment.py"), "--no-write"],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:]


def test_evaluation_manifest_consistency(root):
    manifest = json.loads((root / "Evaluation/evaluation_manifest.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(root / "Evaluation/test_comparison.csv")
    assert len(comp) == 8 and set(comp.compatibility_status) == {"MATCHED_VERSION"}
    assert isinstance(manifest, dict) and manifest
