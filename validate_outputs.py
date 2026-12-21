#!/usr/bin/env python3
"""SmartTicket-NLP | Pipeline stage 7: validate real outputs and cross-check generated reports.

Every check is executed here; nothing is assumed. Results are written to
Reports/Execution_Logs/output_validation.json. Exit code 1 when at least one check FAILs.
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
CHECKS: list[dict] = []
QUEUES = {"Billing and Payments", "Customer Service", "General Inquiry", "Human Resources", "IT Support",
          "Product Support", "Returns and Exchanges", "Sales and Pre-Sales", "Service Outages and Maintenance", "Technical Support"}
PRIORITIES = {"low", "medium", "high"}


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def main() -> int:
    required = [
        "Data/Processed/train_Hadeel_english_corrected.csv.gz", "Data/Processed/test_Hadeel_model_ready.csv",
        "Features/Safa/queue_train_features.npz", "Features/Safa/priority_train_features.npz",
        "Features/Remas/extra_features_train.csv", "Models/Shared/queue_cv_splits.npz",
        "Models/Model_Comparison/cv_comparison.csv", "Models/Model_Comparison/cv_selection.json",
        "Evaluation/test_comparison.csv", "Evaluation/evaluation_manifest.json", "Evaluation/Evaluation_Report.md",
        "Application/inference_manifest.json", "Reports/Auto/preprocessing_report.md", "Reports/Auto/eda_report.md",
        "Reports/Auto/feature_engineering_report.md", "Reports/Auto/model_training_report.md",
        "Reports/Auto/model_evaluation_report.md",
    ]
    missing = [r for r in required if not (ROOT / r).is_file()]
    check("Required output files exist", not missing, "missing: " + ", ".join(missing) if missing else f"{len(required)} files")
    if missing:
        return finish()

    cols = ["source_row_id", "group_id", "processed_text", "queue", "priority"]
    tr = pd.read_csv(ROOT / "Data/Processed/train_Hadeel_english_corrected.csv.gz")
    te = pd.read_csv(ROOT / "Data/Processed/test_Hadeel_model_ready.csv")
    check("Dataset dimensions", (len(tr), len(te), tr.shape[1], te.shape[1]) == (15497, 3873, 31, 31), f"train {tr.shape}, test {te.shape}")
    check("Required columns present", all(c in tr and c in te for c in cols))
    check("No missing values in key columns", not tr[cols].isna().any().any() and not te[cols].isna().any().any())
    check("source_row_id unique", tr.source_row_id.is_unique and te.source_row_id.is_unique)
    check("Train/test source_row_id overlap = 0", not set(tr.source_row_id) & set(te.source_row_id))
    check("Train/test group_id overlap = 0", not set(tr.group_id) & set(te.group_id))
    check("Train/test processed_text overlap = 0", not set(tr.processed_text) & set(te.processed_text))
    check("Manually excluded ticket 9697 absent from test", 9697 not in set(te.source_row_id))
    check("Queue labels valid", set(tr.queue) == QUEUES == set(te.queue), f"{tr.queue.nunique()} queues")
    check("Priority labels valid", set(tr.priority) == PRIORITIES == set(te.priority))
    check("processed_text non-empty", (tr.processed_text.str.strip() != "").all() and (te.processed_text.str.strip() != "").all())

    for target, width in (("queue", None), ("priority", None)):
        for split, n in (("train", len(tr)), ("test", len(te))):
            m = sparse.load_npz(ROOT / f"Features/Safa/{target}_{split}_features.npz")
            check(f"Feature matrix {target}/{split} rows = dataset rows", m.shape[0] == n and np.isfinite(m.data).all(), f"shape {m.shape}")

    sel = json.loads((ROOT / "Models/Model_Comparison/cv_selection.json").read_text(encoding="utf-8"))["winners"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tgt, path, kind in [
            ("queue", "Models/Model_One/artifacts/best_queue_logistic_regression.joblib", "bundle"),
            ("priority", "Models/Model_One/artifacts/best_priority_logistic_regression.joblib", "bundle"),
            ("queue", "Models/Model_Two/best_queue_linear_svc.joblib", "bundle"),
            ("priority", "Models/Model_Two/best_priority_linear_svc.joblib", "bundle"),
            ("queue", "Models/Model_Three/models/best_queue_multinomial_nb.joblib", "bundle"),
            ("priority", "Models/Model_Three/models/best_priority_multinomial_nb.joblib", "bundle"),
            ("queue", "Models/Random_Forest/best_queue_model.joblib", "pipeline"),
            ("priority", "Models/Random_Forest/best_priority_model.joblib", "pipeline")]:
            obj = joblib.load(ROOT / path)
            model = obj["model"] if isinstance(obj, dict) else obj.named_steps["classifier"]
            valid = QUEUES if tgt == "queue" else PRIORITIES
            exp = 47713 if tgt == "queue" else 47718
            check(f"Model loads & compatible: {path}", set(map(str, model.classes_)) == valid and model.n_features_in_ == exp,
                  f"{type(model).__name__}, n_features_in_={model.n_features_in_}")

    manifest = json.loads((ROOT / "Evaluation/evaluation_manifest.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(ROOT / "Evaluation/test_comparison.csv")
    check("Evaluation: all 8 models MATCHED_VERSION", len(comp) == 8 and set(comp.compatibility_status) == {"MATCHED_VERSION"})
    check("Evaluation test size = 3873", set(comp.n_test) == {3873})
    winners = {t: comp[(comp.target == t) & (comp.selected_by_cv.astype(str) == "True")].model.tolist() for t in ("queue", "priority")}
    check("CV-selected models match cv_selection.json", all(winners[t] == [sel[t]] for t in sel), str(winners))

    # --- generated reports must agree with the underlying CSV/JSON -------------------------------
    rep = json.loads((ROOT / "Reports/Auto/model_evaluation_report.json").read_text(encoding="utf-8"))
    md = (ROOT / "Reports/Auto/model_evaluation_report.md").read_text(encoding="utf-8")
    ok_json = all(abs(rep["per_target"][t]["selected_test_macro_f1"] - float(comp[(comp.target == t) & (comp.model == sel[t])].macro_f1.iloc[0])) < 1e-12 for t in sel)
    check("Auto evaluation JSON == Evaluation/test_comparison.csv", ok_json)
    check("Auto evaluation Markdown contains every test macro-F1 (4 dp)", all(f"{v:.4f}" in md for v in comp.macro_f1))
    cvmd = (ROOT / "Reports/Auto/model_training_report.md").read_text(encoding="utf-8")
    cv = pd.read_csv(ROOT / "Models/Model_Comparison/cv_comparison.csv")
    check("Auto training Markdown contains every CV macro-F1 (4 dp)", all(f"{v:.4f}" in cvmd for v in cv.mean_macro_f1))
    pp = json.loads((ROOT / "Reports/Auto/preprocessing_report.json").read_text(encoding="utf-8"))
    check("Auto preprocessing report status PASS", pp.get("status") == "PASS")
    fe = json.loads((ROOT / "Reports/Auto/feature_engineering_report.json").read_text(encoding="utf-8"))
    check("Auto feature report status PASS", fe.get("status") == "PASS")
    inf = json.loads((ROOT / "Application/inference_manifest.json").read_text(encoding="utf-8"))
    check("Application parity self-test PASS", inf["parity_self_test"]["status"] == "PASS", str(inf["parity_self_test"]))
    return finish()


def finish() -> int:
    fails = [c for c in CHECKS if c["status"] == "FAIL"]
    out = ROOT / "Reports" / "Execution_Logs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "output_validation.json").write_text(json.dumps({
        "generated": datetime.now().astimezone().isoformat(), "pass": len(CHECKS) - len(fails), "fail": len(fails), "checks": CHECKS}, indent=2), encoding="utf-8")
    print(f"\nOUTPUT VALIDATION: {len(CHECKS) - len(fails)} PASS, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
