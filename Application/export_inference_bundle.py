#!/usr/bin/env python3
"""SmartTicket-NLP | Pipeline stage 5: register the inference artifacts used by the Streamlit app.

The trained model files already contain the training-fitted TF-IDF vectoriser, the scaler and the
classifier (see Models/*). This stage does NOT re-train anything. It

* reads the CV-frozen winners (Models/Model_Comparison/cv_selection.json),
* records artifact paths, SHA-256, label sets, feature dimensions and numeric-feature order in
  ``Application/inference_manifest.json``,
* runs a parity self-test on real dataset rows: the app's preprocessing must reproduce the stored
  ``processed_text`` and numerical features exactly, and the app's predictions must equal the
  predictions obtained from the stored feature matrices.

Exit code 1 if any parity check fails.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
from inference import ARTIFACTS, NUMERIC_COLUMNS, TicketPredictor  # noqa: E402

N_SAMPLE = 300


def main() -> int:
    predictor = TicketPredictor()
    manifest = {"generated": datetime.now().astimezone().isoformat(), "models": {}, "numeric_feature_order": NUMERIC_COLUMNS}
    for tm in (predictor.queue, predictor.priority):
        manifest["models"][tm.target] = {
            "model": tm.model_name, "artifact": tm.artifact.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(tm.artifact.read_bytes()).hexdigest(), "classes": tm.classes,
            "n_features": tm.n_features, "numeric_columns": tm.numeric_columns,
            "tfidf_vocabulary_size": len(tm.vectorizer.vocabulary_),
        }
    test = pd.read_csv(ROOT / "Data/Processed/test_Hadeel_model_ready.csv")
    extra = pd.read_csv(ROOT / "Features/Remas/extra_features_test.csv").set_index("source_row_id")
    sample = test.sample(n=min(N_SAMPLE, len(test)), random_state=42)
    text_bad = num_bad = pred_bad = 0
    for r in sample.itertuples():
        prep = predictor.preprocess(r.subject, r.body)
        if prep["processed_text"] != r.processed_text:
            text_bad += 1
        ref = extra.loc[r.source_row_id, NUMERIC_COLUMNS].tolist()
        if [prep["numeric"][c] for c in NUMERIC_COLUMNS] != ref:
            num_bad += 1
        out = predictor.predict(r.subject, r.body)
        for tm in (predictor.queue, predictor.priority):
            stored = tm.feature_matrix(r.processed_text, dict(zip(NUMERIC_COLUMNS, ref)))
            if str(tm.model.predict(stored)[0]) != out[tm.target]["label"]:
                pred_bad += 1
    ok = (text_bad, num_bad, pred_bad) == (0, 0, 0)
    manifest["parity_self_test"] = {"rows_checked": len(sample), "processed_text_mismatches": text_bad,
                                    "numeric_feature_mismatches": num_bad, "prediction_mismatches": pred_bad,
                                    "status": "PASS" if ok else "FAIL"}
    (APP / "inference_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["parity_self_test"], indent=2))
    print("Selected models:", {k: v["model"] for k, v in manifest["models"].items()})
    print("Wrote Application/inference_manifest.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
