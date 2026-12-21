#!/usr/bin/env python3
"""SmartTicket-NLP | Automatic report generation.

Every number in the generated reports is computed from the project's real datasets, CSV/JSON
results and run metadata at execution time. Nothing is hard-coded. Reports are written to
``Reports/Auto/`` as Markdown + CSV + JSON (+ PNG charts). Existing files are copied to
``Archive/auto_reports_backups/<timestamp>/`` before being replaced.

Usage:
    python generate_reports.py            # section reports (preprocessing, EDA, features, training, evaluation)
    python generate_reports.py --final    # additionally the final pipeline report (needs run metadata JSON)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime
from importlib import metadata as md
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Reports" / "Auto"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP = ROOT / "Archive" / "auto_reports_backups" / STAMP
RERUN = ROOT / "Rerun_Results" / "Data" / "Processed"
PROC = ROOT / "Data" / "Processed"
NUM = ["word_count", "char_count", "subject_length", "body_length", "has_subject"]
PALETTE = ["#1b4f72", "#117a8b", "#e08e0b", "#8c2f39", "#5d6d7e", "#2e8b57"]


# ----------------------------------------------------------------------------- helpers
def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    data = p.read_bytes()
    if p.suffix.lower() in {".csv", ".json", ".md", ".py", ".txt"}:
        data = data.replace(b"\r\n", b"\n")
    h.update(data)
    return h.hexdigest()


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        dest = BACKUP / rel(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_df(path: Path, df: pd.DataFrame) -> None:
    write(path, df.to_csv(index=False, lineterminator="\n"))


def write_json(path: Path, obj) -> None:
    write(path, json.dumps(obj, indent=2, default=str))


def save_fig(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    if path.exists():
        dest = BACKUP / rel(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def md_table(df: pd.DataFrame, floats: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:.{floats}f}")
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def header(title: str, sources: list[Path]) -> str:
    srcs = "\n".join(f"- `{rel(s)}`" for s in sources if s.exists())
    return (f"# {title}\n\n_Generated automatically by `generate_reports.py` on "
            f"{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}. All values are computed from the "
            f"files listed under **Sources**; nothing is hard-coded._\n\n**Sources**\n{srcs}\n")


def read_first(*paths: Path, **kw) -> tuple[pd.DataFrame, Path]:
    for p in paths:
        if p.is_file():
            return pd.read_csv(p, **kw), p
    raise FileNotFoundError("none of: " + ", ".join(rel(p) for p in paths))


def counts(df: pd.DataFrame, col: str) -> pd.DataFrame:
    vc = df[col].value_counts()
    return pd.DataFrame({col: vc.index, "count": vc.values, "percent": (vc.values / len(df) * 100).round(2)})


# ----------------------------------------------------------------------------- 1. preprocessing
def preprocessing_report() -> dict:
    raw_p = ROOT / "Data" / "rowdata.csv"
    stages = [
        ("Stage 0 - raw dataset (Hadeel, acquisition)", raw_p),
        ("Stage 1 - language filtering (Sara)", RERUN / "english_candidates_Sara.csv"),
        ("Stage 2 - duplicates & missing values (Remas)", RERUN / "duplicates_missing_processed_Remas.csv"),
        ("Stage 3 - text cleaning (Safa)", RERUN / "text_cleaning_processed_Safa.csv.gz"),
        ("Stage 4 - dataset preparation: train split (Hadeel)", RERUN / "train_Hadeel.csv.gz"),
        ("Stage 4 - dataset preparation: test split (Hadeel)", RERUN / "test_Hadeel.csv"),
        ("Stage 5 - German correction: train (Hadeel)", RERUN / "train_Hadeel_english_corrected.csv.gz"),
        ("Stage 5 - German correction: test (Hadeel)", RERUN / "test_Hadeel_english_corrected.csv"),
        ("Stage 6 - manual exclusion: final test (Hadeel)", RERUN / "test_Hadeel_model_ready.csv"),
    ]
    rows, frames = [], {}
    for name, path in stages:
        if not path.is_file():                       # fall back to canonical promoted copy
            alt = PROC / path.name
            path = alt if alt.is_file() else path
        if not path.is_file():
            rows.append({"stage": name, "file": rel(path), "rows": None, "columns": None,
                         "missing_cells": None, "duplicate_source_row_id": None, "status": "MISSING"})
            continue
        df = pd.read_csv(path)
        frames[name] = df
        dup = int(df["source_row_id"].duplicated().sum()) if "source_row_id" in df else None
        rows.append({"stage": name, "file": rel(path), "rows": len(df), "columns": df.shape[1],
                     "missing_cells": int(df.isna().sum().sum()), "duplicate_source_row_id": dup, "status": "OK"})
    stage_df = pd.DataFrame(rows)
    write_df(OUT / "preprocessing_stage_counts.csv", stage_df)
    stage_df["duplicate_source_row_id"] = stage_df["duplicate_source_row_id"].map(lambda v: "n/a" if pd.isna(v) else int(v))
    stage_df["rows"] = stage_df["rows"].map(lambda v: "n/a" if pd.isna(v) else int(v))

    info: dict = {"stages": rows}
    raw = frames.get(stages[0][0])
    eng = frames.get(stages[1][0])
    if raw is not None:
        info["raw_exact_duplicate_rows"] = int(raw.duplicated().sum())
        info["raw_missing_by_column"] = {c: int(v) for c, v in raw.isna().sum().items() if v}
        info["raw_language_column_counts"] = {str(k): int(v) for k, v in raw["language"].value_counts().items()}
    if eng is not None and raw is not None:
        info["language_filter"] = {
            "raw_records": len(raw), "english_candidates": len(eng),
            "excluded_non_english_or_uncertain": len(raw) - len(eng),
            "english_candidate_percent": round(len(eng) / len(raw) * 100, 2),
            "categories_in_output": {str(k): int(v) for k, v in eng["language_filter_category"].value_counts().items()},
        }
    tr = frames.get("Stage 5 - German correction: train (Hadeel)")
    te = frames.get("Stage 5 - German correction: test (Hadeel)")
    trp = frames.get("Stage 4 - dataset preparation: train split (Hadeel)")
    tep = frames.get("Stage 4 - dataset preparation: test split (Hadeel)")
    if tr is not None and trp is not None:
        ch_tr = int(((tr["subject"].fillna("") != trp["subject"].fillna("")) | (tr["body"].fillna("") != trp["body"].fillna(""))).sum())
        ch_te = 0
        if te is not None and tep is not None:
            ch_te = int(((te["subject"].fillna("") != tep["subject"].fillna("")) | (te["body"].fillna("") != tep["body"].fillna(""))).sum())
        info["german_correction"] = {"train_tickets_changed": ch_tr, "test_tickets_changed": ch_te,
                                     "total_tickets_changed": ch_tr + ch_te,
                                     "labels_unchanged": bool(tr[["queue", "priority"]].equals(trp[["queue", "priority"]]))}
    final_te = frames.get("Stage 6 - manual exclusion: final test (Hadeel)")
    if te is not None and final_te is not None:
        removed = sorted(set(te["source_row_id"]) - set(final_te["source_row_id"]))
        info["manual_exclusion"] = {"removed_source_row_ids": [int(x) for x in removed], "rows_before": len(te), "rows_after": len(final_te)}
    if tr is not None and final_te is not None:
        info["train_test_separation"] = {
            "source_row_id_overlap": len(set(tr["source_row_id"]) & set(final_te["source_row_id"])),
            "group_id_overlap": len(set(tr["group_id"]) & set(final_te["group_id"])),
            "processed_text_overlap": len(set(tr["processed_text"]) & set(final_te["processed_text"])),
            "empty_processed_text_train": int((tr["processed_text"].fillna("").str.strip() == "").sum()),
            "empty_processed_text_test": int((final_te["processed_text"].fillna("").str.strip() == "").sum()),
            "label_conflict_groups_train": int(tr.loc[tr["label_conflict_group"].astype(str).str.lower() == "true", "group_id"].nunique()),
        }
        info["modeling_dataset_rows"] = len(tr) + len(final_te)
    cleaning_ref = frames.get("Stage 3 - text cleaning (Safa)")
    if cleaning_ref is not None:
        info["cleaning_columns_added"] = [c for c in ("cleaned_subject", "cleaned_body", "cleaned_text") if c in cleaning_ref.columns]
        info["cleaned_text_empty_rows"] = int((cleaning_ref["cleaned_text"].fillna("") == "").sum())
    if tr is not None:
        info["nlp_columns_in_final_train"] = [c for c in ("tokens", "lemmatized_text", "processed_text", "group_id", "label_conflict_group") if c in tr.columns]
        info["median_tokens_raw_vs_processed_train"] = {
            "cleaned_text_whitespace_tokens": float(tr["cleaned_text"].fillna("").str.split().str.len().median()),
            "processed_text_whitespace_tokens": float(tr["processed_text"].fillna("").str.split().str.len().median())}
    write_json(OUT / "preprocessing_report.json", info)

    md = [header("Preprocessing Report (automatic)", [OUT / "preprocessing_stage_counts.csv", raw_p]), "## Dataset size after each stage\n",
          md_table(stage_df.drop(columns=["status"])), ""]
    if "language_filter" in info:
        lf = info["language_filter"]
        md += ["## Language filtering (Stage 1)\n", f"- Raw records: **{lf['raw_records']:,}**",
               f"- English candidates retained: **{lf['english_candidates']:,}** ({lf['english_candidate_percent']}%)",
               f"- Excluded as non-English or uncertain: **{lf['excluded_non_english_or_uncertain']:,}**", ""]
    md += ["## Duplicates and missing values\n",
           f"- Exact duplicate rows in the raw file: **{info.get('raw_exact_duplicate_rows')}**",
           f"- Raw columns with missing cells: `{info.get('raw_missing_by_column')}`", ""]
    if "german_correction" in info:
        g = info["german_correction"]
        md += ["## German-related correction (Stage 5)\n", f"- Tickets whose subject/body text changed: **{g['total_tickets_changed']}** "
               f"(train {g['train_tickets_changed']}, test {g['test_tickets_changed']})", f"- Queue/priority labels unchanged: **{g['labels_unchanged']}**", ""]
    if "manual_exclusion" in info:
        m = info["manual_exclusion"]
        md += ["## Manual exclusion (Stage 6)\n", f"- Removed `source_row_id`: **{m['removed_source_row_ids']}** (test rows {m['rows_before']:,} -> {m['rows_after']:,})", ""]
    if "train_test_separation" in info:
        s = info["train_test_separation"]
        md += ["## Train/test separation checks\n", md_table(pd.DataFrame(list(s.items()), columns=["check", "value"])), "",
               f"Final modeling dataset: **{info['modeling_dataset_rows']:,}** rows.", ""]
    md += ["## Verdict\n"]
    bad = [r for r in rows if r["status"] != "OK"]
    sep = info.get("train_test_separation", {})
    leak = any(sep.get(k, 0) for k in ("source_row_id_overlap", "group_id_overlap", "processed_text_overlap"))
    md += [f"- Missing stage files: **{len(bad)}**", f"- Train/test overlap detected: **{leak}**",
           f"- Overall: **{'PASS' if not bad and not leak else 'FAIL'}**"]
    info["status"] = "PASS" if not bad and not leak else "FAIL"
    write_json(OUT / "preprocessing_report.json", info)
    write(OUT / "preprocessing_report.md", "\n".join(md) + "\n")
    return info


# ----------------------------------------------------------------------------- 2. EDA
def eda_report() -> dict:
    tr = pd.read_csv(PROC / "train_Hadeel_english_corrected.csv.gz")
    te = pd.read_csv(PROC / "test_Hadeel_model_ready.csv")
    allx = pd.concat([tr, te], ignore_index=True)
    qd, pdist = counts(allx, "queue"), counts(allx, "priority")
    write_df(OUT / "eda_queue_distribution.csv", qd)
    write_df(OUT / "eda_priority_distribution.csv", pdist)
    ct = pd.crosstab(allx["queue"], allx["priority"])
    ct.reset_index().to_csv(OUT / "eda_queue_priority_crosstab.csv", index=False, lineterminator="\n")
    tr_len = pd.DataFrame({"raw_cleaned_tokens": tr["cleaned_text"].fillna("").str.split().str.len(),
                           "processed_tokens": tr["processed_text"].fillna("").str.split().str.len()})
    stats = tr_len.describe().T.reset_index().rename(columns={"index": "measure"})
    write_df(OUT / "eda_text_length_stats.csv", stats)
    vocab = {"cleaned_vocabulary_types": len({w for t in tr["cleaned_text"].fillna("") for w in t.split()}),
             "processed_vocabulary_types": len({w for t in tr["processed_text"].fillna("") for w in t.split()})}
    info = {
        "rows_total": len(allx), "rows_train": len(tr), "rows_test": len(te),
        "queue_classes": int(qd.shape[0]), "priority_classes": int(pdist.shape[0]),
        "queue_imbalance_ratio": round(float(qd["count"].max() / qd["count"].min()), 2),
        "priority_imbalance_ratio": round(float(pdist["count"].max() / pdist["count"].min()), 2),
        "majority_queue": qd.iloc[0].to_dict(), "minority_queue": qd.iloc[-1].to_dict(),
        "median_tokens_train": {k: float(v) for k, v in tr_len.median().items()},
        "vocabulary_train": vocab,
        "train_missing_subject": int(tr["subject"].isna().sum()),
    }
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    qd_s = qd.sort_values("count")
    ax[0].barh(qd_s["queue"], qd_s["count"], color=PALETTE[0]); ax[0].set_title("Queue distribution")
    ax[1].bar(pdist["priority"], pdist["count"], color=PALETTE[1]); ax[1].set_title("Priority distribution")
    ax[2].hist(tr_len["processed_tokens"].clip(upper=tr_len["processed_tokens"].quantile(0.99)), bins=40, color=PALETTE[2])
    ax[2].set_title("Processed-text length, training set (tokens, clipped at p99)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); save_fig(fig, "eda_overview.png")
    md = [header("EDA Report (automatic)", [PROC / "train_Hadeel_english_corrected.csv.gz", PROC / "test_Hadeel_model_ready.csv"]),
          f"The modeling dataset has **{len(allx):,}** tickets ({len(tr):,} train, {len(te):,} test).\n",
          "## Queue distribution\n", md_table(qd), "", f"Imbalance ratio (largest/smallest): **{info['queue_imbalance_ratio']}:1**\n",
          "## Priority distribution\n", md_table(pdist), "", f"Imbalance ratio: **{info['priority_imbalance_ratio']}:1**\n",
          "## Text length (training set only)\n", md_table(stats, 2), "",
          f"Vocabulary (whitespace types, training only): cleaned **{vocab['cleaned_vocabulary_types']:,}** -> processed **{vocab['processed_vocabulary_types']:,}**.\n",
          "## Queue x Priority cross-tabulation\n", md_table(ct.reset_index()), "",
          "![EDA overview](eda_overview.png)\n",
          "## Observations (derived from the numbers above)\n",
          f"- The majority queue is **{info['majority_queue']['queue']}** ({info['majority_queue']['percent']}%), the smallest is **{info['minority_queue']['queue']}** ({info['minority_queue']['percent']}%): macro-averaged metrics are required.",
          f"- Priority is milder: {info['priority_imbalance_ratio']}:1.",
          "- Detailed figures by the EDA author are in `EDA/Figures_Raneem/`; the original narrative report is `Reports/EDA/Final_EDA_Report_Hadeel.md`."]
    write(OUT / "eda_report.md", "\n".join(md) + "\n")
    write_json(OUT / "eda_report.json", info)
    return info


# ----------------------------------------------------------------------------- 3. Feature engineering
def feature_report() -> dict:
    import joblib
    cfg = json.loads((ROOT / "Features/Safa/selected_feature_config.json").read_text(encoding="utf-8"))
    dims = []
    for t in ("queue", "priority"):
        for split in ("train", "test"):
            p = ROOT / f"Features/Safa/{t}_{split}_features.npz"
            m = sparse.load_npz(p)
            dims.append({"target": t, "split": split, "rows": m.shape[0], "columns": m.shape[1],
                         "nonzeros": int(m.nnz), "sparsity": round(1 - m.nnz / (m.shape[0] * m.shape[1]), 6)})
    dims_df = pd.DataFrame(dims)
    write_df(OUT / "feature_dimensions.csv", dims_df)
    vec = joblib.load(ROOT / "Features/Hadeel/bigram_vectorizer.joblib")
    uni = joblib.load(ROOT / "Features/Hadeel/unigram_vectorizer.joblib")
    ex_tr = pd.read_csv(ROOT / "Features/Remas/extra_features_train.csv")
    num_stats = ex_tr[NUM].describe().T.reset_index().rename(columns={"index": "feature"})
    write_df(OUT / "feature_numeric_stats.csv", num_stats)
    task2 = pd.read_csv(ROOT / "Features/Task2_FeatureSelection/cv_summary.csv")
    task5 = pd.read_csv(ROOT / "Features/Safa/cv_summary.csv")
    p = vec.get_params()
    info = {
        "tfidf_bigram": {k: str(p[k]) for k in ("ngram_range", "lowercase", "token_pattern", "min_df", "max_df", "sublinear_tf", "norm")},
        "tfidf_bigram_vocabulary": len(vec.vocabulary_), "tfidf_unigram_vocabulary": len(uni.vocabulary_),
        "numeric_features": NUM,
        "selected_configuration": {t: {k: cfg[t][k] for k in ("experiment", "ngram_range", "chi2_k", "use_numeric", "mean_macro_f1", "final_train_shape", "final_test_shape")} for t in ("queue", "priority")},
        "dimensions": dims,
    }
    write_json(OUT / "feature_engineering_report.json", info)
    md = [header("Feature Engineering Report (automatic)", [ROOT / "Features/Safa/selected_feature_config.json", ROOT / "Features/Hadeel/bigram_vectorizer.joblib", ROOT / "Features/Remas/extra_features_train.csv"]),
          "## TF-IDF configuration (Task 1, fitted on training data only)\n",
          md_table(pd.DataFrame(list(info["tfidf_bigram"].items()), columns=["parameter", "value"])), "",
          f"- Unigram vocabulary: **{info['tfidf_unigram_vocabulary']:,}** terms; unigram+bigram vocabulary: **{info['tfidf_bigram_vocabulary']:,}** terms.\n",
          "## Additional numerical features (Task 3, training statistics)\n", md_table(num_stats, 2), "",
          "## Selected feature configuration (Task 5) and output dimensions\n"]
    for t in ("queue", "priority"):
        s = info["selected_configuration"][t]
        md.append(f"- **{t.title()}**: experiment {s['experiment']}, n-grams {s['ngram_range']}, chi2_k={s['chi2_k']}, numeric={s['use_numeric']}, "
                  f"baseline CV macro-F1 {s['mean_macro_f1']:.4f}, final train shape {tuple(s['final_train_shape'])}, test shape {tuple(s['final_test_shape'])}")
    md += ["", md_table(dims_df), "", "## Task 2 n-gram / chi-square comparison (CV summary)\n", md_table(task2.head(12)), "",
           "## Task 5 experiments A-I (CV summary)\n", md_table(task5.head(18)), ""]
    q_ok = all(d["columns"] == info["selected_configuration"]["queue"]["final_train_shape"][1] for d in dims if d["target"] == "queue")
    p_ok = all(d["columns"] == info["selected_configuration"]["priority"]["final_train_shape"][1] for d in dims if d["target"] == "priority")
    info["status"] = "PASS" if q_ok and p_ok else "FAIL"
    md.append(f"## Validation\n\n- Matrix widths match the selected configuration: **{'PASS' if q_ok and p_ok else 'FAIL'}**\n")
    write(OUT / "feature_engineering_report.md", "\n".join(md) + "\n")
    write_json(OUT / "feature_engineering_report.json", info)
    return info


# ----------------------------------------------------------------------------- 4. Model training
MODEL_DIRS = {
    "Logistic Regression": ("Model_One (Sara)", ["Models/Model_One/artifacts/best_queue_logistic_regression.joblib", "Models/Model_One/artifacts/best_priority_logistic_regression.joblib"]),
    "Linear SVM": ("Model_Two (Hadeel)", ["Models/Model_Two/best_queue_linear_svc.joblib", "Models/Model_Two/best_priority_linear_svc.joblib"]),
    "Multinomial Naive Bayes": ("Model_Three (Remas)", ["Models/Model_Three/models/best_queue_multinomial_nb.joblib", "Models/Model_Three/models/best_priority_multinomial_nb.joblib"]),
    "Random Forest": ("Random_Forest (Safa)", ["Models/Random_Forest/best_queue_model.joblib", "Models/Random_Forest/best_priority_model.joblib"]),
}


def training_report() -> dict:
    cv = pd.read_csv(ROOT / "Models/Model_Comparison/cv_comparison.csv")
    sel = json.loads((ROOT / "Models/Model_Comparison/cv_selection.json").read_text(encoding="utf-8"))
    split = pd.read_csv(ROOT / "Models/Shared/cv_split_summary.csv")
    art_rows = []
    for model, (folder, paths) in MODEL_DIRS.items():
        for target, p in zip(("queue", "priority"), paths):
            path = ROOT / p
            art_rows.append({"model": model, "module": folder, "target": target, "artifact": p,
                             "exists": path.is_file(), "size_mb": round(path.stat().st_size / 1e6, 2) if path.is_file() else None,
                             "sha256_16": sha256(path)[:16] if path.is_file() else None})
    art = pd.DataFrame(art_rows)
    write_df(OUT / "model_training_summary.csv", cv)
    write_df(OUT / "model_artifacts.csv", art)
    cols = ["target", "model", "selected_config", "n_folds", "mean_accuracy", "mean_macro_precision", "mean_macro_recall", "mean_macro_f1", "std_macro_f1", "cv_rank", "selected_by_cv"]
    info = {"winners": sel["winners"], "cv_folds": int(cv["n_folds"].max()), "n_models": int(cv["model"].nunique()),
            "all_artifacts_exist": bool(art["exists"].all()),
            "best_cv": {t: cv[(cv.target == t) & (cv.selected_by_cv.astype(str) == "True")][["model", "mean_macro_f1"]].iloc[0].to_dict() for t in ("queue", "priority")}}
    md = [header("Model Training Report (automatic)", [ROOT / "Models/Model_Comparison/cv_comparison.csv", ROOT / "Models/Model_Comparison/cv_selection.json", ROOT / "Models/Shared/cv_split_summary.csv"]),
          f"Four model families were trained for each of two targets (queue, priority) with **{info['cv_folds']}-fold group-aware cross-validation** on the training set only. "
          f"Selection metric: `{sel['selection_metric']}` (tie-break: {sel['tie_break']}).\n",
          "## Shared cross-validation splits\n", md_table(split), "",
          "## Cross-validation comparison (validation folds)\n", md_table(cv[cols]), "",
          "## Selected models (frozen before test evaluation)\n", md_table(pd.DataFrame(list(sel["winners"].items()), columns=["target", "selected model"])), "",
          "## Saved model artifacts\n", md_table(art), "",
          f"All eight artifacts present: **{info['all_artifacts_exist']}**\n"]
    info["status"] = "PASS" if info["all_artifacts_exist"] else "FAIL"
    write(OUT / "model_training_report.md", "\n".join(md) + "\n")
    write_json(OUT / "model_training_report.json", info)
    return info


# ----------------------------------------------------------------------------- 5. Evaluation
def evaluation_report() -> dict:
    t = pd.read_csv(ROOT / "Evaluation/test_comparison.csv")
    manifest = json.loads((ROOT / "Evaluation/evaluation_manifest.json").read_text(encoding="utf-8"))
    write_df(OUT / "model_evaluation_summary.csv", t)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=False)
    for ax, target in zip(axes, ("queue", "priority")):
        d = t[t.target == target].sort_values("macro_f1")
        colors = [PALETTE[0] if s else "#b8c4cf" for s in d["selected_by_cv"].astype(str) == "True"]
        ax.barh(d["model"], d["macro_f1"], color=colors)
        for y, v in enumerate(d["macro_f1"]):
            ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=10)
        ax.set_title(f"{target.title()} - held-out test macro-F1 (dark = CV-selected)")
        ax.set_xlim(0, max(0.6, d["macro_f1"].max() + 0.08)); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); save_fig(fig, "test_macro_f1_comparison.png")
    info = {"n_test": int(t["n_test"].max()), "compatibility": sorted(t["compatibility_status"].unique().tolist()), "per_target": {}}
    cols = ["target", "model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "mean_macro_f1", "selected_by_cv"]
    md = [header("Model Evaluation Report (automatic)", [ROOT / "Evaluation/test_comparison.csv", ROOT / "Evaluation/evaluation_manifest.json"]),
          f"Held-out test set: **{info['n_test']:,}** tickets. Model compatibility status: `{info['compatibility']}`.\n",
          "## Test metrics (all models, both targets)\n", md_table(t[cols]), "",
          "![Test macro-F1](test_macro_f1_comparison.png)\n"]
    for target in ("queue", "priority"):
        d = t[t.target == target]
        sel = d[d.selected_by_cv.astype(str) == "True"].iloc[0]
        best = d.sort_values("macro_f1", ascending=False).iloc[0]
        info["per_target"][target] = {"selected": sel["model"], "selected_test_macro_f1": float(sel["macro_f1"]), "selected_test_accuracy": float(sel["accuracy"]),
                                      "best_observed_test_model": best["model"], "best_observed_test_macro_f1": float(best["macro_f1"])}
        rep = pd.read_csv(ROOT / f"Evaluation/{target}_classification_report.csv")
        rep_sel = rep[rep["model"] == sel["model"]]
        weakest = rep_sel[~rep_sel["class"].isin(["accuracy", "macro avg", "weighted avg"])].sort_values("f1_score").head(3)
        md += [f"## {target.title()} - selected model: {sel['model']}\n",
               f"- Test macro-F1 **{sel['macro_f1']:.4f}**, accuracy **{sel['accuracy']:.4f}**; best observed test macro-F1: {best['model']} ({best['macro_f1']:.4f}).",
               "- Weakest classes (F1): " + ", ".join(f"{r['class']} ({r['f1_score']:.3f})" for _, r in weakest.iterrows()), "",
               md_table(rep_sel[["class", "precision", "recall", "f1_score", "support"]]), ""]
    md += ["## Confusion matrices\n", "See `Evaluation/queue_confusion_matrix.png` and `Evaluation/priority_confusion_matrix.png` (generated by `Evaluation/evaluate_models.py`).\n"]
    info["status"] = "PASS" if info["compatibility"] == ["MATCHED_VERSION"] else "WARNING"
    md.append(f"## Verdict\n\n- Artifact/library compatibility: **{info['status']}**\n")
    write(OUT / "model_evaluation_report.md", "\n".join(md) + "\n")
    write_json(OUT / "model_evaluation_report.json", info)
    return info


# ----------------------------------------------------------------------------- 6. Final pipeline
def final_report() -> dict:
    metas = sorted((ROOT / "Reports/Execution_Logs").glob("unified_pipeline_*.json"))
    if not metas:
        raise FileNotFoundError("No unified pipeline run metadata found; run run_unified_pipeline.py first.")
    meta = json.loads(metas[-1].read_text(encoding="utf-8"))
    env = {}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib", "spacy", "en-core-web-sm", "lingua-language-detector", "tabulate", "streamlit", "pytest"):
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            env[pkg] = "not installed"
    stages = pd.DataFrame(meta["stages"])[["stage", "script", "elapsed_seconds", "exit_code", "status"]]
    write_df(OUT / "final_pipeline_stages.csv", stages)
    sections = {}
    for name in ("preprocessing", "eda", "feature_engineering", "model_training", "model_evaluation"):
        p = OUT / f"{name}_report.json"
        sections[name] = json.loads(p.read_text(encoding="utf-8")).get("status", "GENERATED") if p.is_file() else "MISSING"
    ev = ROOT / "Reports/Execution_Logs/environment_validation.json"
    env_status = json.loads(ev.read_text(encoding="utf-8"))["overall"] if ev.is_file() else "NOT RUN"
    overall = meta["final_status"]
    info = {"run_id": meta["run_id"], "finished": meta["finished"], "python": meta["python"], "platform": meta["platform"],
            "final_status": overall, "total_seconds": round(float(stages["elapsed_seconds"].sum()), 1), "dependency_versions": env,
            "section_reports": sections, "environment_validation": env_status, "source_metadata": rel(metas[-1])}
    md_ = [header("Final Pipeline Report (automatic)", [metas[-1], ev]),
           f"- Run id: `{meta['run_id']}`  \n- Finished: {meta['finished']}  \n- Python: {meta['python']} on {meta['platform']}  \n- Total stage time: **{info['total_seconds']} s**  \n- Final status: **{overall}**  \n- Environment validation: **{env_status}**\n",
           "## Stage durations and status\n", md_table(stages, 1), "",
           "## Section reports\n", md_table(pd.DataFrame(list(sections.items()), columns=["report", "status"])), "",
           "## Dependency versions\n", md_table(pd.DataFrame(list(env.items()), columns=["package", "version"])), "",
           "## Errors and warnings\n"]
    bad = stages[stages["status"] != "PASS"]
    md_.append("None." if bad.empty else md_table(bad))
    write(OUT / "final_pipeline_report.md", "\n".join(md_) + "\n")
    write_json(OUT / "final_pipeline_report.json", info)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="only (re)generate the final pipeline report")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Python {sys.version.split()[0]} on {platform.platform()}")
    steps = [("final pipeline", final_report)] if args.final else [
        ("preprocessing", preprocessing_report), ("EDA", eda_report), ("feature engineering", feature_report),
        ("model training", training_report), ("model evaluation", evaluation_report)]
    failed = 0
    for name, fn in steps:
        try:
            info = fn()
            print(f"[ OK ] {name} report -> Reports/Auto  (status: {info.get('status', info.get('final_status', 'GENERATED'))})")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name} report: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
