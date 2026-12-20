from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "Rerun_Results" / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz"
OUT_DIR = ROOT / "Rerun_Results" / "Features" / "Task2_FeatureSelection"
REPORT_PATH = ROOT / "Rerun_Results" / "Reports" / "Feature_Engineering" / "02_Feature_Selection_Report.md"

EXPECTED_TRAIN_ROWS = 15497
TEXT_COL, ID_COL, GROUP_COL = "processed_text", "source_row_id", "group_id"
TARGETS = ("queue", "priority")

TFIDF_BASE_PARAMS = dict(
    lowercase=False, token_pattern=r"\S+", stop_words=None, min_df=2, max_df=0.95,
    max_features=None, sublinear_tf=True, norm="l2", use_idf=True, smooth_idf=True, dtype=np.float32,
)
CV_PARAMS = dict(n_splits=3, shuffle=True, random_state=42)
CLASSIFIER_PARAMS = dict(loss="hinge", alpha=1e-4, max_iter=1000, tol=1e-3, random_state=42)

CONFIGS = [
    {"config_id": "unigram_no_fs", "label": "Unigrams without Feature Selection", "ngram_range": (1, 1), "feature_selection": None, "k": None},
    {"config_id": "bigram_no_fs", "label": "Unigrams + Bigrams without Feature Selection", "ngram_range": (1, 2), "feature_selection": None, "k": None},
    {"config_id": "bigram_chi2_3000", "label": "Unigrams + Bigrams with SelectKBest(chi2, k=3000)", "ngram_range": (1, 2), "feature_selection": "chi2", "k": 3000},
    {"config_id": "bigram_chi2_10000", "label": "Unigrams + Bigrams with SelectKBest(chi2, k=10000)", "ngram_range": (1, 2), "feature_selection": "chi2", "k": 10000},
]


class ValidationError(RuntimeError):
    pass


class CheckLog:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str]] = []

    def check(self, scope: str, name: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        self.rows.append((scope, name, status, str(detail)))
        print(f"  [{status}] {scope}: {name}" + (f" ({detail})" if detail else ""))
        if not condition:
            raise ValidationError(f"{scope}: {name}. {detail}")


def load_and_validate_train(log: CheckLog) -> pd.DataFrame:
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training dataset missing: {TRAIN_PATH}")

    df = pd.read_csv(TRAIN_PATH, compression="gzip")
    checks = [
        ("required columns present", {TEXT_COL, ID_COL, GROUP_COL, *TARGETS}.issubset(df.columns), ""),
        (f"row count equals expected ({EXPECTED_TRAIN_ROWS})", len(df) == EXPECTED_TRAIN_ROWS, f"rows={len(df)}"),
        ("processed_text has no nulls", df[TEXT_COL].notna().all(), ""),
        ("processed_text has no empty strings", df[TEXT_COL].fillna("").astype(str).str.strip().ne("").all(), ""),
        ("processed_text values are strings", df[TEXT_COL].map(lambda x: isinstance(x, str)).all(), ""),
        ("source_row_id present and unique", df[ID_COL].notna().all() and df[ID_COL].is_unique, f"unique={df[ID_COL].nunique()}"),
        ("group_id present", df[GROUP_COL].notna().all(), f"unique_groups={df[GROUP_COL].nunique()}"),
        *[(f"{t} has no missing values", df[t].notna().all(), f"classes={df[t].nunique()}") for t in TARGETS],
    ]
    for name, condition, detail in checks:
        log.check("Dataset", name, condition, detail)
    return df


def build_pipeline(cfg: dict) -> Pipeline:
    steps = [("tfidf", TfidfVectorizer(ngram_range=cfg["ngram_range"], **TFIDF_BASE_PARAMS))]
    if cfg["feature_selection"] == "chi2":
        steps.append(("select", SelectKBest(score_func=chi2, k=cfg["k"])))
    steps.append(("clf", SGDClassifier(**CLASSIFIER_PARAMS)))
    return Pipeline(steps)


def generate_and_verify_folds(df: pd.DataFrame, target: str, log: CheckLog) -> list[tuple[np.ndarray, np.ndarray]]:
    sgkf = StratifiedGroupKFold(**CV_PARAMS)
    y, groups, source_ids = df[target].to_numpy(), df[GROUP_COL].to_numpy(), df[ID_COL].to_numpy()
    folds = list(sgkf.split(np.zeros(len(df), dtype=np.int8), y, groups))
    scope = f"Leakage ({target})"

    for fold_idx, (tr, va) in enumerate(folds, start=1):
        tr_g, va_g = set(groups[tr]), set(groups[va])
        log.check(scope, f"fold {fold_idx} train/val group_id disjoint", tr_g.isdisjoint(va_g), f"train_groups={len(tr_g)}, val_groups={len(va_g)}")
        log.check(scope, f"fold {fold_idx} train/val source_row_id disjoint", set(source_ids[tr]).isdisjoint(set(source_ids[va])), f"train_rows={len(tr)}, val_rows={len(va)}")
        log.check(scope, f"fold {fold_idx} covers all training rows", len(tr) + len(va) == len(df))

    all_val = np.concatenate([va for _, va in folds])
    log.check(scope, "every row appears in exactly one validation fold", len(all_val) == len(df) and len(np.unique(all_val)) == len(df))
    return folds


def run_experiments(df: pd.DataFrame, log: CheckLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    texts = df[TEXT_COL].to_numpy()
    fold_records, summary_rows = [], []

    for target in TARGETS:
        print(f"\n=== Target: {target} ===")
        y = df[target].to_numpy()
        folds = generate_and_verify_folds(df, target, log)

        for cfg in CONFIGS:
            print(f"  Running: {cfg['label']} ...")
            meta = {
                "target": target,
                "config_id": cfg["config_id"],
                "configuration": cfg["label"],
                "ngram_range": str(cfg["ngram_range"]),
                "feature_selection": cfg["feature_selection"] or "None",
                "k": cfg["k"] if cfg["k"] is not None else "All",
            }
            cfg_folds = []

            for fold_idx, (tr, va) in enumerate(folds, start=1):
                pipe = build_pipeline(cfg)
                t0 = time.perf_counter()
                pipe.fit(texts[tr], y[tr])
                y_pred = pipe.predict(texts[va])
                elapsed = time.perf_counter() - t0

                macro_f1 = float(f1_score(y[va], y_pred, average="macro"))
                tfidf_n = len(pipe.named_steps["tfidf"].vocabulary_)
                selected_n = int(pipe.named_steps["select"].get_support().sum()) if "select" in pipe.named_steps else tfidf_n
                clf_n = int(pipe.named_steps["clf"].n_features_in_)
                log.check(f"Pipeline ({target})", f"{cfg['config_id']} fold {fold_idx} feature count matches classifier input", selected_n == clf_n, f"selected={selected_n}, tfidf={tfidf_n}")

                rec = {**meta, "fold": fold_idx, "train_rows": len(tr), "val_rows": len(va), "tfidf_features": tfidf_n, "n_features": selected_n, "macro_f1": macro_f1, "elapsed_sec": round(elapsed, 4)}
                cfg_folds.append(rec)
                fold_records.append(rec)
                print(f"    Fold {fold_idx}: Macro F1 = {macro_f1:.4f} | Features = {selected_n} (TF-IDF={tfidf_n}) | {elapsed:.2f}s")

            f1s = [r["macro_f1"] for r in cfg_folds]
            feats = [r["n_features"] for r in cfg_folds]
            summary_rows.append({
                **meta,
                "fold_1_macro_f1": f1s[0], "fold_2_macro_f1": f1s[1], "fold_3_macro_f1": f1s[2],
                "mean_macro_f1": float(np.mean(f1s)), "std_macro_f1": float(np.std(f1s, ddof=0)),
                "mean_tfidf_features": float(np.mean([r["tfidf_features"] for r in cfg_folds])),
                "mean_n_features": float(np.mean(feats)), "min_n_features": int(np.min(feats)), "max_n_features": int(np.max(feats)),
                "total_elapsed_sec": round(sum(r["elapsed_sec"] for r in cfg_folds), 4),
            })

    return pd.DataFrame(fold_records), pd.DataFrame(summary_rows)


def save_outputs(df: pd.DataFrame, fold_df: pd.DataFrame, summary_df: pd.DataFrame, log: CheckLog) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_path, summary_path, config_path = OUT_DIR / "cv_fold_results.csv", OUT_DIR / "cv_summary.csv", OUT_DIR / "experiment_config.json"
    fold_df.to_csv(fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    best_by_target = {}
    for target in TARGETS:
        best = summary_df[summary_df["target"] == target].sort_values(["mean_macro_f1", "mean_n_features"], ascending=[False, True]).iloc[0]
        best_by_target[target] = {
            "config_id": str(best["config_id"]), "configuration": str(best["configuration"]),
            "mean_macro_f1": round(float(best["mean_macro_f1"]), 6), "std_macro_f1": round(float(best["std_macro_f1"]), 6),
            "mean_n_features": round(float(best["mean_n_features"]), 2),
        }

    config_payload = {
        "task": "Task 2 - N-grams & Feature Selection",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "dataset": {
            "train_path": TRAIN_PATH.relative_to(ROOT).as_posix(), "rows": int(len(df)),
            "unique_source_row_ids": int(df[ID_COL].nunique()), "unique_groups": int(df[GROUP_COL].nunique()),
            "text_column": TEXT_COL, "targets": list(TARGETS), "test_set_used": False,
        },
        "tfidf_base_params": {k: (str(v) if isinstance(v, type) else v) for k, v in TFIDF_BASE_PARAMS.items()},
        "cv_params": {"splitter": "StratifiedGroupKFold", **CV_PARAMS, "group_column": GROUP_COL},
        "classifier": {"model": "SGDClassifier", "params": CLASSIFIER_PARAMS, "purpose": "Experimental baseline for feature comparison only (not final modeling)"},
        "configurations": CONFIGS,
        "best_by_target": best_by_target,
        "validation_checks_passed": sum(r[2] == "PASS" for r in log.rows),
        "validation_checks_total": len(log.rows),
    }
    # Write an initial config so its existence can be validated with the other artifacts.
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    for path in (fold_path, summary_path, config_path):
        log.check(
            "Saved files",
            f"{path.name} exists and is nonempty",
            path.is_file() and path.stat().st_size > 0,
        )

    # Include the three Saved files checks in the persisted validation totals.
    # The config is rewritten after those checks so JSON and the final report agree.
    config_payload["validation_checks_passed"] = sum(
        row[2] == "PASS" for row in log.rows
    )
    config_payload["validation_checks_total"] = len(log.rows)
    config_path.write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )

    return config_payload


def write_report(df: pd.DataFrame, summary_df: pd.DataFrame, config_payload: dict, log: CheckLog) -> None:
    rel = lambda p: p.relative_to(ROOT).as_posix()
    env = config_payload["environment"]
    best_q, best_p = config_payload["best_by_target"]["queue"], config_payload["best_by_target"]["priority"]
    q_counts = df["queue"].value_counts()
    p_dist = ", ".join(f"`{k}` ({v})" for k, v in df["priority"].value_counts().items())

    def target_table(target: str) -> list[str]:
        rows = ["| Configuration | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Mean Macro F1 | Std Dev | Mean Features (Min–Max) |", "|---|---:|---:|---:|---:|---:|---:|"]
        for _, r in summary_df[summary_df["target"] == target].iterrows():
            feat = f"{int(round(r['mean_n_features']))}" if r["min_n_features"] == r["max_n_features"] else f"{r['mean_n_features']:.1f} ({int(r['min_n_features'])}–{int(r['max_n_features'])})"
            rows.append(f"| {r['configuration']} | {r['fold_1_macro_f1']:.4f} | {r['fold_2_macro_f1']:.4f} | {r['fold_3_macro_f1']:.4f} | **{r['mean_macro_f1']:.4f}** | {r['std_macro_f1']:.4f} | {feat} |")
        return rows

    def compare_notes(target: str, best: dict) -> list[str]:
        sub = summary_df[summary_df["target"] == target].set_index("config_id")
        uni, bi, k3, k10 = (sub.loc[c] for c in ("unigram_no_fs", "bigram_no_fs", "bigram_chi2_3000", "bigram_chi2_10000"))
        return [
            f"- **Best configuration:** `{best['configuration']}` with Mean Macro F1 = **{best['mean_macro_f1']:.4f}** (± {best['std_macro_f1']:.4f}) using ~{best['mean_n_features']:.0f} features.",
            f"- **Unigrams vs. Unigrams + Bigrams:** {bi['mean_macro_f1'] - uni['mean_macro_f1']:+.4f} ({uni['mean_macro_f1']:.4f} → {bi['mean_macro_f1']:.4f}); features ~{uni['mean_n_features']:.0f} → ~{bi['mean_n_features']:.0f}.",
            f"- **SelectKBest(chi2, k=3000) vs. full Unigrams + Bigrams:** {k3['mean_macro_f1'] - bi['mean_macro_f1']:+.4f} ({bi['mean_macro_f1']:.4f} → {k3['mean_macro_f1']:.4f}); {100 * (1 - k3['mean_n_features'] / bi['mean_n_features']):.1f}% feature reduction.",
            f"- **SelectKBest(chi2, k=10000) vs. full Unigrams + Bigrams:** {k10['mean_macro_f1'] - bi['mean_macro_f1']:+.4f} ({bi['mean_macro_f1']:.4f} → {k10['mean_macro_f1']:.4f}); {100 * (1 - k10['mean_n_features'] / bi['mean_n_features']):.1f}% feature reduction.",
        ]

    lines = [
        "# SmartTicket-NLP — Task 2: N-grams & Feature Selection Report", "",
        "## 1. Objective", "",
        "Compare Unigrams vs. Unigrams + Bigrams and supervised Chi-square feature selection (`SelectKBest(chi2)`) separately for Queue (`queue`, 10 classes) and Priority (`priority`, 3 classes) using group-aware cross-validation on the training set only.", "",
        "## 2. Dataset Description", "",
        f"- **Training Input:** `{rel(TRAIN_PATH)}` (held-out test set not accessed)",
        f"- **Generated:** {config_payload['generated_at']} | **Environment:** Python {env['python']}, scikit-learn {env['scikit_learn']}, scipy {env['scipy']}, numpy {env['numpy']}, pandas {env['pandas']}", "",
        "| Metric | Value |", "|---|---:|",
        f"| Training rows | {len(df)} |", f"| Unique `source_row_id` | {df[ID_COL].nunique()} |",
        f"| Unique `group_id` | {df[GROUP_COL].nunique()} |", "| Missing/empty `processed_text` | 0 |",
        f"| Queue / Priority classes | {df['queue'].nunique()} / {df['priority'].nunique()} |", "",
        f"- **Input Feature:** `processed_text` only (`group_id`, `source_row_id`, `queue`, `priority` excluded).",
        f"- **Queue range:** `{q_counts.index[0]}` ({q_counts.iloc[0]}) to `{q_counts.index[-1]}` ({q_counts.iloc[-1]}). **Priority:** {p_dist}.", "",
        "## 3. Experimental Methodology", "",
        "1. Unigrams without Feature Selection (`ngram_range=(1, 1)`)",
        "2. Unigrams + Bigrams without Feature Selection (`ngram_range=(1, 2)`)",
        "3. Unigrams + Bigrams with `SelectKBest(chi2, k=3000)`",
        "4. Unigrams + Bigrams with `SelectKBest(chi2, k=10000)`", "",
        "Experimental baseline classifier (feature comparison only, not final modeling): `SGDClassifier(loss='hinge', alpha=1e-4, max_iter=1000, tol=1e-3, random_state=42)`.", "",
        "## 4. TF-IDF Settings", "",
        "Reused verbatim from Hadeel's Task 1 implementation (`Feature Engineering/TFIDF_Vectorization_Hadeel.py`):", "",
        "| Parameter | Value |", "|---|---|",
        *[f"| `{k}` | `{v}` |" for k, v in TFIDF_BASE_PARAMS.items()], "",
        "## 5. Feature Selection Implementation", "",
        "- Univariate Chi-square (`SelectKBest(score_func=chi2, k=...)`) applied to non-negative TF-IDF weights inside `sklearn.pipeline.Pipeline` so feature selection is fitted strictly on each training fold.", "",
        "## 6. Cross-Validation Methodology", "",
        "- `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` grouped by `group_id`, run separately for `queue` and `priority` with identical folds across all 4 configurations. Pre-fitted matrices in `Features/Hadeel/` are never used in CV. Evaluated via Macro F1 (per fold, mean, `ddof=0` std, feature count).", "",
        "## 7. Results Tables", "",
        "### Queue Classification (`queue` — 10 classes)", "", *target_table("queue"), "",
        "### Priority Classification (`priority` — 3 classes)", "", *target_table("priority"), "",
        "## 8. Queue Macro F1 Comparison", "", *compare_notes("queue", best_q), "",
        "## 9. Priority Macro F1 Comparison", "", *compare_notes("priority", best_p), "",
        "## 10. Data Leakage Validation", "",
        f"- **Checks passed:** {sum(r[2] == 'PASS' for r in log.rows)} / {len(log.rows)}",
        "- Verified disjoint `group_id` and `source_row_id` per fold, exact single-fold validation coverage, fold-only `Pipeline` fitting, and zero access to `test_Hadeel_model_ready.csv`.", "",
        "## 11. Recommended Feature Configuration for Each Target", "",
        f"- **Queue (`queue`):** `{best_q['configuration']}` (Mean Macro F1 = **{best_q['mean_macro_f1']:.4f}**, Std = {best_q['std_macro_f1']:.4f}, ~{best_q['mean_n_features']:.0f} features).",
        f"- **Priority (`priority`):** `{best_p['configuration']}` (Mean Macro F1 = **{best_p['mean_macro_f1']:.4f}**, Std = {best_p['std_macro_f1']:.4f}, ~{best_p['mean_n_features']:.0f} features).", "",
        "## 12. Limitations and Conclusions", "",
        "- Results reflect an untuned `SGDClassifier(loss='hinge')` feature-comparison baseline, 3-fold group-aware CV variance on rare classes, and Task 1's whitespace `token_pattern=r'\\S+'`.",
        f"- Saved artifacts: `{rel(OUT_DIR / 'cv_fold_results.csv')}`, `{rel(OUT_DIR / 'cv_summary.csv')}`, `{rel(OUT_DIR / 'experiment_config.json')}`.", "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    log = CheckLog()
    print("SmartTicket-NLP | Task 2: N-grams & Feature Selection")
    print(f"Loading training dataset: {TRAIN_PATH}")
    df = load_and_validate_train(log)
    fold_df, summary_df = run_experiments(df, log)
    config_payload = save_outputs(df, fold_df, summary_df, log)
    write_report(df, summary_df, config_payload, log)
    print(f"\nAll {len(log.rows)} checks passed.\nSaved results to: {OUT_DIR}\nSaved report to:  {REPORT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except (ValidationError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
