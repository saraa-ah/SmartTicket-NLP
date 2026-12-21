
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

TARGETS = ("queue", "priority")

METRICS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
)

MODELS = {
    "Logistic Regression": (
        "Model_One/results",
        "cv_fold_results.csv",
        "cv_metrics_by_C.csv",
        ["C"]
    ),
    "Linear SVM": (
        "Model_Two",
        "cv_fold_results.csv",
        "cv_metrics_by_C.csv",
        ["C"]
    ),
    "Multinomial Naive Bayes": (
        "Model_Three/results",
        "cv_fold_results_all.csv",
        "cv_summary_mean_std.csv",
        ["alpha", "prior_mode"]
    ),
    "Random Forest": (
        "Random_Forest",
        "cv_fold_results.csv",
        "cv_summary.csv",
        ["config_id"]
    )
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    data = path.read_bytes()
    if path.suffix.lower() in {".csv", ".json", ".md", ".py", ".txt"}:
        data = data.replace(b"\r\n", b"\n")  # CRLF-tolerant for text artifacts
    return hashlib.sha256(data).hexdigest()


def table(frame, columns):
    view = frame[columns].copy()

    for col in view.select_dtypes(include="number"):
        view[col] = view[col].map(lambda x: f"{x:.4f}")

    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"

    rows = [
        "| " + " | ".join(str(x) for x in row) + " |"
        for row in view.itertuples(index=False, name=None)
    ]

    return "\n".join([header, separator] + rows)


def audit_training():
    train = pd.read_csv(
        ROOT / "Data/Processed/train_Hadeel_english_corrected.csv.gz",
        usecols=[
            "source_row_id",
            "group_id",
            "processed_text",
            *TARGETS
        ]
    )

    ids = ["source_row_id", "group_id"]

    require(
        len(train) == 15497
        and train.source_row_id.is_unique
        and not train.isna().any().any(),
        "Invalid training dataset"
    )

    paths = [
        "Models/Shared/train_row_ids.csv",
        "Features/Safa/train_row_ids.csv",
        "Features/Remas/train_row_ids.csv",
        "Features/Remas/extra_features_train.csv"
    ]

    for path in paths:
        reference = pd.read_csv(ROOT / path, usecols=ids)

        require(
            train[ids].equals(reference[ids]),
            "Incorrect ID alignment: " + path
        )

    summary = pd.read_csv(
        ROOT / "Models/Shared/cv_split_summary.csv"
    ).set_index(["target", "fold"])

    rows = []

    for target in TARGETS:
        coverage = []

        path = ROOT / f"Models/Shared/{target}_cv_splits.npz"

        with np.load(path, allow_pickle=False) as split:

            expected = {
                f"fold_{i}_{part}"
                for i in range(1, 4)
                for part in ["train", "validation"]
            }

            require(
                set(split.files) == expected,
                "Wrong shared split keys"
            )

            for fold in range(1, 4):

                tr = split[f"fold_{fold}_train"]
                va = split[f"fold_{fold}_validation"]

                require(
                    np.array_equal(
                        np.sort(np.r_[tr, va]),
                        np.arange(len(train))
                    ),
                    f"{target} fold {fold}: invalid partition"
                )

                require(
                    (len(tr), len(va)) ==
                    tuple(
                        summary.loc[target, fold][
                            ["training_rows", "validation_rows"]
                        ]
                    ),
                    "Wrong shared lengths"
                )

                require(
                    set(train.iloc[tr][target]) ==
                    set(train.iloc[va][target]),
                    "Missing fold class"
                )

                for col in [
                    "source_row_id",
                    "group_id",
                    "processed_text"
                ]:
                    require(
                        set(train.iloc[tr][col]).isdisjoint(
                            train.iloc[va][col]
                        ),
                        f"{target} fold {fold}: {col} overlap"
                    )

                coverage.extend(va)

                rows.append(
                    (target, fold, len(tr), len(va), 0)
                )

        require(
            np.array_equal(
                np.sort(coverage),
                np.arange(len(train))
            ),
            "Invalid validation coverage"
        )

    return pd.DataFrame(
        rows,
        columns=[
            "target",
            "fold",
            "training_rows",
            "validation_rows",
            "group_overlap"
        ]
    )


def main():

    audit = audit_training()

    rows = []
    chosen = []
    sources = {}

    for name, (folder, fold_file, summary_file, keys) in MODELS.items():

        base = ROOT / "Models" / folder

        df = pd.read_csv(base / fold_file)
        original = pd.read_csv(base / summary_file)

        best = json.loads(
            (base / "best_hyperparameters.json").read_text()
        )

        for filename in [
            fold_file,
            summary_file,
            "best_hyperparameters.json"
        ]:
            path = base / filename

            sources[str(path.relative_to(ROOT))] = sha(path)

        require(
            set(df.target) == set(TARGETS),
            "Missing target"
        )

        require(
            df[list(METRICS)].apply(
                lambda col: col.between(0, 1).all()
            ).all(),
            "Invalid metric"
        )

        for target in TARGETS:

            if name == "Random Forest":
                config = best[target]
            else:
                config = best["best_by_target"][target]

            sub = df[df.target == target]

            for key in keys:
                sub = sub[sub[key] == config[key]]

            require(
                sorted(sub.fold) == [1, 2, 3],
                f"{name} {target}: missing or duplicate folds"
            )

            means = sub[list(METRICS)].mean()
            std = sub[list(METRICS)].std(ddof=0)

            require(
                np.isclose(
                    means.macro_f1,
                    config["mean_macro_f1"],
                    atol=1e-10,
                    rtol=0
                )
                and np.isclose(
                    std.macro_f1,
                    config["std_macro_f1"],
                    atol=1e-10,
                    rtol=0
                ),
                "Best metadata differs from raw folds"
            )

            best_grid = (
                df[df.target == target]
                .groupby(keys)
                .macro_f1.mean()
                .max()
            )

            require(
                np.isclose(
                    means.macro_f1,
                    best_grid,
                    atol=1e-10,
                    rtol=0
                ),
                "Saved configuration is not top CV configuration"
            )

            ref = original[original.target == target]

            for key in keys:
                ref = ref[ref[key] == config[key]]

            require(len(ref) == 1, "Missing summary row")

            for metric in METRICS:

                mean_col = (
                    f"{metric}_mean"
                    if f"{metric}_mean" in ref
                    else f"mean_{metric}"
                )

                require(
                    np.isclose(
                        means[metric],
                        ref.iloc[0][mean_col],
                        atol=1e-10,
                        rtol=0
                    ),
                    "Summary mean mismatch"
                )

                sd_col = (
                    f"{metric}_std"
                    if f"{metric}_std" in ref
                    else f"std_{metric}"
                )

                if sd_col in ref:
                    require(
                        np.isclose(
                            std[metric],
                            ref.iloc[0][sd_col],
                            atol=1e-10,
                            rtol=0
                        ),
                        "Summary standard deviation mismatch"
                    )

            description = ", ".join(
                f"{key}={config[key]}" for key in keys
            )

            if name == "Random Forest":
                description += ", " + ", ".join(
                    f"{key}={value}"
                    for key, value in config["parameters"].items()
                )

            row = {
                "target": target,
                "model": name,
                "selected_config": description,
                "n_folds": 3
            }

            for metric in METRICS:
                row[f"mean_{metric}"] = means[metric]
                row[f"std_{metric}"] = std[metric]

            rows.append(row)

            chosen.append(
                sub.assign(
                    model=name,
                    selected_config=description
                )
            )

    result = pd.DataFrame(rows).sort_values(
        ["target", "mean_macro_f1", "std_macro_f1"],
        ascending=[True, False, True]
    )

    result["cv_rank"] = result.groupby("target").cumcount() + 1
    result["selected_by_cv"] = result.cv_rank.eq(1)

    result.to_csv(
        OUT / "cv_comparison.csv",
        index=False
    )

    pd.concat(chosen, ignore_index=True)[
        ["target", "model", "selected_config", "fold", *METRICS]
    ].to_csv(
        OUT / "selected_cv_fold_results.csv",
        index=False
    )

    audit.to_csv(
        OUT / "shared_split_audit.csv",
        index=False
    )

    winners = {
        target:
        result[
            (result.target == target) &
            result.selected_by_cv
        ].iloc[0].model
        for target in TARGETS
    }

    selection = {
        "selection_metric": "mean_macro_f1",
        "tie_break": "lower population macro F1 standard deviation",
        "winners": winners,
        "cv_comparison_sha256": sha(OUT / "cv_comparison.csv"),
        "input_sha256": sources
    }

    (OUT / "cv_selection.json").write_text(
        json.dumps(selection, indent=2) + "\n",
        encoding="utf-8"
    )

    colors = [
        "#2563eb",
        "#14b8a6",
        "#c084fc",
        "#f59e0b"
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 8),
        layout="constrained"
    )

    short = [
        "Logistic Reg.",
        "Linear SVM",
        "Multinomial NB",
        "Random Forest"
    ]

    for i, target in enumerate(TARGETS):

        a = result[
            result.target == target
        ].set_index("model").loc[list(MODELS)]

        x = np.arange(4)

        ax = axes[i, 0]

        bars = ax.bar(
            x,
            a.mean_macro_f1,
            yerr=a.std_macro_f1,
            capsize=5,
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=9,
            fontsize=9
        )

        ax.set_xticks(x, short)
        ax.set_ylim(0, 0.55)
        ax.set_ylabel("Macro F1")

        ax.set_title(
            f"{target.title()} - Macro F1 and Fold SD",
            loc="left",
            weight="bold"
        )

        ax = axes[i, 1]

        for j, metric in enumerate(METRICS):

            ax.bar(
                x + (j - 1.5) * 0.19,
                a["mean_" + metric],
                width=0.18,
                label=metric.replace("_", " ").title(),
                color=colors[j]
            )

        ax.set_xticks(x, short)
        ax.set_ylim(0, 0.55)

        ax.set_title(
            f"{target.title()} - Four Metrics",
            loc="left",
            weight="bold"
        )

        ax.legend(
            fontsize=8,
            ncol=2,
            loc="upper right"
        )

        for ax in axes[i]:
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "SmartTicket-NLP | Shared 3-Fold Cross-Validation",
        weight="bold",
        fontsize=17
    )

    fig.savefig(
        OUT / "model_comparison_chart.png",
        dpi=200
    )

    plt.close(fig)

    report = [
        "# SmartTicket-NLP: Cross-Validation Model Comparison",
        "",
        "## Methodology",
        "",
        "The four models were compared using their existing "
        "cross-validation results. No retraining was performed "
        "and no test data was accessed.",
        "",
        "Macro F1 was the primary selection metric. All means "
        "and population standard deviations (ddof=0) were "
        "recalculated from the three saved folds.",
        "",
        "Queue uses unigram and bigram TF-IDF. Priority uses "
        "the same text representation with five numerical features.",
        "",
        "The original training scripts use fold-local TF-IDF "
        "and scaling. Logistic Regression, Linear SVM and Random "
        "Forest use balanced class weights. Naive Bayes uses "
        "non-negative MinMax features and uniform class priors.",
        "",
        "## Validation Audit",
        "",
        f"All {len(audit)} shared target/fold partitions passed "
        "row alignment, group overlap, processed-text overlap, "
        "class coverage and validation coverage checks.",
        "",
        "The audit checks saved results and training scripts; "
        "it does not independently rerun historical model fitting.",
        "",
        "## Results"
    ]

    for target in TARGETS:

        a = result[result.target == target]
        winner = a.iloc[0]
        runner = a.iloc[1]
        stable = a.loc[a.std_macro_f1.idxmin()]

        report.extend([
            "",
            f"### {target.title()}",
            "",
            table(
                a,
                [
                    "model",
                    "selected_config",
                    "mean_accuracy",
                    "mean_macro_precision",
                    "mean_macro_recall",
                    "mean_macro_f1",
                    "std_macro_f1"
                ]
            ),
            "",
            f"**Best CV model:** {winner.model}. "
            f"Mean Macro F1: {winner.mean_macro_f1:.4f}. "
            f"Standard deviation: {winner.std_macro_f1:.4f}.",
            "",
            f"Runner-up: {runner.model}, "
            f"{runner.mean_macro_f1:.4f}.",
            "",
            f"**Most stable model:** {stable.model}, "
            f"Macro F1 SD: {stable.std_macro_f1:.4f}.",
            "",
            "Stability is a secondary criterion and does not "
            "override the highest mean Macro F1."
        ])

    report.extend([
        "",
        "## Per-Class CV Analysis",
        "",
        "Only Model Three provides saved per-class CV metrics. "
        "Comparable per-class metrics are unavailable for "
        "the other models and were not reconstructed by retraining."
    ])

    for target in TARGETS:

        pc = pd.read_csv(
            ROOT /
            f"Models/Model_Three/results/best_{target}_per_class_metrics.csv"
        )

        report.extend([
            "",
            f"### {target.title()} - Multinomial Naive Bayes",
            "",
            table(
                pc.sort_values("f1", ascending=False),
                [
                    "class",
                    "precision",
                    "recall",
                    "f1",
                    "support_total"
                ]
            ),
            "",
            f"Lowest class F1: "
            f"{pc.loc[pc.f1.idxmin(), 'class']} "
            f"({pc.f1.min():.3f}).",
            "",
            f"Highest class F1: "
            f"{pc.loc[pc.f1.idxmax(), 'class']} "
            f"({pc.f1.max():.3f})."
        ])

    report.extend([
        "",
        "## Discussion",
        "",
        "Logistic Regression estimates class probabilities, "
        "while Linear SVM maximizes the decision margin. "
        "Both are appropriate for sparse, high-dimensional text.",
        "",
        "Naive Bayes is computationally efficient but assumes "
        "conditional independence between features.",
        "",
        "Random Forest captures nonlinear relationships but "
        "may struggle with sparse text representations.",
        "",
        "These explanations are plausible interpretations, "
        "not experimentally established causal effects.",
        "",
        "## Limitations",
        "",
        "Only three folds were used, so stability estimates "
        "do not establish statistical significance. "
        "The same folds were used for tuning and evaluation, "
        "which can yield optimistic CV estimates. "
        "Naive Bayes requires different scaling to preserve "
        "non-negative features. Hyperparameter grids also differ.",
        "",
        "## Reproducibility",
        "",
        "Run: python Models/Model_Comparison/compare_models.py",
        "",
        "The frozen CV-selected models are recorded in "
        "cv_selection.json. Test results must not be used "
        "to change model selection or hyperparameters.",
        "",
        "No original models, training scripts or shared "
        "cross-validation splits were modified."
    ])

    (OUT / "Model_Comparison_Report.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    print(result.to_string(index=False))

    print("\nCV WINNERS:")
    print(json.dumps(winners, indent=2))

    print("\nModel comparison completed successfully.")


if __name__ == "__main__":
    main()