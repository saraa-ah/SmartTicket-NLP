from pathlib import Path
import hashlib
import json
import platform
import warnings
import argparse
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CV = ROOT / "Models/Model_Comparison"

TARGETS = ("queue", "priority")
IDS = ["source_row_id", "group_id"]

NUM = [
    "word_count",
    "char_count",
    "subject_length",
    "body_length",
    "has_subject"
]

TEXT = "processed_text"

MODELS = {
    "Logistic Regression": (
        "Models/Model_One/artifacts/best_{target}_logistic_regression.joblib",
        "Models/Model_One/results/best_hyperparameters.json",
        "LogisticRegression"
    ),
    "Linear SVM": (
        "Models/Model_Two/best_{target}_linear_svc.joblib",
        "Models/Model_Two/best_hyperparameters.json",
        "LinearSVC"
    ),
    "Multinomial Naive Bayes": (
        "Models/Model_Three/models/best_{target}_multinomial_nb.joblib",
        "Models/Model_Three/results/best_hyperparameters.json",
        "MultinomialNB"
    ),
    "Random Forest": (
        "Models/Random_Forest/best_{target}_model.joblib",
        "Models/Random_Forest/best_hyperparameters.json",
        "RandomForestClassifier"
    )
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def md_table(df, cols):
    a = df[cols].copy()
    for c in a.select_dtypes(include="number"):
        a[c] = a[c].map(lambda x: f"{x:.4f}")
    return "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n" + "\n".join(
        "| " + " | ".join(str(x) for x in r) + " |"
        for r in a.itertuples(index=False, name=None)
    )


def check_matrix(actual, reference, description):
    actual = sparse.csr_matrix(actual)
    reference = sparse.csr_matrix(reference)

    require(actual.shape == reference.shape,
            description + ": shape mismatch")

    require(np.isfinite(actual.data).all(),
            description + ": nonfinite features")

    delta = actual - reference
    max_abs = float(np.max(np.abs(delta.data))) if delta.nnz else 0.0

    require(max_abs <= 1e-6,
            f"{description}: max feature difference {max_abs}")

    return max_abs


def load_inputs():
    train_path = ROOT / "Data/Processed/train_Hadeel_english_corrected.csv.gz"
    test_path = ROOT / "Data/Processed/test_Hadeel_model_ready.csv"

    cols = IDS + [TEXT, *TARGETS]

    train = pd.read_csv(train_path, usecols=cols)
    test = pd.read_csv(test_path, usecols=cols)

    require((len(train), len(test)) == (15497, 3873),
            "Unexpected row counts")

    for split, data in [("train", train), ("test", test)]:
        require(
            not data.isna().any().any()
            and data.source_row_id.is_unique
            and data[TEXT].str.strip().ne("").all(),
            f"Invalid {split} data"
        )

        for p in [
            f"Features/Safa/{split}_row_ids.csv",
            f"Features/Remas/{split}_row_ids.csv"
        ]:
            require(
                data[IDS].equals(pd.read_csv(ROOT / p, usecols=IDS)),
                f"Row alignment failed: {p}"
            )

    require(
        train[IDS].equals(pd.read_csv(
            ROOT / "Models/Shared/train_row_ids.csv",
            usecols=IDS
        )),
        "Training IDs differ from shared CV"
    )

    overlap = {}

    for col in [*IDS, TEXT]:
        overlap[col] = len(set(train[col]) & set(test[col]))
        require(overlap[col] == 0, "Train-test overlap: " + col)

    feature_paths = [
        ROOT / f"Features/Remas/extra_features_{s}.csv"
        for s in ["train", "test"]
    ]

    trn, ten = (
        pd.read_csv(p, usecols=IDS + NUM)
        for p in feature_paths
    )

    for frame, extra in [(train, trn), (test, ten)]:
        require(frame[IDS].equals(extra[IDS]),
                "Numeric feature rows misaligned")

        require(
            np.isfinite(extra[NUM]).all().all()
            and extra[NUM].ge(0).all().all()
            and extra.has_subject.isin([0, 1]).all(),
            "Invalid numeric data"
        )

    config = json.loads(
        (ROOT / "Features/Safa/selected_feature_config.json")
        .read_text(encoding="utf-8")
    )

    test_x = pd.concat([test[[TEXT]], ten[NUM]], axis=1)

    return (
        train, test, trn[NUM].to_numpy(float),
        test_x, config, overlap,
        {
            str(p.relative_to(ROOT)): sha(p)
            for p in [train_path, test_path, *feature_paths]
        }
    )


def validate_model(model, name, target, config):
    require(type(model).__name__ == MODELS[name][2],
            f"Wrong classifier: {name}")

    params = model.get_params()

    if name == "Random Forest":
        for k, v in config["parameters"].items():
            require(params[k] == v, f"RF {k} mismatch")

    elif name == "Multinomial Naive Bayes":
        require(
            params["alpha"] == config["alpha"]
            and params["fit_prior"] is False
            and params["class_prior"] is None
            and config["prior_mode"] == "uniform",
            "NB saved parameters differ"
        )

    else:
        require(params["C"] == config["C"],
                f"{name} C mismatch")

    if name != "Multinomial Naive Bayes":
        require(params["class_weight"] == "balanced",
                "Class weight mismatch")

def evaluate_one(name,target,train,test,train_numeric,test_x,config,refs):
    path=ROOT/MODELS[name][0].format(target=target)
    before=sha(path)
    meta=json.loads((ROOT/MODELS[name][1]).read_text(encoding="utf-8"))
    best=meta[target] if name=="Random Forest" else meta["best_by_target"][target]
    texts=test_x[TEXT].to_numpy()
    cols=NUM if target=="priority" else []

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        obj=joblib.load(path)

        if isinstance(obj,dict):
            require(obj["target"]==target and list(obj["numeric_columns"])==cols,"Bundle target or feature order mismatch")
            model,vec,scaler=obj["model"],obj["vectorizer"],obj["scaler"]
        else:
            model=obj.named_steps["classifier"]
            ft=obj.named_steps["features"]
            require(ft.transformers_[0][2]==TEXT,"RF text column mismatch")
            vec=ft.named_transformers_["text"]
            scaler=ft.named_transformers_.get("numeric")
            if cols:
                require(ft.transformers_[1][2]==cols,"RF numeric feature order mismatch")

        validate_model(model,name,target,best)

        require(vec.get_feature_names_out().tolist()+cols==config[target]["feature_names"],"Wrong feature order/vocabulary")

        required={
            "ngram_range":(1,2),
            "lowercase":False,
            "token_pattern":r"\S+",
            "min_df":2,
            "max_df":.95,
            "sublinear_tf":True,
            "norm":"l2"
        }

        require(all(vec.get_params()[k]==v for k,v in required.items()),"TF-IDF config differs")
        require(set(model.classes_)==set(train[target])==set(test[target]),"Training/model/test labels differ")

        text_matrix=vec.transform(texts)
        text_delta=check_matrix(text_matrix,refs["queue"],name+" text")

        if cols:
            require(scaler is not None and scaler.n_samples_seen_==len(train),"Scaler missing or wrong training sample count")

            if name=="Multinomial Naive Bayes":
                require(isinstance(scaler,MinMaxScaler) and scaler.clip and scaler.feature_range==(0,1),"NB nonnegative scaler mismatch")
                np.testing.assert_allclose(scaler.data_min_,train_numeric.min(axis=0))
                np.testing.assert_allclose(scaler.data_max_,train_numeric.max(axis=0))
            else:
                require(isinstance(scaler,StandardScaler),"Unexpected priority scaler")
                np.testing.assert_allclose(scaler.mean_,train_numeric.mean(axis=0),rtol=1e-7)
                np.testing.assert_allclose(scaler.var_,train_numeric.var(axis=0),rtol=1e-7)

            scaler_input=test_x[cols] if hasattr(scaler,"feature_names_in_") else test_x[cols].to_numpy(float)
            num=scaler.transform(scaler_input)
            matrix=sparse.hstack([text_matrix,sparse.csr_matrix(num)],format="csr")
        else:
            require(scaler is None,"Unexpected Queue scaler")
            matrix=text_matrix

        require(matrix.shape==(len(test),model.n_features_in_) and np.isfinite(matrix.data).all(),"Matrix dimension or finite-value check failed")

        if name=="Multinomial Naive Bayes":
            require((matrix.data>=0).all(),"NB has negative test features")
            full_delta=None if cols else text_delta
        else:
            full_delta=check_matrix(matrix,refs[target],name+" full features")

        if isinstance(obj,dict):
            pred=model.predict(matrix)
        else:
            prepared=ft.transform(test_x)
            check_matrix(prepared,matrix,name+" pipeline consistency")
            pred=obj.predict(test_x)
            np.testing.assert_array_equal(pred,model.predict(prepared))

        if isinstance(obj,dict):
            np.testing.assert_array_equal(pred,model.predict(matrix))

    require(sha(path)==before,"Original artifact modified")
    require(len(pred)==len(test) and set(pred).issubset(set(model.classes_)),"Invalid predictions")

    mismatch=sorted({
        str(w.message.original_sklearn_version)
        for w in ws
        if isinstance(w.message,InconsistentVersionWarning)
    })

    other=sorted({
        str(w.message)
        for w in ws
        if not isinstance(w.message,InconsistentVersionWarning)
    })

    metrics={
        "target":target,
        "model":name,
        "n_test":len(test),
        "accuracy":accuracy_score(test[target],pred),
        "macro_precision":precision_score(test[target],pred,average="macro",zero_division=0),
        "macro_recall":recall_score(test[target],pred,average="macro",zero_division=0),
        "macro_f1":f1_score(test[target],pred,average="macro",zero_division=0),
        "weighted_f1":f1_score(test[target],pred,average="weighted",zero_division=0),
        "compatibility_status":"PROVISIONAL_VERSION_MISMATCH" if mismatch else "MATCHED_VERSION"
    }

    labels=sorted(model.classes_)

    details=classification_report(
        test[target],pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    reports=[]

    for label,value in details.items():
        if isinstance(value,dict):
            reports.append({
                "target":target,
                "model":name,
                "class":label,
                "precision":value["precision"],
                "recall":value["recall"],
                "f1_score":value["f1-score"],
                "support":int(value["support"])
            })
        else:
            reports.append({
                "target":target,
                "model":name,
                "class":label,
                "precision":np.nan,
                "recall":np.nan,
                "f1_score":value,
                "support":len(test)
            })

    matrix_cm=confusion_matrix(test[target],pred,labels=labels)

    require(matrix_cm.sum()==len(test),"Confusion matrix count mismatch")
    require(np.array_equal(matrix_cm.sum(axis=1),test[target].value_counts().reindex(labels).to_numpy()),"Confusion matrix label counts mismatch")

    audit={
        "target":target,
        "model":name,
        "artifact":str(path.relative_to(ROOT)),
        "artifact_sha256":before,
        "n_features":matrix.shape[1],
        "feature_order_match":True,
        "scaler":type(scaler).__name__ if scaler is not None else "none",
        "text_max_abs_delta":text_delta,
        "full_max_abs_delta_vs_shared":full_delta,
        "serialized_sklearn_version":",".join(mismatch) if mismatch else sklearn.__version__,
        "runtime_sklearn_version":sklearn.__version__,
        "runtime_python":platform.python_version(),
        "runtime_numpy":np.__version__,
        "runtime_pandas":pd.__version__,
        "runtime_scipy":scipy.__version__,
        "runtime_joblib":joblib.__version__,
        "other_warnings":other,
        "status":metrics["compatibility_status"]
    }

    return metrics,pd.DataFrame(reports),matrix_cm,labels,audit

def make_confusion_plot(out,target,matrices,provisional):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(
        2,2,
        figsize=(20,16) if target=="queue" else (13,10),
        layout="constrained"
    )

    for ax,(name,cm,labels) in zip(axes.flat,matrices):
        normalized=cm/cm.sum(axis=1,keepdims=True)
        im=ax.imshow(normalized,cmap="Blues",vmin=0,vmax=1)

        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(
                    j,i,str(cm[i,j]),
                    ha="center",va="center",
                    fontsize=9,
                    color="white" if normalized[i,j]>.55 else "#12243b"
                )

        ax.set_xticks(range(len(labels)),labels,rotation=47,ha="right",fontsize=9)
        ax.set_yticks(range(len(labels)),labels,fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name+(" (provisional)" if name in provisional else ""),weight="bold")

    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label="Fraction of actual class")
    fig.suptitle(f"{target.title()} | Holdout confusion matrices (counts; color row-normalized)",fontsize=17,weight="bold")
    fig.savefig(out/f"{target}_confusion_matrix.png",dpi=180)
    plt.close(fig)


def frozen_inputs():
    selection=json.loads((CV/"cv_selection.json").read_text(encoding="utf-8"))

    require(
        selection["cv_comparison_sha256"]==sha(CV/"cv_comparison.csv"),
        "CV selection fingerprint changed"
    )

    for file,digest in selection["input_sha256"].items():
        require(sha(ROOT/file)==digest,"Frozen CV input changed: "+file)

    cv=pd.read_csv(CV/"cv_comparison.csv")
    winners=selection["winners"]

    for target in TARGETS:
        require(
            cv[cv.target==target]
            .sort_values(["mean_macro_f1","std_macro_f1"],ascending=[False,True])
            .iloc[0].model==winners[target],
            "Invalid frozen choice"
        )

    train,test,train_num,test_x,config,overlap,input_hashes=load_inputs()

    refs={
        t:sparse.load_npz(ROOT/f"Features/Safa/{t}_test_features.npz").tocsr()
        for t in TARGETS
    }

    for t in TARGETS:
        require(refs[t].shape==tuple(config[t]["final_test_shape"]),"Shared feature matrix shape mismatch")

    return cv,winners,train,test,train_num,test_x,config,overlap,input_hashes,refs


def worker(target):
    require(sklearn.__version__=="1.9.1","LR worker must use scikit-learn 1.9.1")

    _,_,train,test,train_num,test_x,config,_,input_hashes,refs=frozen_inputs()

    score,report,cm,labels,audit=evaluate_one(
        "Logistic Regression",target,train,test,
        train_num,test_x,config,refs
    )

    require(audit["status"]=="MATCHED_VERSION","Unexpected LR version mismatch")

    payload={
        "score":score,
        "report":report.to_dict("records"),
        "cm":cm.tolist(),
        "labels":[str(x) for x in labels],
        "audit":audit,
        "input_hashes":input_hashes,
        "test_id_order_sha256":hashlib.sha256(test[IDS].to_csv(index=False).encode()).hexdigest()
    }

    print(json.dumps(payload),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=HERE)
    parser.add_argument("--lr-python",type=Path,default=Path(sys.executable))
    parser.add_argument("--worker-target",choices=TARGETS)
    args=parser.parse_args()

    if args.worker_target:
        worker(args.worker_target)
        return

    import matplotlib

    out=args.output_dir.resolve()

    require(out.is_dir(),"Output directory must already exist")
    require(args.lr_python.is_file(),"Missing LR environment; specify --lr-python")

    cv,winners,train,test,train_num,test_x,config,overlap,input_hashes,refs=frozen_inputs()

    metrics=[]
    details={t:[] for t in TARGETS}
    matrices={t:[] for t in TARGETS}
    audits=[]
    failures=[]

    for t in TARGETS:
        for name in MODELS:
            try:
                if name=="Logistic Regression":
                    proc=subprocess.run(
                        [
                            str(args.lr_python),
                            str(Path(__file__).resolve()),
                            "--worker-target",t
                        ],
                        capture_output=True,text=True,encoding="utf-8"
                    )

                    require(proc.returncode==0,"LR worker failed: "+proc.stderr.strip())
                    payload=json.loads(proc.stdout)

                    require(payload["input_hashes"]==input_hashes,"LR worker data hashes differ")

                    require(
                        payload["test_id_order_sha256"]==
                        hashlib.sha256(test[IDS].to_csv(index=False).encode()).hexdigest(),
                        "LR worker record order differs"
                    )

                    score=payload["score"]
                    report=pd.DataFrame(payload["report"])
                    cm=np.asarray(payload["cm"],dtype=int)
                    labels=payload["labels"]
                    audit=payload["audit"]
                else:
                    score,report,cm,labels,audit=evaluate_one(
                        name,t,train,test,train_num,test_x,config,refs
                    )

                metrics.append(score)
                details[t].append(report)
                matrices[t].append((name,cm,labels))
                audits.append(audit)

                print(t,name,"Macro F1",score["macro_f1"],score["compatibility_status"],flush=True)

            except Exception as e:
                failures.append({
                    "target":t,
                    "model":name,
                    "error":f"{type(e).__name__}: {e}"
                })
                print("FAILED",t,name,repr(e),flush=True)

    require(metrics,"No model predictions available")

    comparison=pd.DataFrame(metrics).merge(
        cv[["target","model","mean_macro_f1","std_macro_f1","cv_rank","selected_by_cv"]],
        on=["target","model"],
        validate="one_to_one"
    )

    comparison["test_minus_cv_macro_f1"]=comparison.macro_f1-comparison.mean_macro_f1

    comparison["observed_test_rank"]=comparison.groupby("target").macro_f1.rank(
        method="min",ascending=False
    ).astype(int)

    comparison.sort_values(["target","observed_test_rank"],inplace=True)
    comparison.to_csv(out/"test_comparison.csv",index=False)
    pd.DataFrame(audits).to_csv(out/"artifact_validation.csv",index=False)

    for t in TARGETS:
        if details[t]:
            pd.concat(details[t],ignore_index=True).to_csv(
                out/f"{t}_classification_report.csv",index=False
            )

            make_confusion_plot(
                out,t,matrices[t],
                {a["model"] for a in audits if a["target"]==t and a["status"]=="PROVISIONAL_VERSION_MISMATCH"}
            )

            pd.DataFrame([
                {
                    "model":name,
                    "actual":a,
                    "predicted":b,
                    "count":int(cm[i,j])
                }
                for name,cm,labels in matrices[t]
                for i,a in enumerate(labels)
                for j,b in enumerate(labels)
            ]).to_csv(out/f"{t}_confusion_matrix.csv",index=False)

    manifest={
        "runtime":{
            "python":platform.python_version(),
            "scikit_learn":sklearn.__version__,
            "numpy":np.__version__,
            "pandas":pd.__version__,
            "scipy":scipy.__version__,
            "joblib":joblib.__version__,
            "matplotlib":matplotlib.__version__
        },
        "cv_selection_sha256":sha(CV/"cv_selection.json"),
        "cv_winners":winners,
        "n_training":len(train),
        "n_test":len(test),
        "train_test_overlap":overlap,
        "test_id_order_sha256":hashlib.sha256(test[IDS].to_csv(index=False).encode()).hexdigest(),
        "input_sha256":input_hashes,
        "artifacts":audits,
        "failures":failures
    }

    (out/"evaluation_manifest.json").write_text(
        json.dumps(manifest,indent=2)+"\n",
        encoding="utf-8"
    )

    report=[
        "# SmartTicket-NLP - Final Holdout Test Evaluation",
        "",
        "## Output Location",
        "",
        "The existing root Evaluation directory was reused because no Models/Evaluation folder exists in the supplied project.",
        "",
        "## Evaluation Protocol",
        "",
        "The CV winners were frozen before opening the reserved test dataset. All original saved models and fitted preprocessing components were used without retraining, resampling or hyperparameter tuning.",
        "",
        f"Training records: {len(train):,}",
        "",
        f"Test records: {len(test):,}",
        "",
        f"Train-test overlap checks: {overlap}",
        "",
        "Record order, feature vocabulary and numerical feature order were verified. Naive Bayes uses its original nonnegative clipped MinMaxScaler for priority classification.",
        "",
        "## Compatibility",
        "",
        f"All models, including Logistic Regression, use the same scikit-learn {sklearn.__version__} environment.",
        "",
        "Serialized model versions are checked against the runtime environment. Any version mismatch is reported in the evaluation audit.",
        "",
        md_table(pd.DataFrame(audits),[
            "target","model","serialized_sklearn_version",
            "runtime_sklearn_version","status"
        ]),
        "",
        f"Successful evaluations: {len(metrics)}/8.",
        "",
        f"Failed evaluations: {len(failures)}."
    ]

    if failures:
        report+=["","## Failures","",md_table(
            pd.DataFrame(failures),["target","model","error"]
        )]

    for t in TARGETS:
        a=comparison[comparison.target==t]

        report+=["",f"## {t.title()} Results",""]

        if a.empty:
            report.append("No valid inference; no ranking.")
            continue

        report.append(md_table(a,[
            "model","accuracy","macro_precision",
            "macro_recall","macro_f1","weighted_f1",
            "mean_macro_f1","test_minus_cv_macro_f1",
            "compatibility_status"
        ]))

        best=a.iloc[0]
        frozen=a[a.model==winners[t]]

        report += [
            "",
            f"Highest observed test Macro F1: **{best.model} ({best.macro_f1:.4f})**.",
            f"Compatibility status: {best.compatibility_status}.",
            "",
            f"Frozen CV choice: **{winners[t]}**.",
            "",
            "Observed test performance is descriptive and does not change model selection."
        ]

        if len(frozen):
            report.append(
                f"Selected model test Macro F1: {frozen.iloc[0].macro_f1:.4f}; "
                f"change from CV: {frozen.iloc[0].test_minus_cv_macro_f1:+.4f}."
            )

        report+=["","### Per-class Performance",""]

        pcs=pd.concat(details[t],ignore_index=True)
        classes=sorted(test[t].unique())

        for name in a.model:
            cls=pcs[
                (pcs.model==name)&pcs["class"].isin(classes)
            ].sort_values("f1_score")

            low=cls.iloc[0]
            high=cls.iloc[-1]

            _,cm,labels=next(x for x in matrices[t] if x[0]==name)

            row=labels.index(low["class"])
            others=cm[row].copy()
            others[row]=0

            confused=labels[int(others.argmax())]

            report.append(
                f"- {name}: weakest class {low['class']} "
                f"(F1={low.f1_score:.3f}, recall={low.recall:.3f}, "
                f"support={int(low.support)}); "
                f"strongest class {high['class']} "
                f"(F1={high.f1_score:.3f})."
                +(f" Most frequent error: {confused} ({others.max()} records)." if others.max()>0 else "")
            )

        summary=pcs[pcs["class"].isin(classes)].groupby("class").agg(
            mean_f1=("f1_score","mean"),
            support=("support","first")
        ).reset_index().sort_values("mean_f1")

        report+=["","Mean class F1 across evaluated models:","",
                 md_table(summary,["class","support","mean_f1"])]

    report += [
        "",
        "## Generalization and Limitations",
        "",
        "Test-minus-CV Macro F1 measures the observed difference from the three-fold CV mean. It is not a statistical significance test.",
        "",
        "The final saved models were fitted on the full training set, while CV models were fitted on smaller training folds. Sampling variability and class imbalance may explain performance differences.",
        "",
        "Macro F1 gives equal importance to each class. Accuracy and weighted F1 can favor majority classes.",
        "",
        "The leakage checks cover recorded groups, source IDs and exact processed text, but do not establish that all semantic near-duplicates are absent.",
        "",
        "Successful loading and deterministic predictions do not guarantee cross-version equivalence. This evaluation uses one runtime scikit-learn version for all models.",
        "",
        "No model configuration or hyperparameter was changed using test results.",
        "",
        "## Reproducibility",
        "",
        "Run from the project root:",
        "",
        "`.venv-linux/bin/python Evaluation/evaluate_models.py`",
        "",
        "Input hashes, artifact hashes, record order and compatibility information are recorded in evaluation_manifest.json."
    ]

    (out/"Evaluation_Report.md").write_text(
        "\n".join(report)+"\n",encoding="utf-8"
    )

    print(comparison.to_string(index=False),flush=True)

    require(not failures and len(metrics)==8,
            "Some evaluations failed; check Evaluation_Report.md")

    require(all(a["status"]=="MATCHED_VERSION" for a in audits),
            "Provisional results: use matching scikit-learn versions")

    print("FINAL EVALUATION COMPLETED: 8 matched-version evaluations.",flush=True)


if __name__=="__main__":
    main()