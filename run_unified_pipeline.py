#!/usr/bin/env python3
"""
SmartTicket-NLP | Unified End-to-End Pipeline

Execution order:
1. Preprocessing
2. EDA
3. Feature Engineering
4. Model training + CV/model comparison
5. Final held-out Evaluation (the existing model runner invokes this last)

Run from the project root in WSL/Linux:
    source /home/hadee/.venvs/smartticket-nlp/bin/activate
    python run_unified_pipeline.py

Safety:
- Does not delete Rerun_Results.
- Stops immediately if any stage fails.
- Promotes reports from Rerun_Results/Reports into the project Reports folder.
- Keeps existing reports that are not regenerated.
- Archives any existing report/figure file before replacing it.
- The existing model runner promotes approved data/features into Data/Processed
  and Features, and writes model/evaluation outputs to Models and Evaluation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RERUN = ROOT / "Rerun_Results"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
ARCHIVE = ROOT / "Archive" / "unified_pipeline_backups" / STAMP

LOG_DIR = ROOT / "Reports" / "Model_Pipeline"
LOG_PATH = LOG_DIR / "unified_pipeline.log"

PREPROCESSING_RUNNER = ROOT / "run_preprocessing_pipeline.py"
EDA_SCRIPT = ROOT / "EDA" / "EDA_Raneem.py"
FEATURE_RUNNER = ROOT / "run_feature_engineering_pipeline.py"
MODEL_RUNNER = ROOT / "run_models_pipeline.py"

# Rerun report folder -> canonical project report folder.
# Feature_Engineering is mapped to the existing project convention FeatureEngineering.
REPORT_MAPPINGS = {
    "Preprocessing": "Preprocessing",
    "EDA": "EDA",
    "Feature_Engineering": "FeatureEngineering",
    "ClassImbalance": "ClassImbalance",
}


def log(message: str) -> None:
    print(message, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def run_stage(label: str, script: Path) -> None:
    if not script.is_file():
        raise FileNotFoundError(f"Required script is missing: {script}")

    log("\n" + "=" * 80)
    log(f"STAGE: {label}")
    log(f"SCRIPT: {script.relative_to(ROOT)}")
    log("=" * 80)

    started = time.perf_counter()
    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"

    # Stream child output live. subprocess.run(..., stdout=PIPE) waits for the
    # entire stage to finish before displaying anything, which looked like a hang.
    process = subprocess.Popen(
        [sys.executable, "-u", str(script)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=child_env,
    )

    assert process.stdout is not None
    try:
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
        return_code = process.wait()
    except KeyboardInterrupt:
        log("\nINTERRUPTED: stopping the active child process...")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        process.stdout.close()

    elapsed = time.perf_counter() - started
    log(f"EXIT CODE: {return_code} | ELAPSED: {elapsed:.1f} seconds")

    if return_code != 0:
        raise RuntimeError(
            f"Stage failed: {label}. Fix the error before continuing. "
            f"See log: {LOG_PATH}"
        )


def archive_existing_file(destination: Path) -> None:
    """Back up a destination file before replacing it."""
    if not destination.is_file():
        return

    try:
        relative = destination.relative_to(ROOT)
    except ValueError:
        relative = Path(destination.name)

    backup = ARCHIVE / relative
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(destination, backup)


def copy_tree_contents(source: Path, destination: Path) -> int:
    """
    Copy files recursively, overwriting same-name files only.
    Files in destination that are absent from source are preserved.
    """
    if not source.is_dir():
        return 0

    copied = 0
    for source_file in source.rglob("*"):
        if not source_file.is_file():
            continue

        relative = source_file.relative_to(source)
        target_file = destination / relative
        target_file.parent.mkdir(parents=True, exist_ok=True)

        if target_file.exists():
            archive_existing_file(target_file)

        shutil.copy2(source_file, target_file)
        copied += 1

    return copied


def sync_rerun_reports(stage_name: str) -> None:
    """Promote reports from Rerun_Results/Reports into root Reports."""
    source_root = RERUN / "Reports"
    if not source_root.is_dir():
        log(f"REPORT SYNC: no Rerun report directory found after {stage_name}.")
        return

    total = 0
    for source_name, destination_name in REPORT_MAPPINGS.items():
        source = source_root / source_name
        if not source.is_dir():
            continue

        destination = ROOT / "Reports" / destination_name
        copied = copy_tree_contents(source, destination)
        total += copied
        log(
            f"REPORT SYNC: {source.relative_to(ROOT)} -> "
            f"{destination.relative_to(ROOT)} ({copied} files)"
        )

    log(f"REPORT SYNC COMPLETE after {stage_name}: {total} files copied.")


def sync_eda_figures() -> None:
    """Promote generated EDA figures while preserving unrelated existing figures."""
    source = RERUN / "EDA" / "Figures_Raneem"
    destination = ROOT / "EDA" / "Figures_Raneem"

    if not source.is_dir():
        log("EDA FIGURE SYNC: no Rerun_Results/EDA/Figures_Raneem folder found.")
        return

    copied = copy_tree_contents(source, destination)
    log(
        f"EDA FIGURE SYNC: {source.relative_to(ROOT)} -> "
        f"{destination.relative_to(ROOT)} ({copied} files)"
    )


def validate_setup() -> None:
    if os.name != "posix":
        raise RuntimeError(
            "Run the unified pipeline in WSL/Linux, not Windows PowerShell."
        )

    if sys.prefix == sys.base_prefix:
        raise RuntimeError(
            "No active virtual environment detected. Activate the project "
            "environment first:\nsource /home/hadee/.venvs/smartticket-nlp/bin/activate"
        )

    required = [
        PREPROCESSING_RUNNER,
        EDA_SCRIPT,
        FEATURE_RUNNER,
        MODEL_RUNNER,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required pipeline files are missing:\n- " + "\n- ".join(missing)
        )

    # Avoid silently reusing outputs from a previous run. Existing outputs
    # are not deleted automatically; the user must archive/clean them intentionally.
    expected_fresh_outputs = [
        RERUN / "Data" / "Processed" / "english_candidates_Sara.csv",
        RERUN / "Data" / "Processed" / "duplicates_missing_processed_Remas.csv",
        RERUN / "Data" / "Processed" / "text_cleaning_processed_Safa.csv.gz",
        RERUN / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz",
        RERUN / "Data" / "Processed" / "test_Hadeel_model_ready.csv",
    ]
    existing = [str(path.relative_to(ROOT)) for path in expected_fresh_outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Rerun_Results already contains outputs from an earlier run. "
            "The pipeline will not delete or overwrite them automatically.\n"
            "Archive the previous run or clear only the intended Rerun_Results "
            "outputs after confirming they are no longer needed.\nExisting files:\n- "
            + "\n- ".join(existing)
        )

    log(f"Project root: {ROOT}")
    log(f"Python executable: {sys.executable}")
    log(f"Python version: {sys.version.split()[0]}")
    log(f"Rerun workspace: {RERUN}")


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(
        "SmartTicket-NLP Unified Pipeline\n"
        f"Started: {datetime.now().astimezone().isoformat()}\n",
        encoding="utf-8",
    )

    log("SMARTTICKET-NLP | UNIFIED END-TO-END PIPELINE")
    log(f"Started: {datetime.now().astimezone().isoformat()}")

    try:
        validate_setup()

        # 1. PREPROCESSING
        run_stage("1/5 - Preprocessing", PREPROCESSING_RUNNER)
        sync_rerun_reports("Preprocessing")

        # 2. EDA
        run_stage("2/5 - Exploratory Data Analysis", EDA_SCRIPT)
        sync_rerun_reports("EDA")
        sync_eda_figures()

        # 3. FEATURE ENGINEERING
        run_stage("3/5 - Feature Engineering", FEATURE_RUNNER)
        sync_rerun_reports("Feature Engineering")

        # 4. MODEL TRAINING + CV COMPARISON
        # The existing model runner promotes approved Rerun_Results data/features
        # into the canonical Data/Processed and Features folders before training.
        run_stage("4/5 - Model Training and Cross-Validation Comparison", MODEL_RUNNER)

        # The existing model runner also executes Evaluation as its final internal
        # step, after all models and the comparison outputs have been generated.
        # Evaluation remains in its own project-level Evaluation/ directory.
        sync_rerun_reports("Model Training and Evaluation")

        required_outputs = [
            ROOT / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz",
            ROOT / "Data" / "Processed" / "test_Hadeel_model_ready.csv",
            ROOT / "Models" / "Model_Comparison" / "cv_comparison.csv",
            ROOT / "Evaluation" / "test_comparison.csv",
            ROOT / "Evaluation" / "evaluation_manifest.json",
            ROOT / "Evaluation" / "Evaluation_Report.md",
        ]
        missing = [str(path.relative_to(ROOT)) for path in required_outputs if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Unified pipeline finished, but expected final outputs are missing:\n- "
                + "\n- ".join(missing)
            )

        log("\n" + "=" * 80)
        log("UNIFIED PIPELINE COMPLETED SUCCESSFULLY.")
        log("Order: Preprocessing -> EDA -> Feature Engineering -> Model Training -> Evaluation.")
        log("Processed datasets/features were promoted by the model pipeline.")
        log("Rerun reports were synchronized into the project Reports folder.")
        log("Evaluation outputs remain in the separate Evaluation folder.")
        log(f"Backup of replaced reports/figures, if any: {ARCHIVE}")
        log(f"Run log: {LOG_PATH}")
        log("=" * 80)
        return 0

    except Exception as exc:
        log("\nUNIFIED PIPELINE STOPPED.")
        log(f"ERROR: {exc}")
        log(traceback.format_exc())
        log(f"See run log: {LOG_PATH}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
