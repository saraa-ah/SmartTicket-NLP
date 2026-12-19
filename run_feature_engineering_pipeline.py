"""
SmartTicket-NLP | Feature Engineering Pipeline Runner

Run this file from the project root with the project's Linux virtual environment:
    python run_feature_engineering_pipeline.py

The runner executes the existing Feature Engineering scripts sequentially.
It does not delete Rerun_Results or modify the original Data/Features/Reports folders.
It stops immediately if a stage fails.

Compatibility note:
Task 5 imports a module named "04_Feature_Integration", while the current
project file is named "04_Feature_Integration_Raneem.py". Immediately before
Task 5, this runner creates a temporary compatibility copy with the expected
module name and removes it after Task 5 finishes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import shutil
import traceback

ROOT = Path(__file__).resolve().parent
FEATURE_DIR = ROOT / "Feature Engineering"
RERUN_DIR = ROOT / "Rerun_Results"
LOG_DIR = RERUN_DIR / "Reports" / "Feature_Engineering"
LOG_PATH = LOG_DIR / "feature_engineering_pipeline_run.log"

STEPS = [
    ("Task 1 - TF-IDF Vectorization",
     FEATURE_DIR / "01_TFIDF_Vectorization_Hadeel.py"),
    ("Task 2 - N-gram Feature Selection",
     FEATURE_DIR / "02_Ngrams_Feature_Selection_Sara.py"),
    ("Task 3 - Additional Numerical Features",
     FEATURE_DIR / "03_Additional_Feature_Engineering_Remas.py"),
    ("Task 4 - Feature Integration and Scaling",
     FEATURE_DIR / "04_Feature_Integration_Raneem.py"),
    ("Task 4 - Class Imbalance Distribution Analysis",
     FEATURE_DIR / "04_Imbalance_Validation.py"),
    ("Task 5 - Feature Evaluation and Final Preparation",
     FEATURE_DIR / "05_Feature_Evaluation_Safa.py"),
]

EXPECTED_INPUTS = [
    RERUN_DIR / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz",
    RERUN_DIR / "Data" / "Processed" / "test_Hadeel_model_ready.csv",
]

ALIAS_PATH = FEATURE_DIR / "04_Feature_Integration.py"
SOURCE_INTEGRATION = FEATURE_DIR / "04_Feature_Integration_Raneem.py"


def write_log(message: str) -> None:
    print(message, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def validate_environment() -> None:
    if os.name != "posix":
        raise RuntimeError(
            "This pipeline must be run from the WSL/Linux terminal, "
            "not Windows PowerShell."
        )

    if sys.prefix == sys.base_prefix:
        raise RuntimeError(
            "No active virtual environment detected. Activate .venv-linux first:\n"
            "source .venv-linux/bin/activate"
        )

    if not (ROOT / ".venv-linux").exists():
        write_log(
            "WARNING: .venv-linux folder was not found at the project root. "
            "Confirm that the active environment is the intended Linux venv."
        )

    write_log(f"Python executable: {sys.executable}")
    write_log(f"Python version: {sys.version.split()[0]}")
    write_log(f"Project root: {ROOT}")


def validate_files() -> None:
    missing = [str(p) for p in EXPECTED_INPUTS if not p.is_file()]
    missing += [str(p) for _, p in STEPS if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required input/script files are missing:\n- " + "\n- ".join(missing)
        )


def run_step(name: str, script: Path) -> None:
    write_log("\n" + "=" * 78)
    write_log(f"RUNNING: {name}")
    write_log(f"SCRIPT: {script.relative_to(ROOT)}")
    write_log("=" * 78)

    started = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )

    output = result.stdout or ""
    if output:
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(output)
            if not output.endswith("\n"):
                f.write("\n")

    elapsed = time.perf_counter() - started
    write_log(f"\nEXIT CODE: {result.returncode}")
    write_log(f"ELAPSED: {elapsed:.1f} seconds")

    if result.returncode != 0:
        raise RuntimeError(
            f"{name} failed with exit code {result.returncode}. "
            f"See log: {LOG_PATH}"
        )


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as f:
        f.write(
            "SmartTicket-NLP Feature Engineering Pipeline\n"
            f"Started: {datetime.now().astimezone().isoformat()}\n"
        )

    write_log("SMARTTICKET-NLP | FEATURE ENGINEERING PIPELINE")
    write_log(f"Started: {datetime.now().astimezone().isoformat()}")

    alias_created = False
    try:
        validate_environment()
        validate_files()

        # Do not overwrite an existing compatibility file that may belong to
        # the user's project. The runner only creates/removes its own alias.
        if ALIAS_PATH.exists():
            raise FileExistsError(
                f"Compatibility file already exists: {ALIAS_PATH}\n"
                "Inspect it before running; the runner will not overwrite it."
            )

        for name, script in STEPS[:-1]:
            run_step(name, script)

        # Task 5 imports "04_Feature_Integration", but the actual source file
        # in this project is named "04_Feature_Integration_Raneem.py".
        shutil.copy2(SOURCE_INTEGRATION, ALIAS_PATH)
        alias_created = True
        write_log(
            "\nCreated temporary compatibility module: "
            f"{ALIAS_PATH.relative_to(ROOT)}"
        )

        run_step(*STEPS[-1])

        write_log("\n" + "=" * 78)
        write_log("FEATURE ENGINEERING PIPELINE COMPLETED SUCCESSFULLY.")
        write_log(f"Run log: {LOG_PATH}")
        write_log("=" * 78)
        return 0

    except Exception as exc:
        write_log("\nPIPELINE STOPPED.")
        write_log(f"ERROR: {exc}")
        write_log(traceback.format_exc())
        write_log(f"Check the run log: {LOG_PATH}")
        return 1

    finally:
        if alias_created and ALIAS_PATH.exists():
            try:
                ALIAS_PATH.unlink()
                write_log(
                    "Removed temporary compatibility module: "
                    f"{ALIAS_PATH.relative_to(ROOT)}"
                )
            except OSError as cleanup_error:
                write_log(
                    "WARNING: Could not remove temporary compatibility module: "
                    f"{cleanup_error}"
                )


if __name__ == "__main__":
    raise SystemExit(main())
