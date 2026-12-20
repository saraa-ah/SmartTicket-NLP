#!/usr/bin/env python3
"""Run the approved SmartTicket-NLP preprocessing stages in a safe, fixed order.

This runner does not delete or overwrite existing outputs. Each stage retains
its own overwrite protection. All required scripts are checked before stage 1.
Run from the project root with the project's activated WSL/Linux environment.
"""
from __future__ import annotations

import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "Rerun_Results" / "Reports" / "Preprocessing"
LOG_PATH = LOG_DIR / "preprocessing_pipeline_run.log"

STEPS = [
    ("1/7 - Language Filtering", "Preprocessing/language_filtering_sara.py"),
    ("2/7 - Duplicates and Missing Values", "Preprocessing/Duplicates_Missing_Remas.py"),
    ("3/7 - Text Cleaning", "Preprocessing/Text_Cleaning_Safa.py"),
    ("4/7 - Dataset Preparation and Group-Aware Split", "Preprocessing/Dataset_Preparation_Hadeel.py"),
    ("5/7 - German Text Correction", "Preprocessing/German_Text_Correction_Hadeel.py"),
    ("6/7 - Approved Manual Test Exclusion (source_row_id=9697)", "Preprocessing/Exclude_Manual_Test_Ticket.py"),
    ("7/7 - Final Preprocessing Validation", "Preprocessing/Validate_Preprocessing_Hadeel.py"),
]

def write_log(message: str) -> None:
    print(message, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")

def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(
        "SmartTicket-NLP Preprocessing Pipeline\n"
        f"Started: {datetime.now().astimezone().isoformat()}\n"
        f"Python: {sys.executable}\n\n",
        encoding="utf-8",
    )

    try:
        if os.name != "posix":
            raise RuntimeError("Run this pipeline in WSL/Linux, not Windows PowerShell.")
        if sys.prefix == sys.base_prefix:
            raise RuntimeError(
                "No active virtual environment detected. Activate the project "
                "environment before running this script."
            )

        # Preflight: fail before changing any data if a required stage is missing.
        missing = [relative for _, relative in STEPS if not (ROOT / relative).is_file()]
        if missing:
            raise FileNotFoundError(
                "Required preprocessing scripts are missing:\n- "
                + "\n- ".join(missing)
            )

        write_log("SMARTTICKET-NLP | PREPROCESSING PIPELINE")
        write_log(f"Project root: {ROOT}")
        write_log(f"Python version: {sys.version.split()[0]}")
        write_log("Preflight: all seven stage scripts are present.")
        write_log("No existing files will be deleted by this runner.")

        for label, relative in STEPS:
            script = ROOT / relative
            write_log("\n" + "=" * 78)
            write_log(f"RUNNING: {label}")
            write_log(f"SCRIPT: {relative}")
            write_log("=" * 78)

            completed = subprocess.run(
                [sys.executable, "-u", str(script)],
                cwd=ROOT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                check=False,
            )
            write_log(f"EXIT CODE: {completed.returncode}")
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Preprocessing stopped at {label} (exit code "
                    f"{completed.returncode}). Later stages were not run."
                )

        write_log("\nPREPROCESSING PIPELINE COMPLETED SUCCESSFULLY.")
        write_log(
            "Order: Language Filtering -> Duplicates/Missing -> Text Cleaning "
            "-> Dataset Preparation/Split -> German Correction -> "
            "Manual Test Exclusion (9697) -> Final Validation."
        )
        write_log(f"Run log: {LOG_PATH}")
        return 0

    except KeyboardInterrupt:
        write_log("\nINTERRUPTED by user. No later stages were started.")
        return 130
    except Exception as exc:
        write_log("\nPREPROCESSING PIPELINE STOPPED.")
        write_log(f"ERROR: {exc}")
        write_log(traceback.format_exc())
        write_log(f"See log: {LOG_PATH}")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
