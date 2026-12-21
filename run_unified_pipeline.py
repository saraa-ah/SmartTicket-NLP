#!/usr/bin/env python3
"""
SmartTicket-NLP | Unified End-to-End Pipeline (cross-platform: Windows / Linux / macOS)

Execution order
    0. Environment validation            (validate_environment.py)
    1. Preprocessing                     (run_preprocessing_pipeline.py, 7 team scripts)
    2. Exploratory Data Analysis         (EDA/EDA_Raneem.py)
    3. Feature Engineering               (run_feature_engineering_pipeline.py, 6 team scripts)
    4. CV preparation, model training, CV comparison and final held-out evaluation
                                         (run_models_pipeline.py)
    5. Inference-artifact export         (Application/export_inference_bundle.py)
    6. Automatic report generation       (generate_reports.py)
    7. Output validation                 (validate_outputs.py)

Run from the project root with the root .venv:
    .venv\\Scripts\\python.exe run_unified_pipeline.py        (Windows)
    .venv/bin/python run_unified_pipeline.py                 (Linux / macOS)
or simply:  .\\run_pipeline_windows.ps1

Safety
    * Nothing is ever deleted. If a previous Rerun_Results/ folder exists it is MOVED
      to Archive/Rerun_Results_before_full_run_<timestamp>/ before the new run starts
      (the individual team scripts refuse to overwrite existing outputs).
    * Reports/figures replaced by promotion are copied to Archive/unified_pipeline_backups/<timestamp>/.
    * The run stops at the first failing required stage.
    * Execution evidence is written to Reports/Execution_Logs/ (text log + JSON metadata).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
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
LOG_DIR = ROOT / "Reports" / "Execution_Logs"
LOG_PATH = LOG_DIR / f"unified_pipeline_{STAMP}.log"
META_PATH = LOG_DIR / f"unified_pipeline_{STAMP}.json"

# Rerun report folder -> canonical project report folder.
REPORT_MAPPINGS = {
    "Preprocessing": "Preprocessing",
    "EDA": "EDA",
    "Feature_Engineering": "FeatureEngineering",
    "ClassImbalance": "ClassImbalance",
}

STAGES: list[dict] = []          # filled while running (stage evidence)


def log(message: str = "") -> None:
    print(message, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def child_env() -> dict:
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    return env


def run_stage(label: str, script: Path, *, required: bool = True, args: list[str] | None = None) -> dict:
    if not script.is_file():
        raise FileNotFoundError(f"Required script is missing: {script}")
    cmd = [sys.executable, "-u", str(script), *(args or [])]
    log("\n" + "=" * 80)
    log(f"STAGE: {label}")
    log(f"COMMAND: {' '.join(cmd)}")
    log("=" * 80)
    start_wall = datetime.now().astimezone().isoformat()
    started = time.perf_counter()
    process = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=child_env(),
    )
    assert process.stdout is not None
    try:
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
        return_code = process.wait()
    except KeyboardInterrupt:
        log("\nINTERRUPTED: stopping the active child process...")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        raise
    finally:
        process.stdout.close()
    elapsed = time.perf_counter() - started
    status = "PASS" if return_code == 0 else ("FAIL" if required else "WARNING")
    record = {
        "stage": label, "script": str(script.relative_to(ROOT)), "command": " ".join(cmd),
        "started": start_wall, "elapsed_seconds": round(elapsed, 1),
        "exit_code": return_code, "status": status, "required": required,
    }
    STAGES.append(record)
    log(f"EXIT CODE: {return_code} | ELAPSED: {elapsed:.1f} s | STATUS: {status}")
    if return_code != 0 and required:
        write_metadata("FAIL")
        raise RuntimeError(f"Stage failed: {label}. See log: {LOG_PATH}")
    return record


def archive_existing_file(destination: Path) -> None:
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
    """Copy files recursively; same-name destination files are archived first."""
    if not source.is_dir():
        return 0
    copied = 0
    for source_file in source.rglob("*"):
        if not source_file.is_file():
            continue
        target_file = destination / source_file.relative_to(source)
        target_file.parent.mkdir(parents=True, exist_ok=True)
        if target_file.exists():
            archive_existing_file(target_file)
        shutil.copy2(source_file, target_file)
        copied += 1
    return copied


def sync_rerun_reports(stage_name: str) -> None:
    source_root = RERUN / "Reports"
    if not source_root.is_dir():
        log(f"REPORT SYNC: no Rerun report directory found after {stage_name}.")
        return
    total = 0
    for source_name, destination_name in REPORT_MAPPINGS.items():
        source = source_root / source_name
        if source.is_dir():
            copied = copy_tree_contents(source, ROOT / "Reports" / destination_name)
            total += copied
            log(f"REPORT SYNC: {source.relative_to(ROOT).as_posix()} -> Reports/{destination_name} ({copied} files)")
    log(f"REPORT SYNC COMPLETE after {stage_name}: {total} files copied.")


def sync_eda_figures() -> None:
    source = RERUN / "EDA" / "Figures_Raneem"
    destination = ROOT / "EDA" / "Figures_Raneem"
    if source.is_dir():
        copied = copy_tree_contents(source, destination)
        log(f"EDA FIGURE SYNC: {source.relative_to(ROOT).as_posix()} -> EDA/Figures_Raneem ({copied} files)")
    else:
        log("EDA FIGURE SYNC: no Rerun_Results/EDA/Figures_Raneem folder found.")


def archive_previous_rerun() -> Path | None:
    """Move an existing Rerun_Results/ to Archive/ (never deletes)."""
    if not RERUN.exists() or not any(RERUN.iterdir()):
        return None
    destination = ROOT / "Archive" / f"Rerun_Results_before_full_run_{STAMP}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(RERUN), str(destination))
    log(f"ARCHIVED previous Rerun_Results -> {destination.relative_to(ROOT).as_posix()}")
    return destination


def validate_setup() -> None:
    if sys.prefix == sys.base_prefix:
        raise RuntimeError(
            "No active virtual environment detected. Use the root .venv "
            "(run setup_windows.ps1 first, then run_pipeline_windows.ps1)."
        )
    required = [
        "validate_environment.py", "run_preprocessing_pipeline.py", "EDA/EDA_Raneem.py",
        "run_feature_engineering_pipeline.py", "run_models_pipeline.py",
        "generate_reports.py", "validate_outputs.py", "Application/export_inference_bundle.py",
    ]
    missing = [r for r in required if not (ROOT / r).is_file()]
    if missing:
        raise FileNotFoundError("Required pipeline files are missing:\n- " + "\n- ".join(missing))
    raw = ROOT / "Data" / "rowdata.csv"
    if not raw.is_file():
        raise FileNotFoundError(f"Raw dataset missing: {raw}")
    log(f"Project root: {ROOT}")
    log(f"Python executable: {sys.executable}")
    log(f"Python version: {sys.version.split()[0]} | OS: {platform.platform()}")


def write_metadata(final_status: str, extra: dict | None = None) -> None:
    meta = {
        "project": "SmartTicket-NLP",
        "run_id": STAMP,
        "finished": datetime.now().astimezone().isoformat(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "final_status": final_status,
        "stages": STAGES,
        "log": LOG_PATH.relative_to(ROOT).as_posix(),
    }
    if extra:
        meta.update(extra)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="SmartTicket-NLP unified pipeline")
    parser.add_argument("--skip-archive", action="store_true",
                        help="Do not archive an existing Rerun_Results (the run will then stop if outputs exist).")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(
        "SmartTicket-NLP Unified Pipeline\n"
        f"Started: {datetime.now().astimezone().isoformat()}\n", encoding="utf-8")
    log("SMARTTICKET-NLP | UNIFIED END-TO-END PIPELINE")
    try:
        validate_setup()
        archived = None if args.skip_archive else archive_previous_rerun()

        run_stage("0/7 - Environment validation", ROOT / "validate_environment.py")
        run_stage("1/7 - Preprocessing (7 team stages)", ROOT / "run_preprocessing_pipeline.py")
        sync_rerun_reports("Preprocessing")
        run_stage("2/7 - Exploratory Data Analysis", ROOT / "EDA" / "EDA_Raneem.py")
        sync_rerun_reports("EDA")
        sync_eda_figures()
        run_stage("3/7 - Feature Engineering (6 team stages)", ROOT / "run_feature_engineering_pipeline.py")
        sync_rerun_reports("Feature Engineering")
        run_stage("4/7 - CV splits, model training, CV comparison, final evaluation", ROOT / "run_models_pipeline.py")
        sync_rerun_reports("Model Training and Evaluation")
        run_stage("5/7 - Inference artifact export", ROOT / "Application" / "export_inference_bundle.py")
        run_stage("6/7 - Automatic report generation", ROOT / "generate_reports.py")
        run_stage("7/7 - Output validation", ROOT / "validate_outputs.py")

        write_metadata("PASS", {"previous_rerun_archived_to": str(archived.relative_to(ROOT)) if archived else None})
        log("\n" + "=" * 80)
        log("UNIFIED PIPELINE COMPLETED SUCCESSFULLY.")
        log(f"Backup of replaced reports/figures, if any: {ARCHIVE}")
        log(f"Run log: {LOG_PATH}")
        log(f"Run metadata: {META_PATH}")
        log("=" * 80)
        return 0
    except KeyboardInterrupt:
        write_metadata("INTERRUPTED")
        log("\nINTERRUPTED by user.")
        return 130
    except Exception as exc:  # noqa: BLE001
        log("\nUNIFIED PIPELINE STOPPED.")
        log(f"ERROR: {exc}")
        log(traceback.format_exc())
        write_metadata("FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
