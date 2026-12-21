#!/usr/bin/env python3
"""SmartTicket-NLP | Environment validation (Windows / Linux / macOS).

Checks, in order: Python version, active virtual environment, pinned package versions
(read from the root requirements.txt), real imports of every compiled dependency,
the spaCy English model (loaded and executed on a sample sentence), scikit-learn
compatibility with the saved model artifacts, and presence of required project files.

A package that is *installed* but whose import fails (for example because Windows
Application Control / WDAC blocks a compiled .pyd/.dll) is reported as BLOCKED, not as
MISSING, and the exact error text is preserved as evidence. This script never tries to
bypass such a policy.

Exit code 0 = no FAIL; 1 = at least one FAIL. WARN does not change the exit code.
Usage:  python validate_environment.py [--no-write]
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import platform
import re
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUPPORTED = (3, 13)          # tested interpreter family
MINIMUM = (3, 11)
RESULTS: list[dict] = []

BLOCK_MARKERS = ("application control", "blocked this file", "dll load failed", "winerror 4551")


def add(name: str, status: str, detail: str = "") -> None:
    RESULTS.append({"check": name, "status": status, "detail": detail})
    print(f"[{status:<4}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def read_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([0-9][^\s;]*)", line)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*@\s*\S+?-(\d+\.\d+\.\d+)-py3", line)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    return pins


def classify_import_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if any(marker in text.lower() for marker in BLOCK_MARKERS):
        return "BLOCKED"
    return "FAIL"


def check_python() -> None:
    v = sys.version_info[:2]
    if v < MINIMUM:
        add("Python version", "FAIL", f"{sys.version.split()[0]} < {MINIMUM[0]}.{MINIMUM[1]} (not supported)")
    elif v == SUPPORTED:
        add("Python version", "PASS", f"{sys.version.split()[0]} (tested family 3.13)")
    else:
        add("Python version", "WARN", f"{sys.version.split()[0]}; the pinned stack was validated on 3.13.x only")
    add("Platform", "PASS", platform.platform())


def check_venv() -> None:
    if sys.prefix == sys.base_prefix:
        add("Virtual environment", "FAIL", "no virtual environment is active; use the root .venv")
        return
    prefix = Path(sys.prefix).resolve()
    expected = (ROOT / ".venv").resolve()
    if prefix == expected:
        add("Virtual environment", "PASS", f"root .venv active ({prefix})")
    else:
        add("Virtual environment", "WARN", f"active venv is {prefix}, expected {expected}")


def check_packages(pins: dict[str, str]) -> None:
    for name, wanted in pins.items():
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            add(f"Package {name}", "FAIL", f"not installed (requires {wanted})")
            continue
        if have == wanted:
            add(f"Package {name}", "PASS", have)
        else:
            add(f"Package {name}", "WARN", f"installed {have}, pinned {wanted}")


IMPORTS = [
    ("numpy", "numpy"), ("pandas", "pandas"), ("scipy.sparse", "scipy"), ("sklearn", "scikit-learn"),
    ("joblib", "joblib"), ("matplotlib", "matplotlib"), ("lingua", "lingua-language-detector"),
    ("tabulate", "tabulate"), ("spacy", "spacy"), ("spacy.pipeline._parser_internals.arc_eager", "spacy"),
    ("streamlit", "streamlit (application only)"),
]


def check_imports() -> None:
    warnings.simplefilter("ignore")
    for module, label in IMPORTS:
        try:
            importlib.import_module(module)
            add(f"Import {module}", "PASS")
        except Exception as exc:  # noqa: BLE001
            status = classify_import_error(exc)
            if module == "streamlit" and status == "FAIL":
                status = "WARN"      # pipeline does not need Streamlit
            detail = f"{type(exc).__name__}: {exc}"
            if status == "BLOCKED":
                detail += (" | Installed but blocked by a Windows Application Control policy. "
                           "Do not bypass it; see WINDOWS_SETUP.md section 'Application Control'.")
            add(f"Import {module} ({label})", "FAIL" if status == "BLOCKED" else status, detail)


def check_spacy_model(pins: dict[str, str]) -> None:
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        doc = nlp("The customer cannot log in to the billing portal.")
        lemmas = [t.lemma_ for t in doc]
        meta_ver = nlp.meta.get("version")
        ok = len(lemmas) > 0 and "customer" in lemmas
        add("spaCy model en_core_web_sm", "PASS" if ok else "FAIL",
            f"version {meta_ver}; sample lemmas={lemmas}")
        if pins.get("en-core-web-sm") and meta_ver != pins["en-core-web-sm"]:
            add("spaCy model version pin", "WARN", f"{meta_ver} != {pins['en-core-web-sm']}")
    except Exception as exc:  # noqa: BLE001
        add("spaCy model en_core_web_sm", "FAIL", f"{type(exc).__name__}: {exc}")


def check_artifacts() -> None:
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning
    import sklearn
    required = [
        "Data/rowdata.csv", "Data/Processed/train_Hadeel_english_corrected.csv.gz",
        "Data/Processed/test_Hadeel_model_ready.csv", "Models/Shared/queue_cv_splits.npz",
        "Evaluation/evaluation_manifest.json", "requirements.txt",
        "Models/Model_One/artifacts/best_queue_logistic_regression.joblib",
        "Models/Model_One/artifacts/best_priority_logistic_regression.joblib",
        "Models/Model_Two/best_queue_linear_svc.joblib", "Models/Model_Two/best_priority_linear_svc.joblib",
        "Models/Model_Three/models/best_queue_multinomial_nb.joblib",
        "Models/Model_Three/models/best_priority_multinomial_nb.joblib",
        "Models/Random_Forest/best_queue_model.joblib", "Models/Random_Forest/best_priority_model.joblib",
    ]
    missing = [r for r in required if not (ROOT / r).is_file()]
    add("Project artifacts present", "FAIL" if missing else "PASS",
        ("missing: " + ", ".join(missing)) if missing else f"{len(required)} required files found")
    # scikit-learn compatibility: load one saved model and watch for version warnings
    probe = ROOT / "Models/Model_Two/best_queue_linear_svc.joblib"
    if probe.is_file():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                joblib.load(probe)
                mism = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
                add("scikit-learn artifact compatibility", "WARN" if mism else "PASS",
                    f"scikit-learn {sklearn.__version__}; " + ("version mismatch warning raised" if mism else "no version warnings"))
            except Exception as exc:  # noqa: BLE001
                add("scikit-learn artifact compatibility", "FAIL", f"{type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-write", action="store_true", help="do not write the JSON evidence file")
    args = parser.parse_args()
    print("SmartTicket-NLP | environment validation")
    try:
        pins = read_pins()
        check_python()
        check_venv()
        check_packages(pins)
        check_imports()
        check_spacy_model(pins)
        check_artifacts()
    except Exception as exc:  # noqa: BLE001
        add("validate_environment internal error", "FAIL", traceback.format_exc())
    counts = {s: sum(r["status"] == s for r in RESULTS) for s in ("PASS", "WARN", "FAIL")}
    overall = "FAIL" if counts["FAIL"] else ("WARN" if counts["WARN"] else "PASS")
    print(f"\nSUMMARY: {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL -> {overall}")
    if not args.no_write:
        out = ROOT / "Reports" / "Execution_Logs"
        out.mkdir(parents=True, exist_ok=True)
        (out / "environment_validation.json").write_text(json.dumps({
            "generated": datetime.now().astimezone().isoformat(), "python": sys.version,
            "executable": sys.executable, "platform": platform.platform(),
            "overall": overall, "counts": counts, "checks": RESULTS}, indent=2), encoding="utf-8")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
