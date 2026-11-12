"""
SmartTicket-NLP | Independent validation of the final preprocessing outputs
Contributor: Hadeel

This script does NOT import Dataset_Preparation_Hadeel.py. It re-implements its
own checks on the files that script produced and never modifies any dataset.

Reads:
    Data/Processed/text_cleaning_processed.csv.gz          (Stage 3 output)
    Data/Processed/train_Hadeel.csv  or  train_Hadeel.csv.gz
    Data/Processed/test_Hadeel.csv   or  test_Hadeel.csv.gz
    Reports/Dataset_Preparation_Hadeel.md                  (for the reproducibility manifest)

Writes:
    Reports/Validate_Preprocessing_Hadeel.md

Every check returns PASS, FAIL or WARNING. Any FAIL gives exit code 1.

Run (from any working directory):
    python Preprocessing/Validate_Preprocessing_Hadeel.py
"""

from pathlib import Path
from collections import Counter
import gzip
import hashlib
import importlib.metadata as importlib_metadata
import json
import platform
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
STAGE3 = ROOT / "Data" / "Processed" / "text_cleaning_processed.csv.gz"
TRAIN_STEM = ROOT / "Data" / "Processed" / "train_Hadeel"
TEST_STEM = ROOT / "Data" / "Processed" / "test_Hadeel"
STAGE4_REPORT = ROOT / "Reports" / "Dataset_Preparation_Hadeel.md"
OUT_REPORT = ROOT / "Reports" / "Validate_Preprocessing_Hadeel.md"
OLD_VALIDATION = [ROOT / "Data" / "Processed" / "validation_Hadeel.csv",
                  ROOT / "Data" / "Processed" / "validation_Hadeel.csv.gz"]

SIZE_LIMIT_BYTES = 25 * 1024 * 1024
ID = "source_row_id"
TARGETS = ("queue", "priority")
NLP_COLS = ("tokens", "lemmatized_text", "processed_text")
GROUP_COLS = ("group_id", "label_conflict_group")
TEXT_COLS = ("cleaned_subject", "cleaned_body", "cleaned_text") + NLP_COLS
EXPECTED_QUEUES = {"Technical Support", "Product Support", "Customer Service", "IT Support",
                   "Billing and Payments", "Returns and Exchanges", "Service Outages and Maintenance",
                   "Sales and Pre-Sales", "Human Resources", "General Inquiry"}
EXPECTED_PRIORITIES = {"low", "medium", "high"}
SPLIT_TARGETS = {"train": 0.80, "test": 0.20}
SPLIT_TOLERANCE = 0.01
DIST_WARN_PP, DIST_FAIL_PP = 1.0, 3.0
MAX_GROUP_FRACTION = 0.05
SMALL_TEST_CELL = 10
SIM_THRESHOLDS = (0.60, 0.70, 0.80, 0.90, 0.95)
HIGH_SIM_SHARE_WARN = 0.01     # warn if > 1% of test rows reach 0.90 under an independent measure

# Independent list of words that must never be lost (own definition, not imported).
CORE_PROTECTED = {
    "no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor", "without", "cannot",
    "please", "can", "could", "would", "should", "must", "will", "may", "might", "need", "want",
    "now", "already", "still", "yet", "again", "always", "immediately", "soon", "anymore",
    "serious", "urgent", "critical", "unable", "error", "fail",
    "call", "show", "name", "use", "used", "using",
}
PLACEHOLDERS = ("<email>", "<name>", "<tel_num>", "<acc_num>")
PLACEHOLDER_RE = re.compile(r"<[a-z_]+>")

# Independent similarity measures (different columns/settings from the grouping measures).
INDEPENDENT_MEASURES = {
    "V1 word unigrams, cleaned_text": ("cleaned_text", dict(sublinear_tf=True)),
    "V2 word 1-2-grams, cleaned_body": ("cleaned_body", dict(ngram_range=(1, 2), sublinear_tf=True)),
    "V3 char 3-5-grams, cleaned_body": ("cleaned_body", dict(analyzer="char_wb", ngram_range=(3, 5),
                                                             sublinear_tf=True, min_df=2)),
    "V4 word unigrams, processed_text": ("processed_text", dict(sublinear_tf=True)),
}

PASS, FAIL, WARNING = "PASS", "FAIL", "WARNING"
CHECKS = []


def check(name, passed, detail="", critical=True):
    status = PASS if bool(passed) else (FAIL if critical else WARNING)
    CHECKS.append({"name": name, "status": status, "detail": str(detail)})
    return status == PASS


def read_dataset(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, low_memory=False)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path):
    try:
        return Path(path).relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def find_dataset(stem):
    plain, packed = stem.with_name(stem.name + ".csv"), stem.with_name(stem.name + ".csv.gz")
    present = [p for p in (plain, packed) if p.exists()]
    return present


def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def md_table(frame):
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "|".join("---" for _ in frame.columns) + "|"]
    for _, row in frame.astype(object).iterrows():
        lines.append("| " + " | ".join(str(row[c]).replace("|", "/") for c in frame.columns) + " |")
    return "\n".join(lines)


def package_versions():
    out = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "spacy", "en_core_web_sm"):
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def load_manifest():
    if not STAGE4_REPORT.exists():
        return None
    text = STAGE4_REPORT.read_text(encoding="utf-8")
    section = text.split("## 17.", 1)
    if len(section) < 2:
        return None
    match = re.search(r"```json\s*(\{.*?\})\s*```", section[1], flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except ValueError:
        return None


def max_similarity(train_text, test_text, kwargs, chunk=500):
    """Highest TF-IDF cosine of every test row to any train row (vocabulary fitted on train+test for diagnosis only)."""
    vectorizer = TfidfVectorizer(**kwargs).fit(pd.concat([train_text, test_text]))
    train_m, test_m = vectorizer.transform(train_text).tocsr(), vectorizer.transform(test_text).tocsr()
    transposed = train_m.T.tocsc()
    best = np.zeros(test_m.shape[0])
    for start in range(0, test_m.shape[0], chunk):
        block = (test_m[start:start + chunk] @ transposed).tocsr()
        best[start:start + chunk] = block.max(axis=1).toarray().ravel()
    return best


def main():
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    similarity_rows, dist_tables, cell_table = [], {}, None
    hashes_before = {}

    # ---------------- A. files exist and can be read ----------------
    check("Stage 3 input file exists (exact name text_cleaning_processed.csv.gz)", STAGE3.exists(), rel(STAGE3))
    found = {}
    for name, stem in (("train", TRAIN_STEM), ("test", TEST_STEM)):
        present = find_dataset(stem)
        check(f"{name}: exactly one dataset file exists (.csv or .csv.gz)", len(present) == 1,
              ", ".join(rel(p) for p in present) or "no file found")
        if len(present) == 1:
            found[name] = present[0]
            hashes_before[name] = sha256_of(present[0])
    check("No validation dataset file exists", not [p for p in OLD_VALIDATION if p.exists()],
          ", ".join(rel(p) for p in OLD_VALIDATION if p.exists()) or "none")
    check("Stage 4 report exists", STAGE4_REPORT.exists(), rel(STAGE4_REPORT))

    if not STAGE3.exists() or set(found) != {"train", "test"}:
        return finish(started, similarity_rows, dist_tables, cell_table, None)

    stage3 = read_dataset(STAGE3)
    data = {}
    for name, path in found.items():
        try:
            data[name] = read_dataset(path)
            check(f"{name}: file can be read with pandas", True, f"{len(data[name]):,} rows, {data[name].shape[1]} columns")
        except Exception as exc:  # noqa: BLE001
            check(f"{name}: file can be read with pandas", False, exc)
    if set(data) != {"train", "test"}:
        return finish(started, similarity_rows, dist_tables, cell_table, None)
    train, test = data["train"], data["test"]
    both = pd.concat([train, test], ignore_index=True)

    # ---------------- B. dataset integrity ----------------
    expected_cols = list(stage3.columns) + list(NLP_COLS) + list(GROUP_COLS)
    for name, frame in data.items():
        check(f"{name}: schema = Stage 3 columns + tokens, lemmatized_text, processed_text, group_id, label_conflict_group",
              list(frame.columns) == expected_cols, f"{frame.shape[1]} columns")
    check("Train and test have identical schemas", list(train.columns) == list(test.columns), "")
    check("Record counts: train + test = Stage 3 rows", len(train) + len(test) == len(stage3),
          f"{len(train):,} + {len(test):,} vs {len(stage3):,}")
    check("source_row_id unique within train", train[ID].is_unique, "")
    check("source_row_id unique within test", test[ID].is_unique, "")
    shared_ids = set(train[ID]) & set(test[ID])
    check("Train and test share no source_row_id", not shared_ids, f"{len(shared_ids)} shared")
    check("All Stage 3 records accounted for", set(both[ID]) == set(stage3[ID]) and len(both) == len(stage3), "")
    s3 = stage3.set_index(ID).sort_index()
    bt = both.set_index(ID).sort_index()
    same_original = all(bt[c].astype(str).equals(s3[c].astype(str)) for c in s3.columns)
    check("All original Stage 3 columns unchanged (values compared by source_row_id)", same_original, "")
    check("Labels unchanged (queue, priority)", all(bt[c].astype(str).equals(s3[c].astype(str)) for c in TARGETS), "")
    for name, frame in data.items():
        non_str = sum(int(frame[c].map(lambda v: not isinstance(v, str)).sum()) for c in TEXT_COLS)
        check(f"{name}: no NaN or non-text values in text columns after loading", non_str == 0, f"{non_str} bad values")
        check(f"{name}: queue values valid", frame["queue"].isin(EXPECTED_QUEUES).all(),
              str(sorted(set(frame["queue"]) - EXPECTED_QUEUES)) or "")
        check(f"{name}: priority values valid", frame["priority"].isin(EXPECTED_PRIORITIES).all(),
              str(sorted(set(frame["priority"]) - EXPECTED_PRIORITIES)) or "")
    empty_before = int((stage3["cleaned_subject"] == "").sum())
    empty_after = int((both["cleaned_subject"] == "").sum())
    check("Empty subjects stay empty strings (same count as Stage 3)", empty_before == empty_after,
          f"{empty_after:,} vs {empty_before:,}")
    check("cleaned_text never empty", not (both["cleaned_text"].str.strip() == "").any(), "")

    # ---------------- C. NLP quality ----------------
    for name, frame in data.items():
        p = lambda t: f"{name}: {t}"
        empty = int((frame["processed_text"].str.strip() == "").sum())
        check(p("processed_text is never empty"), empty == 0, f"{empty} empty rows", critical=False)

        def parse(v):
            try:
                x = json.loads(v)
                return x if isinstance(x, list) and all(isinstance(t, str) and t.strip() for t in x) and x else None
            except ValueError:
                return None

        parsed = frame["tokens"].map(parse)
        check(p("tokens: valid non-empty JSON arrays of non-blank strings"), parsed.map(lambda v: v is not None).all(), "")
        lens_ok = (frame["lemmatized_text"].str.split().str.len() == parsed.map(lambda v: len(v or []))).all()
        check(p("lemmatized_text token count equals tokens count"), bool(lens_ok), "")
        spaces_ok = all((frame[c] == frame[c].str.replace(r"\s+", " ", regex=True).str.strip()).all()
                        for c in ("lemmatized_text", "processed_text"))
        check(p("lemmatized_text/processed_text use single spaces"), bool(spaces_ok), "")
        expected, found_c = Counter(), Counter()
        serious_in, serious_out = 0, 0
        for tok_json, lem_text, proc in zip(frame["tokens"], frame["lemmatized_text"], frame["processed_text"]):
            toks, lems = json.loads(tok_json), lem_text.split()
            for tok, lem in zip(toks, lems):
                low = tok.lower()
                if PLACEHOLDER_RE.fullmatch(low) or not any(ch.isalnum() for ch in low):
                    continue
                if lem in CORE_PROTECTED:
                    expected[lem] += 1
                elif low in CORE_PROTECTED:
                    expected[low] += 1
                if low == "serious":
                    serious_in += 1
            words = proc.split()
            found_c.update(w for w in words if w in CORE_PROTECTED)
            serious_out += words.count("serious")
        diff = {w: (expected[w], found_c[w]) for w in set(expected) | set(found_c) if expected[w] != found_c[w]}
        check(p("protected words kept with exact counts (negation, modality, urgency, domain terms)"), not diff,
              f"{sum(expected.values()):,} tokens checked; mismatches: {diff}" if diff
              else f"{sum(expected.values()):,} tokens checked, no mismatch")
        neg = ("no", "not", "never", "none", "nobody", "nothing", "without", "nor", "cannot")
        neg_lost = {w: (expected[w], found_c[w]) for w in neg if expected[w] != found_c[w]}
        check(p("negation words preserved"), not neg_lost,
              f"{sum(expected[w] for w in neg):,} negation tokens" if not neg_lost else str(neg_lost))
        check(p("urgency word 'serious' preserved"), serious_in == serious_out,
              f"{serious_in} in tokens, {serious_out} in processed_text")
        ph_bad = {}
        for ph in PLACEHOLDERS:
            a = int(frame["cleaned_text"].str.count(re.escape(ph)).sum())
            b = int(frame["processed_text"].str.count(re.escape(ph)).sum())
            if a != b:
                ph_bad[ph] = (a, b)
        check(p("anonymisation placeholders preserved"), not ph_bad, str(ph_bad) if ph_bad else "all counts equal")

    # ---------------- D. split and distributions ----------------
    for name, frame in data.items():
        frac = len(frame) / len(stage3)
        check(f"{name} share close to {SPLIT_TARGETS[name]:.0%}", abs(frac - SPLIT_TARGETS[name]) <= SPLIT_TOLERANCE,
              f"{len(frame):,} rows = {frac:.2%}")
    for column in TARGETS:
        tr = train[column].value_counts(normalize=True)
        te = test[column].value_counts(normalize=True)
        table = pd.DataFrame({"train %": tr * 100, "test %": te * 100}).fillna(0)
        table["gap (pp)"] = (table["train %"] - table["test %"]).abs()
        dist_tables[column] = table.round(2).reset_index().rename(columns={"index": column})
        gap = table["gap (pp)"].max()
        check(f"{column}: train/test class-share gap <= {DIST_WARN_PP} pp", gap <= DIST_WARN_PP, f"max gap {gap:.2f} pp",
              critical=False)
        check(f"{column}: train/test class-share gap <= {DIST_FAIL_PP} pp (critical)", gap <= DIST_FAIL_PP, f"max gap {gap:.2f} pp")
        missing = sorted(set(both[column]) - set(test[column]))
        check(f"test: every {column} class present", not missing, str(missing) if missing else "all classes present")
    joint_all = set(zip(both["queue"], both["priority"]))
    for name, frame in data.items():
        missing = joint_all - set(zip(frame["queue"], frame["priority"]))
        check(f"{name}: every queue x priority combination present", not missing, f"{len(missing)} missing", critical=False)
    cells = pd.DataFrame({"train": train.groupby(["queue", "priority"]).size(),
                          "test": test.groupby(["queue", "priority"]).size()}).fillna(0).astype(int)
    cell_table = cells.reset_index()
    check(f"smallest test queue x priority cell >= {SMALL_TEST_CELL}", int(cells["test"].min()) >= SMALL_TEST_CELL,
          f"smallest test cell = {int(cells['test'].min())} rows (per-cell metrics will be unstable)", critical=False)

    # ---------------- E. duplicate and group overlap ----------------
    for col in ("cleaned_text", "cleaned_body"):
        shared = set(train[col].map(norm)) & set(test[col].map(norm))
        check(f"No exact duplicate {col} across train/test", not shared, f"{len(shared)} shared")
    shared_groups = set(train["group_id"]) & set(test["group_id"])
    check("No group_id appears in both train and test", not shared_groups, f"{len(shared_groups)} shared groups")
    check("group_id is a stable id: it equals the smallest source_row_id of its group",
          bool((both.groupby("group_id")[ID].transform("min") == both["group_id"]).all()), "")
    gsize = both["group_id"].value_counts()
    check(f"Largest group <= {MAX_GROUP_FRACTION:.0%} of all rows", gsize.iloc[0] <= MAX_GROUP_FRACTION * len(both),
          f"largest group {int(gsize.iloc[0])} rows; {len(gsize):,} groups", critical=False)
    nun = both.groupby("group_id")[list(TARGETS)].nunique()
    conflict_ids = set(nun[(nun["queue"] > 1) | (nun["priority"] > 1)].index)
    flag_ok = set(both.loc[both["label_conflict_group"].astype(str) == "True", "group_id"]) == conflict_ids
    check("label_conflict_group flag is consistent with the labels in each group", flag_ok,
          f"{len(conflict_ids):,} groups with different labels")
    cross = [g for g in shared_groups if g in conflict_ids]
    check("Conflicting-label groups are not split across train/test", not cross, f"{len(cross)} split groups")

    # ---------------- F. independent near-duplicate similarity ----------------
    print("Computing independent similarity measures ...", flush=True)
    for name, (column, kwargs) in INDEPENDENT_MEASURES.items():
        best = max_similarity(train[column], test[column], kwargs)
        row = {"Measure": name}
        for t in SIM_THRESHOLDS:
            k = int((best >= t).sum())
            row[f">= {t:.2f}"] = f"{k:,} ({k / len(test) * 100:.2f}%)"
        row["Max"] = f"{best.max():.3f}"
        similarity_rows.append(row)
        share90 = float((best >= 0.90).mean())
        check(f"Residual similarity {name}: share of test rows >= 0.90 is <= {HIGH_SIM_SHARE_WARN:.0%}",
              share90 <= HIGH_SIM_SHARE_WARN, f"{int((best >= 0.90).sum())} rows ({share90:.2%}); max {best.max():.3f}",
              critical=False)
        check(f"Residual similarity {name}: no test row >= 0.95", int((best >= 0.95).sum()) == 0,
              f"{int((best >= 0.95).sum())} rows", critical=False)

    # ---------------- G. reproducibility ----------------
    manifest = load_manifest()
    check("Reproducibility manifest found in Reports/Dataset_Preparation_Hadeel.md", manifest is not None, "")
    if manifest:
        check("Manifest records random seed, folds and grouping configuration",
              all(k in manifest for k in ("random_state", "n_folds", "test_fold", "grouping_spec")),
              f"seed={manifest.get('random_state')}, folds={manifest.get('n_folds')}, test_fold={manifest.get('test_fold')}")
        if "n_folds" in manifest:
            expected_frac = 1 / manifest["n_folds"]
            check("Test share matches the recorded split configuration (1 / n_folds)",
                  abs(len(test) / len(stage3) - expected_frac) <= SPLIT_TOLERANCE, f"expected about {expected_frac:.2%}")
        check("Manifest records Python and package versions", bool(manifest.get("python")) and bool(manifest.get("packages")), "")
        check("Input SHA-256 in manifest matches the Stage 3 file", manifest.get("input", {}).get("sha256") == sha256_of(STAGE3), "")
        for name, path in found.items():
            rec = manifest.get("outputs", {}).get(name, {})
            check(f"{name}: filename in manifest matches the file on disk", rec.get("file") == rel(path), f"{rec.get('file')} vs {rel(path)}")
            check(f"{name}: SHA-256 in manifest matches the file on disk", rec.get("sha256") == hashes_before[name], "")
            check(f"{name}: row count in manifest matches", rec.get("rows") == len(data[name]), f"{rec.get('rows')} vs {len(data[name])}")
        current = package_versions()
        differ = {k: (v, current.get(k)) for k, v in manifest.get("packages", {}).items()
                  if k in current and current[k] != v}
        check("Installed package versions equal those recorded when the datasets were built", not differ,
              str(differ) if differ else "identical", critical=False)
    for name, path in found.items():
        if path.suffix == ".csv":
            size = path.stat().st_size
            ok = size <= SIZE_LIMIT_BYTES
            detail = f"plain .csv is {size / 1048576:.2f} MiB"
        else:
            with gzip.open(path, "rb") as handle:
                size = sum(len(block) for block in iter(lambda: handle.read(1 << 20), b""))
            ok = size > SIZE_LIMIT_BYTES
            detail = f".csv.gz expands to {size / 1048576:.2f} MiB"
        check(f"{name}: file format follows the 25 MiB rule", ok, detail)
    unchanged = all(sha256_of(p) == hashes_before[n] for n, p in found.items())
    check("Validation did not modify the datasets (hashes identical before and after)", unchanged, "")
    return finish(started, similarity_rows, dist_tables, cell_table, manifest)


def finish(started, similarity_rows, dist_tables, cell_table, manifest):
    counts = {s: sum(1 for c in CHECKS if c["status"] == s) for s in (PASS, WARNING, FAIL)}
    rows = ["| Check | Result | Detail |", "|---|---|---|"]
    for c in CHECKS:
        rows.append(f"| {c['name']} | {c['status']} | {c['detail'].replace('|', '/')} |")
    parts = [f"""# Independent Preprocessing Validation Report

*Generated automatically by `Preprocessing/Validate_Preprocessing_Hadeel.py` on {started}. The script reads the final files, never changes them, and does not import the Stage 4 script.*

## 1. Summary

**{counts[PASS]} PASS, {counts[WARNING]} WARNING, {counts[FAIL]} FAIL.** Overall: **{'FAILED' if counts[FAIL] else ('PASSED WITH WARNINGS' if counts[WARNING] else 'PASSED')}**.

A FAIL stops the phase (exit code 1). A WARNING is a documented limitation, not a proof of error.

## 2. All Checks

{chr(10).join(rows)}
"""]
    if similarity_rows:
        parts.append("## 3. Residual Near-Duplicate Similarity (independent measures)\n\n"
                     "Each test row is compared with every train row; the table counts test rows whose most similar "
                     "train row reaches each threshold. These measures differ from the ones used to build the groups. "
                     "Zero similarity is neither expected nor claimed: tickets in this dataset follow templates.\n\n"
                     + md_table(pd.DataFrame(similarity_rows)) + "\n")
    if dist_tables:
        for column, table in dist_tables.items():
            parts.append(f"## Train/Test {column} distribution\n\n{md_table(table)}\n")
    if cell_table is not None:
        parts.append("## Queue x Priority counts per split\n\n" + md_table(cell_table) + "\n")
    parts.append(f"""## Environment

- Python {platform.python_version()} on {platform.platform()}
- Packages: {json.dumps(package_versions())}
""")
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(parts), encoding="utf-8")
    print(f"PASS={counts[PASS]} WARNING={counts[WARNING]} FAIL={counts[FAIL]}")
    print(f"Report: {rel(OUT_REPORT)}")
    return 1 if counts[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
