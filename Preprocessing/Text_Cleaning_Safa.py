"""
SmartTicket-NLP | Independent validation of the final preprocessing outputs
Contributor: Hadeel

This script does NOT import Dataset_Preparation_Hadeel.py. It re-implements its
own checks on the files that script produced and never modifies any dataset.

Reads:
    Data/Processed/text_cleaning_processed.csv.gz          (Stage 3 output)
    Data/Processed/train_Hadeel_english_corrected.csv.gz
    Data/Processed/test_Hadeel_english_corrected.csv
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
import ast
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
TRAIN_STEM = ROOT / "Data" / "Processed" / "train_Hadeel_english_corrected"
ORIGINAL_TRAIN_STEM = ROOT / "Data" / "Processed" / "train_Hadeel"
TEST_STEM = ROOT / "Data" / "Processed" / "test_Hadeel_english_corrected"
ORIGINAL_TEST_STEM = ROOT / "Data" / "Processed" / "test_Hadeel"
CORRECTION_SCRIPT = ROOT / "Preprocessing" / "German_Text_Correction_Hadeel.py"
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