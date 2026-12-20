"""
SmartTicket-NLP | Targeted German-to-English text correction
Contributor: Hadeel

Purpose
    Translate meaningful German expressions that survived the language filter
    inside the final train/test datasets, then re-synchronise the derived text
    columns of the AFFECTED tickets only. No new preprocessing convention is
    introduced: the original project functions are loaded from their own files
    and called, never copied.

Inputs (never modified)
    Data/Processed/train_Hadeel.csv.gz
    Data/Processed/test_Hadeel.csv

Outputs
    Data/Processed/train_Hadeel_english_corrected.csv.gz
    Data/Processed/test_Hadeel_english_corrected.csv
    Reports/Preprocessing/German_Text_Correction_Hadeel.md

Run (from the project root; spaCy + en_core_web_sm are required, exactly as for
Dataset_Preparation_Hadeel.py):
    python Preprocessing/German_Text_Correction_Hadeel.py

Extra modes
    --preview         Apply the corrections, recompute cleaned_* columns and run
                      every check that does not need spaCy. Writes NOTHING.
    --print-mapping   Generate the current CORRECTIONS mapping from the TERMS
                      table and the current inputs (development aid).
    --restore-pinned-lemmas
                      spaCy-free repair of an EXISTING corrected output: restores the
                      lemma `data` where a spaCy setup produced `datum`, touching only
                      token positions of pinned words (see LEMMA_PINS), validates the
                      result and appends the analysis to the report. Checks that need
                      spaCy or the project modules are reported as NOT RUN, so this mode
                      can never end with an overall PASSED.

How the derived columns are synchronised (only for tickets whose subject/body
changed; every other row keeps its stored values byte for byte)
    subject/body                         -> corrected text (this script)
    cleaned_subject / cleaned_body       -> Text_Cleaning_Safa.clean_text
    cleaned_text                         -> (cleaned_subject + " " + cleaned_body).strip()
    tokens / lemmatized_text /
    processed_text                       -> Dataset_Preparation_Hadeel.apply_nlp on cleaned_text
    everything else (labels, ids, groups, language metadata, tags, answer ...) is untouched.

Safety guard (critical): before anything is recomputed or written, NLP_GUARD_SAMPLE
UNCHANGED rows are re-processed with the installed spaCy and compared with their stored
tokens / lemmatized_text / processed_text. If they differ, the installed spaCy/model is not
the one used to build the datasets: the differing columns and (token, stored lemma, new
lemma) pairs are reported, the check FAILS and no dataset is written, instead of mixing two
lemmatiser behaviours in one file. It is not a warning and must not be turned into one.

Lemma pins: the English word `data` must stay `data`. The first datasets contain
`data` -> `data` in every occurrence, while some spaCy setups lemmatise it to `datum`.
LEMMA_PINS is installed inside the pipeline (after the lemmatiser), so train and test,
corrected and uncorrected tickets are treated alike, and row_consistency() fails the run if
a pinned word ever carries another lemma.

Out of scope: TF-IDF, features, modelling, re-splitting, re-grouping, EDA.
"""

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import platform
import re
import sys
import time

import pandas as pd

# ==================================================
# 1. PATHS AND CONSTANTS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "Rerun_Results" / "Data" / "Processed"

def resolve_dataset(stem):
    candidates = [
        PROCESSED / f"{stem}.csv",
        PROCESSED / f"{stem}.csv.gz",
    ]

    existing = [path for path in candidates if path.is_file()]

    if len(existing) == 0:
        raise FileNotFoundError(
            f"No CSV or CSV.GZ file found for {stem}"
        )

    if len(existing) > 1:
        raise RuntimeError(
            f"Both CSV and CSV.GZ exist for {stem}: {existing}"
        )

    return existing[0]


TRAIN_IN = resolve_dataset("train_Hadeel")
TEST_IN = resolve_dataset("test_Hadeel")
TRAIN_OUT = PROCESSED / "train_Hadeel_english_corrected.csv.gz"
TEST_OUT = PROCESSED / "test_Hadeel_english_corrected.csv"
REPORT = ROOT / "Rerun_Results" / "Reports" /"Preprocessing"/ "German_Text_Correction_Hadeel.md"

CLEANING_SCRIPT = ROOT / "Preprocessing" / "Text_Cleaning_Safa.py"
PREPARATION_SCRIPT = ROOT / "Preprocessing" / "Dataset_Preparation_Hadeel.py"
VALIDATION_SCRIPT = ROOT / "Preprocessing" / "Validate_Preprocessing_Hadeel.py"

EXPECTED_ROWS = {"train": 15497, "test": 3874}
EXPECTED_COLUMNS = [
    "subject", "body", "answer", "type", "queue", "priority", "language", "version",
    "tag_1", "tag_2", "tag_3", "tag_4", "tag_5", "tag_6", "tag_7", "tag_8",
    "source_row_id", "predicted_language", "detection_confidence", "english_confidence",
    "language_filter_category", "filter_reason", "detection_evidence",
    "cleaned_subject", "cleaned_body", "cleaned_text",
    "tokens", "lemmatized_text", "processed_text", "group_id", "label_conflict_group",
]
ID = "source_row_id"
TARGETS = ("queue", "priority")
GROUP_COLUMNS = ("group_id", "label_conflict_group")
EDITABLE_TEXT = ("subject", "body")
DERIVED = ("cleaned_subject", "cleaned_body", "cleaned_text", "tokens", "lemmatized_text", "processed_text")
MAY_CHANGE = set(EDITABLE_TEXT) | set(DERIVED)
SPLIT_TAG = {"train": "tr", "test": "te"}
MENTIONED_MIXED_LANGUAGE_IDS = {("train", 7870), ("test", 15751), ("test", 28281)}

NLP_GUARD_SAMPLE = 1000
SIZE_LIMIT_BYTES = 25 * 1024 * 1024
NEAR_DUP_JACCARD = 0.90
PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "spacy", "en_core_web_sm")

# --- Lemma pins -----------------------------------------------------------------------------
# The datasets that were built first contain `data` -> lemma `data` in 16,357 of 16,357
# occurrences. spaCy's rule lemmatiser can map the plural-tagged token `data` to `datum`; the
# environment used for the first correction run did so for most occurrences. English
# `data` is used as a mass noun in these tickets, so the project convention is: it stays `data`.
# The pin is applied INSIDE the pipeline (see install_lemma_pins), after the lemmatiser, so
# every future run, train or test, German-corrected or not, gets the same behaviour.
# A pin is only legitimate if it reproduces what the original datasets already contain.
LEMMA_PINS = {"data": "data"}
LEMMA_PIN_COMPONENT = "smartticket_lemma_pins"

# Environment that built the ORIGINAL datasets (spaCy, model, ...). It was not recorded in any file
# available when this revision was written. Fill it from the Environment section of the
# Dataset_Preparation report, e.g. {"spacy": "3.7.5", "model": "en_core_web_sm 3.7.1"}.
# When set, any mismatch is a FAIL; when empty, the guard below is the only equivalence evidence.
REFERENCE_ENV = {}

# ==================================================
# 2. REVIEWED CORRECTION TERMS
#    surface form -> (English, category, confidence, note)
#
#    * A replacement that starts with a capital letter is used verbatim in the
#      body (and title-cased in subjects). A lower-case replacement is
#      capitalised only at a sentence start (body) or title-cased (subject).
#    * category "phrase" is always used verbatim.
#    * Matching is exact and whole-token (see term_pattern): "Maus" never
#      matches inside "Gaming-Maus", "WLAN" never matches inside "WLAN-Router".
#    * This table was derived from a scan of the two datasets. The earlier
#      inspection report (Pasted markdown(4).md) was NOT available when it was
#      written, so every entry should be reviewed against that report.
# ==================================================

TERMS = {
    # ---- full German phrases / sentences ----
    "Probleme bei der Skalierung": ("Problems with scaling", "phrase", "high", "task example"),
    "Probleme bei der Video-Konferenz-Integration": (
        "Problems with video conference integration", "phrase", "high", "task example"),
    "Video-Konferenzen": ("video conferences", "phrase-part", "high", "task example"),
    "Die SaaS-Plattform": ("The SaaS platform", "phrase", "high", "German article + noun"),
    "Information über Datensicherheitswarnung": (
        "Information about data security warning", "phrase", "high", "mixed-language ticket"),
    "Geachte Kundensupport, ein potenzieller Datensicherheitswarnung wurde im Gesundheits-IT-System "
    "festgestellt, was die Sicherheit medizinischer Patientendaten gefährdet.": (
        "Dear Customer Support, a potential data security warning was detected in the healthcare IT "
        "system, which endangers the security of medical patient data.",
        "phrase", "high", "mixed-language ticket (German/Dutch-style greeting)"),

    # ---- smart-device categories ----
    "Smart-Türklingel": ("Smart doorbell", "device", "high", "task example"),
    "Smart-Wassermelder": ("Smart water detector", "device", "high", "Wassermelder = water detector"),
    "Smart-Steckdose": ("Smart socket", "device", "high", "Steckdose = socket/outlet"),
    "Smart Steckdose": ("Smart socket", "device", "high", "Steckdose = socket/outlet"),
    "Smart-Licht": ("Smart light", "device", "high", "Licht = light"),
    "Smart Licht": ("Smart light", "device", "high", "Licht = light"),
    "Smart-Roboter-Mopp": ("Smart robot mop", "device", "high", ""),
    "Smart Roboter Mopp": ("Smart robot mop", "device", "high", ""),
    "Smart-Küchengeräte": ("Smart kitchen appliances", "device", "high", ""),
    "Smart-Roboter-Rasenmäher": ("Smart robot lawn mower", "device", "high", ""),
    "Smart-Roboter-Lawn Mower": ("Smart robot lawn mower", "device", "high", "German-English hybrid"),
    "Smart Roboter Lawn Mowers": ("Smart robot lawn mowers", "device", "high", "German-English hybrid"),
    "Smart-Roboter-Staubsauger": ("Smart robot vacuum cleaner", "device", "high", ""),
    "Smart-Luftreiniger": ("Smart air purifier", "device", "high", ""),
    "Smart-Rauchmelder": ("Smart smoke detector", "device", "high", "task example"),
    "Smart-Sicherheitskamera": ("Smart security camera", "device", "high", ""),
    "Smart-Medizinspender": ("Smart medicine dispenser", "device", "medium", "Spender = dispenser (device context)"),
    "Smart Medizinspender": ("Smart medicine dispenser", "device", "medium", "Spender = dispenser (device context)"),
    "Smart Medical Spender": ("Smart Medical Dispenser", "device", "medium",
                              "Spender read as dispenser, consistent with Smart-Medizinspender"),
    "Smart-Garagentoröffner": ("Smart garage door opener", "device", "high", ""),
    "Garagentoröffner": ("garage door opener", "device", "high", ""),
    "Smart-Hörgerät": ("Smart hearing aid", "device", "high", ""),
    "Smart-CPAP-Gerät": ("Smart CPAP device", "device", "high", ""),
    "Smart-Gartenbewässerung": ("Smart garden irrigation", "device", "high", ""),
    "Smart-Türschloss": ("Smart door lock", "device", "high", ""),
    "Smart-Waage": ("Smart scale", "device", "high", "Waage = scale"),
    "Smart Waage": ("Smart scale", "device", "high", "Waage = scale"),
    "Smart-Babyphone": ("Smart baby monitor", "device", "high", "Babyphone = baby monitor"),
    "Smart Babyphone": ("Smart baby monitor", "device", "high", "Babyphone = baby monitor"),
    "Smart-Home-Kamera": ("Smart home camera", "device", "high", ""),

    # ---- other hardware categories ----
    "AR-Brille": ("AR glasses", "device", "high", "task example"),
    "AR Brille": ("AR glasses", "device", "high", "task example"),
    "Action-Kamera": ("action camera", "device", "high", ""),
    "Streaming-Kamera": ("streaming camera", "device", "high", ""),
    "Digitalkamera": ("digital camera", "device", "high", ""),
    "Spiegellose Kamera": ("mirrorless camera", "device", "high", ""),
    "Mini-Beamer": ("mini projector", "device", "high", "Beamer = projector"),
    "Mesh-Netzwerk": ("mesh network", "device", "high", ""),
    "SD-Karte": ("SD card", "device", "high", ""),
    "Soundkarte": ("sound card", "device", "high", ""),
    "3D-Drucker": ("3D printer", "device", "high", ""),
    "Multifunktionsdrucker": ("multifunction printer", "device", "high", ""),
    "Speicherkartenleser": ("memory card reader", "device", "high", ""),
    "PC-Gehäuse": ("PC case", "device", "high", ""),
    "PC-Lüfter": ("PC fan", "device", "high", ""),
    "Wasserkühlungssystem": ("water cooling system", "device", "high", "task example"),
    "Gaming-Maus": ("gaming mouse", "device", "high", ""),
    "Maus": ("mouse", "device", "high", "bare item in a product list"),
    "Rennlenkrad": ("racing wheel", "device", "medium", "Rennlenkrad = racing steering wheel"),
    "Netzteil": ("power supply", "device", "high", "bare item in a product list"),
    "Mikrofon": ("microphone", "device", "high", ""),
    "Antenne": ("antenna", "device", "high", ""),
    "Dokumentenscanner": ("document scanner", "device", "high", ""),
    "Projektor-App": ("projector app", "device", "medium", "Projektor = projector"),
    "Projektor": ("projector", "device", "medium", "Projektor = projector"),
    "WLAN-Router": ("Wi-Fi router", "networking", "medium", "WLAN = wireless LAN (Wi-Fi); see report"),
    "WLAN Router": ("Wi-Fi router", "networking", "medium", "WLAN = wireless LAN (Wi-Fi); see report"),
    "WLAN router": ("Wi-Fi router", "networking", "medium", "WLAN = wireless LAN (Wi-Fi); see report"),
    "WLAN": ("Wi-Fi", "networking", "medium", "WLAN = wireless LAN (Wi-Fi); see report"),

    # ---- business / finance / marketing ----
    "Markenagentur": ("brand agency", "business", "high", ""),
    "Marken-Agentur": ("brand agency", "business", "high", ""),
    "Marketing-Agentur-Website": ("marketing agency website", "business", "high", ""),
    "Marketing-Agenten-Website": ("marketing agents website", "business", "medium", "Agenten = agents"),
    "Markenwachstum": ("brand growth", "business", "high", ""),
    "Markengrowth": ("brand growth", "business", "high", "German-English hybrid"),
    "Markengröße": ("brand size", "business", "medium", "Größe = size"),
    "Marken-support": ("brand support", "business", "high", ""),
    "Finanzfirma": ("financial firm", "business", "high", ""),
    "Finanzinstituts-Datenanalyseplattform": (
        "financial institution data analysis platform", "business", "high", ""),
    "Anlageanalyse": ("investment analysis", "finance", "high", "task example"),
    "Anlagenanalyse": ("investment analysis", "finance", "medium", "plural-stem variant of Anlageanalyse"),
    "Anlageanalysissystem": ("investment analysis system", "finance", "high", ""),
    "Anlageoptimierung": ("investment optimization", "finance", "medium", "Anlage read as investment (dataset topic)"),
    "Anleihenanalyse": ("bond analysis", "finance", "high", "ticket body itself says 'bond analysis tool'"),
    "Investment-Analyse": ("investment analysis", "finance", "high", ""),
    "Investment-Analyse-Dashboards": ("investment analysis dashboards", "finance", "high", ""),
    "Investments-analyse-Dashboard": ("investments analysis dashboard", "finance", "high", ""),
    "Investment-Daten-Analytics-Tool": ("investment data analytics tool", "finance", "high", ""),
    "Investment-Optimierung-Analytics-Tool": (
        "investment optimization analytics tool", "finance", "high", ""),
    "Investment-Analysis-Prognose-Issue-Found": (
        "Investment-Analysis-Forecast-Issue-Found", "finance", "high", "Prognose = forecast"),
    "Prognoses": ("forecasts", "finance", "medium", "Prognose + English plural"),
    "Analytik-Dashboards": ("analytics dashboards", "software", "high", ""),
    "Analytik-Tool": ("analytics tool", "software", "high", ""),
    "Marketing--Agents-Campaign-Analytik-Dashboard": (
        "Marketing--Agents-Campaign-Analytics-Dashboard", "software", "high",
        "only 'Analytik' translated; odd double hyphen of the source kept"),
    "Analysetools": ("analysis tools", "software", "high", ""),
    "Marketing-Analysetools": ("marketing analysis tools", "software", "high", ""),
    "Datenanalyse-Tools": ("data analysis tools", "software", "high", ""),
    "Marketing-Analyse-Software": ("marketing analysis software", "software", "high", ""),

    # ---- software / IT / general ----
    "Anwendung": ("application", "software", "high", "task example"),
    "Sicherheitsbedenken": ("security concerns", "software", "high", "task example"),
    "Sicherheits-Issues": ("security issues", "software", "high", ""),
    "Projektfahrplan": ("project roadmap", "software", "high", ""),
    "Projekt-Platform": ("project platform", "software", "high", ""),
    "Projekt-Dashboards": ("project dashboards", "software", "high", ""),
    "SaaS-Plattform": ("SaaS platform", "software", "high", ""),
    "Klinik": ("clinic", "software", "high", ""),
    "Digitale": ("digital", "software", "high", "German adjective ending"),
    "Fundamentale": ("fundamental", "software", "high", "German adjective ending"),
    "Folge-Up": ("follow-up", "software", "high", "Folge = follow-up"),
    "Rechnungsdiscrepancies": ("invoice discrepancies", "software", "high", "Rechnung = invoice"),
    "Systemverlangsaman": ("system slowdown", "software", "medium",
                           "malformed Systemverlangsamung; subject mentions peak times"),
}

# Expressions deliberately NOT changed (proper nouns, product names or too
# uncertain). They are still searched, counted and checked as unchanged.
PRESERVED = {
    "Gipfeler.Magenta": "software/product name (task instruction: do not translate)",
    "GLÜHSTEIN": "uncertain name (task instruction: do not translate)",
    "Martertswitch": "malformed; no reliable reading",
    "Marterbindings": "malformed; no reliable reading",
    "Betroffenship": "malformed German-English blend; meaning uncertain",
    "Unraum": "meaning uncertain; could be a product name",
    "Websitehitz": "malformed (probably 'website hits'); not a reliable German term",
    "Markeinschaltungen": "uncertain compound (Marken + Einschaltungen); no standard meaning",
    "Markeinschaltungsindikatoren": "uncertain compound; no standard meaning",
    "Audiodruckbearbeitung": "uncertain compound; no reliable reading",
    "Anlage": "ambiguous (investment / asset / facility / attachment) without a compound",
    "Anlagenturnover": "ambiguous (asset vs investment turnover)",
    "Anlagesteuerung": "ambiguous (investment management vs plant control)",
    "Projektaufdater": "malformed German-English blend; meaning uncertain",
    "sofort": "also the name of a payment brand (SOFORT); could be a proper noun",
    "Uptate": "typo of 'Update', not German",
    "Babbel": "brand name (language-learning software)",
}

# ---- frozen mapping: (source_row_id, split, field, original, replacement, count) ----
CORRECTIONS = [
    (1063, 'test', 'body', 'Smart-Licht', 'Smart light', 1),
    (1246, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (1414, 'test', 'body', 'WLAN', 'Wi-Fi', 1),
    (1453, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (2378, 'test', 'body', 'AR-Brille', 'AR glasses', 1),
    (2378, 'test', 'subject', 'AR Brille', 'AR glasses', 1),
    (2469, 'test', 'body', 'Antenne', 'antenna', 1),
    (2728, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (3530, 'test', 'body', 'WLAN', 'Wi-Fi', 1),
    (4035, 'test', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (4112, 'test', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (4199, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (4962, 'test', 'body', 'Netzteil', 'power supply', 1),
    (8531, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (8531, 'test', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (8721, 'test', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (8725, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (8725, 'test', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (9433, 'test', 'body', 'Netzteil', 'power supply', 1),
    (10115, 'test', 'body', 'Marketing-Agentur-Website', 'marketing agency website', 1),
    (10115, 'test', 'subject', 'Marketing-Agentur-Website', 'marketing agency website', 1),
    (10418, 'test', 'body', 'Markengröße', 'brand size', 1),
    (10418, 'test', 'subject', 'Markengröße', 'brand size', 1),
    (11134, 'test', 'body', 'Investments-analyse-Dashboard', 'investments analysis dashboard', 1),
    (11812, 'test', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (12740, 'test', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (12777, 'test', 'body', 'Smart-Garagentoröffner', 'Smart garage door opener', 1),
    (12847, 'test', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (14150, 'test', 'body', 'Smart-Garagentoröffner', 'Smart garage door opener', 1),
    (14250, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (14250, 'test', 'subject', 'Smart-Türklingel', 'Smart doorbell', 1),
    (14476, 'test', 'body', 'Garagentoröffner', 'garage door opener', 1),
    (14476, 'test', 'subject', 'Garagentoröffner', 'garage door opener', 1),
    (14596, 'test', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (14596, 'test', 'subject', 'Smart-Steckdose', 'Smart socket', 1),
    (14889, 'test', 'body', 'Multifunktionsdrucker', 'multifunction printer', 1),
    (15058, 'test', 'body', 'Smart-Roboter-Rasenmäher', 'Smart robot lawn mower', 1),
    (15133, 'test', 'body', 'Anlageanalyse', 'investment analysis', 1),
    (15133, 'test', 'subject', 'Anlageanalyse', 'investment analysis', 1),
    (15272, 'test', 'body', 'AR-Brille', 'AR glasses', 1),
    (15272, 'test', 'subject', 'AR Brille', 'AR glasses', 1),
    (15366, 'test', 'body', 'Projekt-Dashboards', 'project dashboards', 1),
    (15719, 'test', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (15751, 'test', 'body', 'Video-Konferenzen', 'video conferences', 1),
    (15751, 'test', 'subject', 'Probleme bei der Video-Konferenz-Integration', 'Problems with video conference integration', 1),
    (16019, 'test', 'subject', 'Projektfahrplan', 'project roadmap', 1),
    (16289, 'test', 'body', 'Rennlenkrad', 'racing wheel', 1),
    (16568, 'test', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (16824, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (16824, 'test', 'subject', 'Smart-Türklingel', 'Smart doorbell', 1),
    (17773, 'test', 'body', 'Anleihenanalyse', 'bond analysis', 1),
    (17994, 'test', 'body', 'Smart-Medizinspender', 'Smart medicine dispenser', 1),
    (17994, 'test', 'subject', 'Smart-Medizinspender', 'Smart medicine dispenser', 1),
    (18568, 'test', 'body', 'Smart-Licht', 'Smart light', 1),
    (18568, 'test', 'subject', 'Smart Licht', 'Smart light', 1),
    (19935, 'test', 'body', 'Smart-Garagentoröffner', 'Smart garage door opener', 1),
    (20143, 'test', 'body', 'Smart-Garagentoröffner', 'Smart garage door opener', 1),
    (20524, 'test', 'body', 'Marketing--Agents-Campaign-Analytik-Dashboard', 'Marketing--Agents-Campaign-Analytics-Dashboard', 1),
    (20553, 'test', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (20649, 'test', 'body', 'Analytik-Dashboards', 'analytics dashboards', 1),
    (20649, 'test', 'subject', 'Analytik-Dashboards', 'analytics dashboards', 1),
    (21813, 'test', 'body', 'Marketing-Analyse-Software', 'marketing analysis software', 1),
    (21822, 'test', 'body', 'Anlageoptimierung', 'investment optimization', 1),
    (22446, 'test', 'body', 'AR-Brille', 'AR glasses', 1),
    (23539, 'test', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (25074, 'test', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (25320, 'test', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (27031, 'test', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (27644, 'test', 'body', 'Smart-Garagentoröffner', 'Smart garage door opener', 1),
    (27801, 'test', 'body', 'Finanzfirma', 'financial firm', 1),
    (28115, 'test', 'body', 'Multifunktionsdrucker', 'multifunction printer', 2),
    (28281, 'test', 'body', 'Geachte Kundensupport, ein potenzieller Datensicherheitswarnung wurde im Gesundheits-IT-System festgestellt, was die Sicherheit medizinischer Patientendaten gefährdet.', 'Dear Customer Support, a potential data security warning was detected in the healthcare IT system, which endangers the security of medical patient data.', 1),
    (28281, 'test', 'subject', 'Information über Datensicherheitswarnung', 'Information about data security warning', 1),
    (40, 'train', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (50, 'train', 'body', 'PC-Lüfter', 'PC fan', 1),
    (411, 'train', 'body', 'Smart-Gartenbewässerung', 'Smart garden irrigation', 1),
    (577, 'train', 'body', 'Smart-Gartenbewässerung', 'Smart garden irrigation', 1),
    (590, 'train', 'body', 'Mini-Beamer', 'mini projector', 2),
    (590, 'train', 'subject', 'Mini-Beamer', 'mini projector', 1),
    (657, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (895, 'train', 'body', 'Mesh-Netzwerk', 'mesh network', 1),
    (946, 'train', 'body', 'Smart-Rauchmelder', 'Smart smoke detector', 1),
    (950, 'train', 'body', 'Smart-Rauchmelder', 'Smart smoke detector', 1),
    (963, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (969, 'train', 'body', 'Smart-Rauchmelder', 'Smart smoke detector', 1),
    (1026, 'train', 'body', 'Projektor', 'projector', 1),
    (1237, 'train', 'body', 'Dokumentenscanner', 'document scanner', 1),
    (1566, 'train', 'body', 'Smart-Babyphone', 'Smart baby monitor', 1),
    (1759, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (1789, 'train', 'body', 'Smart-Licht', 'Smart light', 1),
    (2139, 'train', 'body', 'Smart Babyphone', 'Smart baby monitor', 1),
    (2385, 'train', 'body', 'Smart-Türschloss', 'Smart door lock', 1),
    (2607, 'train', 'body', 'Smart-Rauchmelder', 'Smart smoke detector', 1),
    (2631, 'train', 'body', 'Wasserkühlungssystem', 'water cooling system', 2),
    (2844, 'train', 'body', '3D-Drucker', '3D printer', 1),
    (2844, 'train', 'body', 'PC-Gehäuse', 'PC case', 1),
    (2872, 'train', 'body', 'Smart-CPAP-Gerät', 'Smart CPAP device', 1),
    (3104, 'train', 'body', 'Smart-Rauchmelder', 'Smart smoke detector', 1),
    (3112, 'train', 'body', 'Smart-Babyphone', 'Smart baby monitor', 1),
    (3141, 'train', 'body', 'Smart Babyphone', 'Smart baby monitor', 1),
    (3141, 'train', 'subject', 'Smart Babyphone', 'Smart baby monitor', 1),
    (3198, 'train', 'body', 'Speicherkartenleser', 'memory card reader', 1),
    (3295, 'train', 'body', 'Smart-Rauchmelder', 'Smart smoke detector', 1),
    (3422, 'train', 'body', 'Anlageanalyse', 'investment analysis', 1),
    (3445, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (3893, 'train', 'body', 'Smart Babyphone', 'Smart baby monitor', 1),
    (3893, 'train', 'subject', 'Smart Babyphone', 'Smart baby monitor', 1),
    (4033, 'train', 'body', 'Smart-Roboter-Rasenmäher', 'Smart robot lawn mower', 1),
    (4054, 'train', 'body', 'Smart-Roboter-Rasenmäher', 'Smart robot lawn mower', 1),
    (4071, 'train', 'body', 'Smart-Luftreiniger', 'Smart air purifier', 2),
    (4071, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 2),
    (4144, 'train', 'body', 'Smart-Licht', 'Smart light', 2),
    (4246, 'train', 'body', 'Smart-Medizinspender', 'Smart medicine dispenser', 1),
    (4261, 'train', 'body', 'Smart-Medizinspender', 'Smart medicine dispenser', 1),
    (4429, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (4443, 'train', 'body', 'Maus', 'mouse', 1),
    (4443, 'train', 'body', 'Rennlenkrad', 'racing wheel', 1),
    (4574, 'train', 'body', 'AR-Brille', 'AR glasses', 1),
    (4720, 'train', 'body', 'Wasserkühlungssystem', 'water cooling system', 2),
    (4720, 'train', 'subject', 'Wasserkühlungssystem', 'water cooling system', 1),
    (4803, 'train', 'body', 'Smart-Licht', 'Smart light', 2),
    (4938, 'train', 'body', 'Speicherkartenleser', 'memory card reader', 1),
    (5092, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (5757, 'train', 'body', 'Mesh-Netzwerk', 'mesh network', 2),
    (5757, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 2),
    (5757, 'train', 'subject', 'WLAN Router', 'Wi-Fi router', 1),
    (6229, 'train', 'body', 'Maus', 'mouse', 1),
    (6229, 'train', 'body', 'Rennlenkrad', 'racing wheel', 1),
    (6635, 'train', 'body', 'Smart-Licht', 'Smart light', 1),
    (6731, 'train', 'body', 'Smart-Medizinspender', 'Smart medicine dispenser', 1),
    (7105, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (7150, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (7175, 'train', 'body', 'Smart Babyphone', 'Smart baby monitor', 1),
    (7175, 'train', 'subject', 'Smart Babyphone', 'Smart baby monitor', 1),
    (7195, 'train', 'body', 'Projektor', 'projector', 1),
    (7250, 'train', 'subject', 'Systemverlangsaman', 'system slowdown', 1),
    (7261, 'train', 'body', 'Smart-CPAP-Gerät', 'Smart CPAP device', 1),
    (7276, 'train', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (7608, 'train', 'body', 'Mesh-Netzwerk', 'mesh network', 2),
    (7624, 'train', 'body', 'Netzteil', 'power supply', 1),
    (7870, 'train', 'body', 'Die SaaS-Plattform', 'The SaaS platform', 1),
    (7870, 'train', 'subject', 'Probleme bei der Skalierung', 'Problems with scaling', 1),
    (7885, 'train', 'body', 'Smart Medical Spender', 'Smart Medical Dispenser', 1),
    (7885, 'train', 'subject', 'Smart Medical Spender', 'Smart Medical Dispenser', 1),
    (8057, 'train', 'body', 'Netzteil', 'power supply', 1),
    (8264, 'train', 'body', 'Marken-Agentur', 'brand agency', 1),
    (8264, 'train', 'subject', 'Marken-support', 'brand support', 1),
    (8378, 'train', 'body', 'Maus', 'mouse', 1),
    (8378, 'train', 'body', 'Rennlenkrad', 'racing wheel', 1),
    (8411, 'train', 'body', 'Smart-Licht', 'Smart light', 1),
    (8457, 'train', 'body', 'Smart-Licht', 'Smart light', 1),
    (8700, 'train', 'body', 'Speicherkartenleser', 'memory card reader', 1),
    (8756, 'train', 'body', '3D-Drucker', '3D printer', 1),
    (8756, 'train', 'body', 'PC-Gehäuse', 'PC case', 1),
    (8834, 'train', 'body', 'Mini-Beamer', 'mini projector', 1),
    (8865, 'train', 'body', 'Mikrofon', 'microphone', 1),
    (8878, 'train', 'body', '3D-Drucker', '3D printer', 1),
    (8878, 'train', 'body', 'PC-Gehäuse', 'PC case', 1),
    (8886, 'train', 'body', 'Smart-Medizinspender', 'Smart medicine dispenser', 1),
    (8886, 'train', 'subject', 'Smart Medizinspender', 'Smart medicine dispenser', 1),
    (8939, 'train', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (8994, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (9043, 'train', 'body', 'Mini-Beamer', 'mini projector', 1),
    (9097, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (9140, 'train', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (9215, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (9277, 'train', 'body', 'Mesh-Netzwerk', 'mesh network', 1),
    (9442, 'train', 'body', 'Mesh-Netzwerk', 'mesh network', 1),
    (9518, 'train', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (9551, 'train', 'body', 'Smart-Rauchmelder', 'Smart smoke detector', 1),
    (9576, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (9673, 'train', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (9697, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (9697, 'train', 'subject', 'Smart Roboter Mopp', 'Smart robot mop', 1),
    (10211, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (10255, 'train', 'body', 'Smart-Sicherheitskamera', 'Smart security camera', 1),
    (10255, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (10294, 'train', 'body', 'Smart-Waage', 'Smart scale', 1),
    (10362, 'train', 'body', 'Markenagentur', 'brand agency', 1),
    (10362, 'train', 'subject', 'Markenagentur', 'brand agency', 1),
    (10393, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (10635, 'train', 'body', 'Soundkarte', 'sound card', 1),
    (10635, 'train', 'subject', 'Soundkarte', 'sound card', 1),
    (10959, 'train', 'body', 'Investment-Analyse', 'investment analysis', 1),
    (10959, 'train', 'subject', 'Investment-Analyse', 'investment analysis', 1),
    (10977, 'train', 'body', 'Investment-Daten-Analytics-Tool', 'investment data analytics tool', 1),
    (11230, 'train', 'body', 'Projektor', 'projector', 3),
    (11230, 'train', 'subject', 'Projektor', 'projector', 1),
    (11236, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (11483, 'train', 'body', 'Smart-Waage', 'Smart scale', 1),
    (11532, 'train', 'body', 'Smart-Roboter-Rasenmäher', 'Smart robot lawn mower', 1),
    (11572, 'train', 'body', 'Smart-Home-Kamera', 'Smart home camera', 1),
    (11582, 'train', 'body', 'Smart-Sicherheitskamera', 'Smart security camera', 1),
    (11936, 'train', 'body', 'Smart-Hörgerät', 'Smart hearing aid', 1),
    (11937, 'train', 'body', 'Marketing-Analysetools', 'marketing analysis tools', 1),
    (11937, 'train', 'subject', 'Analysetools', 'analysis tools', 1),
    (12056, 'train', 'body', 'Mini-Beamer', 'mini projector', 1),
    (12109, 'train', 'body', 'Gaming-Maus', 'gaming mouse', 1),
    (12120, 'train', 'body', 'Projektor', 'projector', 1),
    (12214, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (12379, 'train', 'body', 'Projektor', 'projector', 3),
    (12379, 'train', 'subject', 'Projektor', 'projector', 1),
    (12467, 'train', 'body', 'Finanzfirma', 'financial firm', 1),
    (12522, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (12733, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (12826, 'train', 'subject', 'Rechnungsdiscrepancies', 'invoice discrepancies', 1),
    (12892, 'train', 'body', 'Smart-Luftreiniger', 'Smart air purifier', 1),
    (12904, 'train', 'body', 'Streaming-Kamera', 'streaming camera', 1),
    (12904, 'train', 'body', 'WLAN Router', 'Wi-Fi router', 1),
    (12904, 'train', 'subject', 'WLAN Router', 'Wi-Fi router', 1),
    (12938, 'train', 'body', 'AR-Brille', 'AR glasses', 2),
    (12938, 'train', 'subject', 'AR Brille', 'AR glasses', 1),
    (12965, 'train', 'body', 'Mini-Beamer', 'mini projector', 1),
    (13029, 'train', 'body', 'Digitalkamera', 'digital camera', 1),
    (13039, 'train', 'body', 'Maus', 'mouse', 1),
    (13268, 'train', 'body', 'Projektor', 'projector', 1),
    (13270, 'train', 'body', 'Mesh-Netzwerk', 'mesh network', 1),
    (13422, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (13563, 'train', 'body', 'Projektor', 'projector', 1),
    (13563, 'train', 'subject', 'Projektor', 'projector', 1),
    (13608, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (13608, 'train', 'subject', 'Smart-Wassermelder', 'Smart water detector', 1),
    (13723, 'train', 'body', 'Smart Roboter Lawn Mowers', 'Smart robot lawn mowers', 1),
    (13723, 'train', 'subject', 'Smart Roboter Lawn Mowers', 'Smart robot lawn mowers', 1),
    (14384, 'train', 'body', 'Investment-Optimierung-Analytics-Tool', 'investment optimization analytics tool', 1),
    (14395, 'train', 'body', 'Digitalkamera', 'digital camera', 1),
    (14395, 'train', 'subject', 'Digitalkamera', 'digital camera', 1),
    (14465, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (14547, 'train', 'body', 'Smart-Roboter-Rasenmäher', 'Smart robot lawn mower', 1),
    (14562, 'train', 'body', 'SD-Karte', 'SD card', 1),
    (14754, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 2),
    (15095, 'train', 'body', 'Smart-Roboter-Rasenmäher', 'Smart robot lawn mower', 1),
    (15139, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (15649, 'train', 'body', 'Mini-Beamer', 'mini projector', 1),
    (15704, 'train', 'body', 'Projektor-App', 'projector app', 1),
    (15704, 'train', 'subject', 'Projektor-App', 'projector app', 1),
    (15707, 'train', 'body', 'Soundkarte', 'sound card', 1),
    (15707, 'train', 'subject', 'Soundkarte', 'sound card', 1),
    (15742, 'train', 'subject', 'Marketing-Agenten-Website', 'marketing agents website', 1),
    (16069, 'train', 'body', 'AR-Brille', 'AR glasses', 2),
    (16069, 'train', 'subject', 'AR Brille', 'AR glasses', 1),
    (16246, 'train', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (16246, 'train', 'subject', 'Smart Steckdose', 'Smart socket', 1),
    (16536, 'train', 'body', 'Smart-Hörgerät', 'Smart hearing aid', 1),
    (16725, 'train', 'body', 'Spiegellose Kamera', 'mirrorless camera', 1),
    (16729, 'train', 'body', 'WLAN router', 'Wi-Fi router', 2),
    (16884, 'train', 'body', 'WLAN', 'Wi-Fi', 1),
    (16884, 'train', 'subject', 'WLAN', 'Wi-Fi', 1),
    (16889, 'train', 'body', 'Prognoses', 'forecasts', 1),
    (16889, 'train', 'subject', 'Investment-Analysis-Prognose-Issue-Found', 'Investment-Analysis-Forecast-Issue-Found', 1),
    (16935, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (16938, 'train', 'body', 'Streaming-Kamera', 'streaming camera', 1),
    (16938, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (17098, 'train', 'body', 'Smart-Sicherheitskamera', 'Smart security camera', 1),
    (17098, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (17135, 'train', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (17195, 'train', 'body', 'Streaming-Kamera', 'streaming camera', 1),
    (17338, 'train', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (17420, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (17420, 'train', 'subject', 'Smart-Wassermelder', 'Smart water detector', 1),
    (17467, 'train', 'subject', 'Digitale', 'digital', 1),
    (17620, 'train', 'body', 'Smart-Sicherheitskamera', 'Smart security camera', 1),
    (17620, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (17667, 'train', 'body', 'WLAN', 'Wi-Fi', 1),
    (17808, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (17808, 'train', 'subject', 'WLAN Router', 'Wi-Fi router', 1),
    (17870, 'train', 'body', 'Finanzinstituts-Datenanalyseplattform', 'financial institution data analysis platform', 1),
    (17870, 'train', 'subject', 'Finanzinstituts-Datenanalyseplattform', 'financial institution data analysis platform', 1),
    (18174, 'train', 'body', 'WLAN', 'Wi-Fi', 1),
    (18174, 'train', 'subject', 'WLAN', 'Wi-Fi', 1),
    (18393, 'train', 'body', 'Markengrowth', 'brand growth', 2),
    (18403, 'train', 'body', 'Projektor', 'projector', 1),
    (18403, 'train', 'subject', 'Projektor', 'projector', 1),
    (18717, 'train', 'body', 'Smart-Sicherheitskamera', 'Smart security camera', 1),
    (18717, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (18927, 'train', 'subject', 'Anwendung', 'application', 1),
    (19030, 'train', 'body', 'Smart-Sicherheitskamera', 'Smart security camera', 1),
    (19032, 'train', 'body', 'Soundkarte', 'sound card', 1),
    (19187, 'train', 'body', 'Datenanalyse-Tools', 'data analysis tools', 1),
    (19336, 'train', 'body', 'Smart-Waage', 'Smart scale', 1),
    (19336, 'train', 'subject', 'Smart Waage', 'Smart scale', 1),
    (19548, 'train', 'body', 'AR-Brille', 'AR glasses', 1),
    (19751, 'train', 'subject', 'Klinik', 'clinic', 1),
    (19756, 'train', 'body', 'Smart Licht', 'Smart light', 1),
    (19756, 'train', 'subject', 'Smart Licht', 'Smart light', 1),
    (19842, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (19892, 'train', 'body', 'Smart-Luftreiniger', 'Smart air purifier', 1),
    (19917, 'train', 'body', 'Spiegellose Kamera', 'mirrorless camera', 1),
    (19927, 'train', 'body', 'Projektor', 'projector', 1),
    (20102, 'train', 'body', 'Smart Roboter Lawn Mowers', 'Smart robot lawn mowers', 1),
    (20102, 'train', 'subject', 'Smart Roboter Lawn Mowers', 'Smart robot lawn mowers', 1),
    (20132, 'train', 'body', 'Smart-Türschloss', 'Smart door lock', 1),
    (20331, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (20331, 'train', 'subject', 'WLAN Router', 'Wi-Fi router', 1),
    (20349, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (20602, 'train', 'body', 'Gaming-Maus', 'gaming mouse', 1),
    (20622, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (20622, 'train', 'subject', 'Smart-Wassermelder', 'Smart water detector', 1),
    (21050, 'train', 'body', 'Maus', 'mouse', 1),
    (21061, 'train', 'body', 'Markenwachstum', 'brand growth', 1),
    (21061, 'train', 'subject', 'Markenwachstum', 'brand growth', 1),
    (21133, 'train', 'body', 'Projektor', 'projector', 1),
    (21167, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (21379, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (21379, 'train', 'subject', 'WLAN Router', 'Wi-Fi router', 1),
    (21506, 'train', 'subject', 'Investment-Analyse-Dashboards', 'investment analysis dashboards', 1),
    (21658, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (21730, 'train', 'body', 'Action-Kamera', 'action camera', 2),
    (21730, 'train', 'subject', 'Action-Kamera', 'action camera', 1),
    (21811, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (21811, 'train', 'subject', 'Smart Roboter Mopp', 'Smart robot mop', 1),
    (22053, 'train', 'body', 'AR-Brille', 'AR glasses', 1),
    (22053, 'train', 'subject', 'AR-Brille', 'AR glasses', 1),
    (22066, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (22513, 'train', 'subject', 'Sicherheitsbedenken', 'security concerns', 1),
    (22565, 'train', 'body', 'Spiegellose Kamera', 'mirrorless camera', 1),
    (22912, 'train', 'subject', 'Folge-Up', 'follow-up', 1),
    (23019, 'train', 'body', 'Smart-Hörgerät', 'Smart hearing aid', 1),
    (23079, 'train', 'body', 'SD-Karte', 'SD card', 1),
    (23095, 'train', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (23249, 'train', 'body', 'Smart-Home-Kamera', 'Smart home camera', 1),
    (23264, 'train', 'body', 'Projektor', 'projector', 1),
    (23264, 'train', 'subject', 'Projektor', 'projector', 1),
    (23416, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (23421, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (23429, 'train', 'body', 'Smart-Roboter-Lawn Mower', 'Smart robot lawn mower', 1),
    (23429, 'train', 'subject', 'Smart Roboter Lawn Mowers', 'Smart robot lawn mowers', 1),
    (23472, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 2),
    (23494, 'train', 'body', 'SD-Karte', 'SD card', 1),
    (23781, 'train', 'body', 'Smart-Hörgerät', 'Smart hearing aid', 1),
    (23781, 'train', 'body', 'Smart-Luftreiniger', 'Smart air purifier', 1),
    (23837, 'train', 'body', 'Smart Licht', 'Smart light', 1),
    (23837, 'train', 'subject', 'Smart Licht', 'Smart light', 1),
    (24028, 'train', 'body', 'Smart-Küchengeräte', 'Smart kitchen appliances', 1),
    (24452, 'train', 'body', 'Smart-Roboter-Staubsauger', 'Smart robot vacuum cleaner', 1),
    (24452, 'train', 'subject', 'Smart-Roboter-Staubsauger', 'Smart robot vacuum cleaner', 1),
    (24625, 'train', 'body', 'AR-Brille', 'AR glasses', 2),
    (24625, 'train', 'subject', 'AR Brille', 'AR glasses', 1),
    (24701, 'train', 'body', 'Streaming-Kamera', 'streaming camera', 1),
    (24701, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (24782, 'train', 'body', 'Markenagentur', 'brand agency', 1),
    (24782, 'train', 'subject', 'Markenagentur', 'brand agency', 1),
    (24847, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (24865, 'train', 'body', 'Markenagentur', 'brand agency', 1),
    (24878, 'train', 'body', 'Smart-Luftreiniger', 'Smart air purifier', 1),
    (24878, 'train', 'subject', 'Smart-Luftreiniger', 'Smart air purifier', 1),
    (25020, 'train', 'body', 'Smart-Luftreiniger', 'Smart air purifier', 1),
    (25032, 'train', 'body', 'SD-Karte', 'SD card', 1),
    (25119, 'train', 'body', 'Maus', 'mouse', 1),
    (25281, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (25340, 'train', 'body', 'Smart Roboter Lawn Mowers', 'Smart robot lawn mowers', 1),
    (25340, 'train', 'subject', 'Smart Roboter Lawn Mowers', 'Smart robot lawn mowers', 1),
    (25682, 'train', 'body', 'AR-Brille', 'AR glasses', 1),
    (25725, 'train', 'subject', 'Sicherheits-Issues', 'security issues', 1),
    (25731, 'train', 'body', 'Projektor', 'projector', 1),
    (25800, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (25808, 'train', 'body', 'Digitalkamera', 'digital camera', 1),
    (25813, 'train', 'body', 'Digitalkamera', 'digital camera', 1),
    (25823, 'train', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (25860, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (25982, 'train', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (26024, 'train', 'body', 'Anlagenanalyse', 'investment analysis', 1),
    (26123, 'train', 'body', 'Smart-Sicherheitskamera', 'Smart security camera', 1),
    (26246, 'train', 'body', 'Markenagentur', 'brand agency', 1),
    (26246, 'train', 'subject', 'Markenagentur', 'brand agency', 1),
    (26380, 'train', 'body', 'WLAN router', 'Wi-Fi router', 1),
    (26454, 'train', 'subject', 'Fundamentale', 'fundamental', 1),
    (26776, 'train', 'body', 'Action-Kamera', 'action camera', 2),
    (26776, 'train', 'subject', 'Action-Kamera', 'action camera', 1),
    (26867, 'train', 'subject', 'Projekt-Platform', 'project platform', 1),
    (27057, 'train', 'body', 'Projektor', 'projector', 1),
    (27057, 'train', 'subject', 'Projektor', 'projector', 1),
    (27221, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 2),
    (27273, 'train', 'body', 'Smart-Roboter-Mopp', 'Smart robot mop', 1),
    (27451, 'train', 'body', 'Maus', 'mouse', 1),
    (27491, 'train', 'subject', 'Prognoses', 'forecasts', 1),
    (27660, 'train', 'body', 'Smart-Steckdose', 'Smart socket', 1),
    (27800, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 2),
    (27880, 'train', 'body', 'AR-Brille', 'AR glasses', 2),
    (27880, 'train', 'subject', 'AR Brille', 'AR glasses', 1),
    (27925, 'train', 'body', 'Streaming-Kamera', 'streaming camera', 1),
    (27925, 'train', 'body', 'WLAN-Router', 'Wi-Fi router', 1),
    (27973, 'train', 'body', 'Smart-Türklingel', 'Smart doorbell', 1),
    (28039, 'train', 'body', 'Anlageanalysissystem', 'investment analysis system', 1),
    (28039, 'train', 'body', 'Finanzfirma', 'financial firm', 1),
    (28039, 'train', 'subject', 'Anlageanalysissystem', 'investment analysis system', 1),
    (28285, 'train', 'body', 'Smart-CPAP-Gerät', 'Smart CPAP device', 1),
    (28350, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (28350, 'train', 'subject', 'Smart-Wassermelder', 'Smart water detector', 1),
    (28410, 'train', 'body', 'Action-Kamera', 'action camera', 2),
    (28410, 'train', 'subject', 'Action-Kamera', 'action camera', 1),
    (28442, 'train', 'body', 'Smart-Wassermelder', 'Smart water detector', 1),
    (28493, 'train', 'subject', 'Analytik-Tool', 'analytics tool', 1),
]  # @@CORRECTIONS@@

# Tokens that look German and are NOT in TERMS or PRESERVED are listed as a WARNING.
RESIDUAL_STEMS = (
    "kamera|drucker|agentur|agenten|analytik|anlage|anleihen|plattform|netzwerk|karte|projekt|marken"
    "|finanz|sicherheit|gerät|melder|spender|brille|licht|mopp|steckdose|klingel|rasenmäher|staubsauger"
    "|reiniger|wachstum|klinik|lüfter|gehäuse|maus|netzteil|mikrofon|antenne|scanner"
)
LETTERS = "A-Za-zÄÖÜäöüß0-9"
RESIDUAL_RE = re.compile(rf"[{LETTERS}\-]*(?:{RESIDUAL_STEMS})[{LETTERS}\-]*", re.IGNORECASE)
UMLAUT_RE = re.compile(rf"[{LETTERS}\-]*[ÄÖÜäöüß][{LETTERS}\-]*")
RESIDUAL_IGNORE = {"mouse", "projector", "marketing", "market", "marketplace", "scanner", "scanners",
                   "barcode-scanner", "barcode-scanners"}

# ==================================================
# 3. MATCHING AND CASING
# ==================================================


def term_pattern(surface):
    """Exact whole-token pattern. A token may start after a literal escape such as \\n
    (the datasets contain leftover backslash-n sequences) but never inside a longer word
    or hyphen compound."""
    before = rf"(?:(?<![{LETTERS}])(?<![{LETTERS}]-)|(?<=\\[nrt]))"
    after = rf"(?![{LETTERS}]|-[{LETTERS}])"
    return re.compile(before + re.escape(surface) + after)


def combined_pattern(surfaces):
    ordered = sorted(surfaces, key=len, reverse=True)
    before = rf"(?:(?<![{LETTERS}])(?<![{LETTERS}]-)|(?<=\\[nrt]))"
    after = rf"(?![{LETTERS}]|-[{LETTERS}])"
    return re.compile(before + "(?:" + "|".join(re.escape(s) for s in ordered) + ")" + after)


def at_sentence_start(text, start):
    prefix = text[:start].rstrip()
    return prefix == "" or prefix[-1] in ".!?:>" or re.search(r"\\+[nrt]$", prefix) is not None


def title_words(value):
    return " ".join(w if any(c.isupper() for c in w) else w[:1].upper() + w[1:] for w in value.split(" "))


def render_replacement(surface, text, start, field):
    base, category = TERMS[surface][0], TERMS[surface][1]
    if category == "phrase":
        return base
    if field == "subject":
        return title_words(base)
    if base[:1].isupper():
        return base
    return base[:1].upper() + base[1:] if at_sentence_start(text, start) else base


def find_occurrences(text, surfaces):
    pattern = combined_pattern(surfaces)
    return [(m.group(0), m.start()) for m in pattern.finditer(text)]


# ==================================================
# 4. SMALL HELPERS
# ==================================================


def load_module(path, name):
    """Import a project script from its file. The original scripts guard main() with
    __name__ == '__main__' and have no top-level processing, so loading them is safe."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Required project script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def md_escape(value):
    return str(value).replace("|", "/").replace("\n", " ")


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(md_escape(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


class Checks:
    PASS, FAIL, WARNING, NOT_RUN = "PASS", "FAIL", "WARNING", "NOT RUN"

    def __init__(self):
        self.items = []

    def add(self, name, passed, detail="", critical=True):
        status = self.PASS if bool(passed) else (self.FAIL if critical else self.WARNING)
        self.items.append({"name": name, "status": status, "detail": str(detail)})
        return status == self.PASS

    def skip(self, name, detail=""):
        """A check that could not be executed. It is never a PASS and prevents an overall PASSED."""
        self.items.append({"name": name, "status": self.NOT_RUN, "detail": str(detail)})

    def count(self, status):
        return sum(1 for c in self.items if c["status"] == status)

    @property
    def failed(self):
        return [c for c in self.items if c["status"] == self.FAIL]

    @property
    def incomplete(self):
        return [c for c in self.items if c["status"] == self.NOT_RUN]

    def verdict(self):
        if self.failed:
            return "FAILED"
        if self.incomplete:
            return "INCOMPLETE (checks not run)"
        return "PASSED WITH WARNINGS" if self.count(self.WARNING) else "PASSED"

    def rows(self):
        return [(c["name"], c["status"], c["detail"]) for c in self.items]


# ==================================================
# 5. CORRECTION TABLE: GENERATION, APPLICATION
# ==================================================


def generate_corrections(frames):
    """Generate the correction mapping from TERMS and the current input datasets."""
    surfaces = list(TERMS)
    counter = Counter()
    for split, frame in frames.items():
        for rid, subject, body in zip(frame[ID], frame["subject"], frame["body"]):
            for field, text in (("subject", subject), ("body", body)):
                for surface, _ in find_occurrences(text, surfaces):
                    counter[(int(rid), split, field, surface)] += 1
    return [(rid, split, field, surface, TERMS[surface][0], n)
            for (rid, split, field, surface), n in sorted(counter.items(),
                                                          key=lambda kv: (kv[0][1], kv[0][0], kv[0][2], kv[0][3]))]


def print_mapping(frames):
    entries = generate_corrections(frames)
    print("CORRECTIONS = [")
    for e in entries:
        print("    (" + ", ".join(repr(x) for x in e) + "),")
    print("]  # @@CORRECTIONS@@")
    print(f"# {len(entries)} entries, {sum(e[5] for e in entries)} replacement operations, "
          f"{len({(e[1], e[0]) for e in entries})} tickets", file=sys.stderr)


def apply_corrections(frames):
    """Apply CORRECTIONS to copies of the frames.

    Returns (corrected_frames, operations_log, failures). Nothing is skipped silently:
    a missing ticket, a ticket in the wrong split, a changed term definition or a wrong
    occurrence count is recorded in `failures` and the entry is NOT applied.
    """
    out = {s: f.copy(deep=True) for s, f in frames.items()}
    position = {s: {int(r): i for i, r in enumerate(f[ID])} for s, f in out.items()}
    grouped = defaultdict(list)
    for entry in CORRECTIONS:
        grouped[(entry[1], entry[0], entry[2])].append(entry)

    log, failures = [], []
    for (split, rid, field), entries in sorted(grouped.items()):
        other = "test" if split == "train" else "train"
        if split not in out or rid not in position[split]:
            failures.append((rid, split, field, "-", "ticket not found in the expected split"))
            continue
        if rid in position[other]:
            failures.append((rid, split, field, "-", f"ticket also present in {other}"))
            continue
        pos = position[split][rid]
        text = out[split].at[pos, field]
        for _, _, _, original, replacement, expected in sorted(entries, key=lambda e: -len(e[3])):
            if original not in TERMS:
                failures.append((rid, split, field, original, "original expression is not in TERMS"))
                continue
            if TERMS[original][0] != replacement:
                failures.append((rid, split, field, original, "replacement differs from TERMS definition"))
                continue
            matches = list(term_pattern(original).finditer(text))
            if len(matches) != expected:
                failures.append((rid, split, field, original,
                                 f"expected {expected} occurrence(s), found {len(matches)}"))
                continue
            pieces, last = [], 0
            for m in matches:
                rendered = render_replacement(original, text, m.start(), field)
                pieces.append(text[last:m.start()])
                pieces.append(rendered)
                log.append({"id": rid, "split": split, "field": field, "original": original,
                            "replacement": rendered,
                            "before": text[max(0, m.start() - 35):m.end() + 35],
                            "after": text[max(0, m.start() - 35):m.start()] + rendered + text[m.end():m.end() + 35]})
                last = m.end()
            pieces.append(text[last:])
            text = "".join(pieces)
        out[split].at[pos, field] = text
    return out, log, failures


def scan_expressions(frames, surfaces):
    """{surface: {(split, id): count}} using the same exact matcher."""
    found = {s: Counter() for s in surfaces}
    pattern = combined_pattern(surfaces) if surfaces else None
    for split, frame in frames.items():
        for rid, subject, body in zip(frame[ID], frame["subject"], frame["body"]):
            for text in (subject, body):
                for surface, _ in find_occurrences(text, surfaces) if pattern else []:
                    found[surface][(split, int(rid))] += 1
    return found


def residual_tokens(frames, known):
    """German-looking tokens that are neither approved nor deliberately preserved."""
    known_lower = {k.lower() for k in known}
    out = defaultdict(set)
    for split, frame in frames.items():
        for rid, subject, body in zip(frame[ID], frame["subject"], frame["body"]):
            for text in (subject, body):
                for rx in (UMLAUT_RE, RESIDUAL_RE):
                    for m in rx.finditer(text):
                        token = m.group(0).strip("-")
                        low = token.lower()
                        if (low in known_lower or low in RESIDUAL_IGNORE or len(low) < 4
                                or any(low == k.lower().replace(" ", "") for k in known)):
                            continue
                        out[token].add((split, int(rid)))
    return out


# ==================================================
# 6. DERIVED-COLUMN SYNCHRONISATION
# ==================================================


def register_lemma_pin_component():
    """Register the pin component once per process (spaCy is imported lazily on purpose)."""
    from spacy.language import Language

    if not Language.has_factory(LEMMA_PIN_COMPONENT):
        @Language.component(LEMMA_PIN_COMPONENT)
        def _pin_lemmas(doc):
            for token in doc:
                pinned = LEMMA_PINS.get(token.lower_)
                if pinned is not None and token.lemma_ != pinned:
                    token.lemma_ = pinned
            return doc


def install_lemma_pins(nlp):
    """Add the pin component directly after the lemmatiser (or last when there is none)."""
    register_lemma_pin_component()
    if LEMMA_PIN_COMPONENT in nlp.pipe_names:
        return nlp
    if "lemmatizer" in nlp.pipe_names:
        nlp.add_pipe(LEMMA_PIN_COMPONENT, after="lemmatizer")
    else:
        nlp.add_pipe(LEMMA_PIN_COMPONENT, last=True)
    return nlp


def nlp_fingerprint(nlp, stopwords):
    """Everything about the spaCy setup that can change a lemma or a stopword decision."""
    import spacy

    meta = getattr(nlp, "meta", {}) or {}
    lemmatizer = nlp.get_pipe("lemmatizer") if "lemmatizer" in nlp.pipe_names else None
    words = sorted(str(w) for w in stopwords)
    return {
        "spacy": spacy.__version__,
        "model": f"{meta.get('name', '?')} {meta.get('version', '?')}",
        "model_spacy_requirement": meta.get("spacy_version", "?"),
        "pipeline": list(nlp.pipe_names),
        "disabled": list(getattr(nlp, "disabled", [])),
        "lemmatizer_mode": getattr(lemmatizer, "mode", None),
        "stopwords": f"{len(words)} words, sha256 {hashlib.sha256(chr(10).join(words).encode('utf-8')).hexdigest()[:16]}",
        "lemma_pins": dict(LEMMA_PINS),
    }


def load_nlp_backend(preparation):
    """Return (run_nlp, nlp, stopwords).

    Uses the original Dataset_Preparation_Hadeel functions: load_spacy_pipeline,
    build_stopword_set and apply_nlp (which reads the cleaned_text column). The only addition is
    the lemma pin, installed in the pipeline itself so that train and test, corrected and
    uncorrected tickets are all lemmatised by exactly the same rules."""
    nlp = install_lemma_pins(preparation.load_spacy_pipeline())
    stopwords = preparation.build_stopword_set(nlp)
    return (lambda frame: preparation.apply_nlp(frame, nlp, stopwords)), nlp, stopwords


def reference_env_check(checks, fingerprint):
    if not REFERENCE_ENV:
        checks.add("Environment equals the recorded reference build environment", False,
                   "REFERENCE_ENV is empty (the original build environment was not recorded); "
                   "the equivalence guard is the empirical test", critical=False)
        return
    mismatches = {k: (v, fingerprint.get(k)) for k, v in REFERENCE_ENV.items() if fingerprint.get(k) != v}
    checks.add("Environment equals the recorded reference build environment", not mismatches,
               str(mismatches) if mismatches else "identical")


def recompute_cleaning(frames, changed, cleaning):
    for split, ids in changed.items():
        frame = frames[split]
        mask = frame[ID].isin(ids)
        sub = frame.loc[mask]
        frame.loc[mask, "cleaned_subject"] = sub["subject"].map(cleaning.clean_text)
        frame.loc[mask, "cleaned_body"] = sub["body"].map(cleaning.clean_text)
        sub = frame.loc[mask]
        frame.loc[mask, "cleaned_text"] = (sub["cleaned_subject"] + " " + sub["cleaned_body"]).str.strip()


def recompute_nlp(frames, changed, run_nlp):
    for split, ids in changed.items():
        frame = frames[split]
        mask = frame[ID].isin(ids)
        processed = run_nlp(frame.loc[mask].copy())
        for col in ("tokens", "lemmatized_text", "processed_text"):
            frame.loc[mask, col] = processed[col].values


def guard_sample(originals, changed, size=None):
    """Deterministic sample of UNCHANGED rows (every k-th row of the id-sorted pool)."""
    size = size or NLP_GUARD_SAMPLE
    parts = []
    for split, frame in originals.items():
        parts.append(frame[~frame[ID].isin(changed[split])].assign(_split=split))
    pool = pd.concat(parts, ignore_index=True)
    pool = pool.sort_values(ID, key=lambda s: s.astype(int)).reset_index(drop=True)
    step = max(1, len(pool) // size)
    return pool.iloc[::step].head(size).copy()


def nlp_equivalence_guard(originals, changed, run_nlp):
    """Re-process unchanged rows and compare with the stored derived values.

    Returns a dict: n (rows compared), bad (source_row_ids that differ), columns (how many rows
    differ per column), lemma_diffs ((token, stored lemma, new lemma) -> count) and
    unexplained (rows whose tokens or processed_text differ without a lemma explanation).
    This guard is CRITICAL: if it fails, nothing is recomputed and nothing is written."""
    sample = guard_sample(originals, changed)
    result = run_nlp(sample.copy())
    cols = ("tokens", "lemmatized_text", "processed_text")
    stored = {c: sample[c].tolist() for c in cols}
    fresh = {c: result[c].tolist() for c in cols}
    ids = [int(r) for r in sample[ID]]
    bad, columns, lemma_diffs, unexplained = [], Counter(), Counter(), []
    for i, rid in enumerate(ids):
        differing = [c for c in cols if stored[c][i] != fresh[c][i]]
        if not differing:
            continue
        bad.append(rid)
        columns.update(differing)
        t_old, t_new = parse_tokens(stored["tokens"][i]), parse_tokens(fresh["tokens"][i])
        l_old, l_new = stored["lemmatized_text"][i].split(), fresh["lemmatized_text"][i].split()
        if t_old is not None and t_old == t_new and len(l_old) == len(l_new):
            for tok, a, b in zip(t_old, l_old, l_new):
                if a != b:
                    lemma_diffs[(tok, a, b)] += 1
        else:
            unexplained.append(rid)
    return {"n": len(sample), "bad": bad, "columns": columns, "lemma_diffs": lemma_diffs,
            "unexplained": unexplained}


def describe_guard(guard):
    if not guard["bad"]:
        return f"{guard['n']} unchanged rows re-processed: 0 differences."
    top = ", ".join(f"{t}: {a} -> {b} x{n}" for (t, a, b), n in guard["lemma_diffs"].most_common(8))
    return (f"{guard['n']} unchanged rows re-processed: {len(guard['bad'])} differ "
            f"(columns: {dict(guard['columns'])}); token-level lemma differences: {top or 'none'}; "
            f"rows differing beyond lemmas (tokenisation/length): {len(guard['unexplained'])}")


# ==================================================
# 6b. ROW-LEVEL CONSISTENCY AND THE SPACY-FREE LEMMA REPAIR
# ==================================================


def parse_tokens(value):
    """tokens column -> list of strings, or None when it is not a valid non-empty JSON string array."""
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return None
    ok = isinstance(parsed, list) and bool(parsed) and all(isinstance(t, str) and t.strip() for t in parsed)
    return parsed if ok else None


CONSISTENCY_CHECKS = (
    "cleaned_text = cleaned_subject + ' ' + cleaned_body",
    "tokens are valid non-empty JSON arrays of non-blank strings",
    "tokens reproduce cleaned_text (whitespace ignored)",
    "lemmatized_text holds exactly one lemma per token",
    "processed_text is an ordered subsequence of lemmatized_text",
    "pinned tokens keep their pinned lemma (data stays data)",
    "lemma 'datum' occurs only where the token 'datum' occurs",
)


def row_consistency(frame):
    """Check EVERY row of one split. Returns [(name, ok, detail)]; needs neither spaCy nor project modules."""
    bad = defaultdict(list)
    for rid, ct, cs, cb, tk, lm, pr in zip(frame[ID], frame["cleaned_text"], frame["cleaned_subject"],
                                           frame["cleaned_body"], frame["tokens"], frame["lemmatized_text"],
                                           frame["processed_text"]):
        rid = int(rid)
        if (cs + " " + cb).strip() != ct:
            bad[CONSISTENCY_CHECKS[0]].append(rid)
        toks = parse_tokens(tk)
        if toks is None:
            bad[CONSISTENCY_CHECKS[1]].append(rid)
            continue
        if "".join(toks) != re.sub(r"\s+", "", ct):
            bad[CONSISTENCY_CHECKS[2]].append(rid)
        lems, proc = lm.split(), pr.split()
        if len(toks) != len(lems):
            bad[CONSISTENCY_CHECKS[3]].append(rid)
            continue
        remaining = iter(lems)
        if not all(word in remaining for word in proc):
            bad[CONSISTENCY_CHECKS[4]].append(rid)
        if any(t in LEMMA_PINS and l != LEMMA_PINS[t] for t, l in zip(toks, lems)):
            bad[CONSISTENCY_CHECKS[5]].append(rid)
        if lems.count("datum") != toks.count("datum") or proc.count("datum") > toks.count("datum"):
            bad[CONSISTENCY_CHECKS[6]].append(rid)
    return [(name, not bad[name], f"{len(frame):,} rows checked" if not bad[name]
             else f"{len(bad[name])} rows, e.g. {bad[name][:5]}") for name in CONSISTENCY_CHECKS]


def restore_pinned_lemmas(frame):
    """Token-aligned repair of lemmatized_text / processed_text (no spaCy needed).

    A position is repaired ONLY when its token is a pinned word and its stored lemma differs from the
    pin. Nothing else is touched; a row that does not meet every precondition is reported in
    `failures` and left unchanged:
      * tokens parse and have exactly one lemma each;
      * the wrong lemma occurs in processed_text exactly as often as it occurs at repaired
        positions (so no genuine use of that word can be altered, and no alignment is guessed);
      * one wrong lemma maps to one pinned lemma within the row.
    Returns (repaired copy, log, failures)."""
    out = frame.copy(deep=True)
    log, failures = [], []
    for pos, (rid, tk, lm, pr) in enumerate(zip(out[ID], out["tokens"], out["lemmatized_text"],
                                                out["processed_text"])):
        rid = int(rid)
        toks, lems = parse_tokens(tk), lm.split()
        if toks is None or len(toks) != len(lems):
            failures.append((rid, "tokens/lemmatized_text not parseable or of different length"))
            continue
        bad = [i for i, (t, l) in enumerate(zip(toks, lems)) if t in LEMMA_PINS and l != LEMMA_PINS[t]]
        if not bad:
            continue
        wrong_to_pin = {}
        for i in bad:
            wrong_to_pin.setdefault(lems[i], set()).add(LEMMA_PINS[toks[i]])
        proc = pr.split()
        problem = None
        for wrong, pins in wrong_to_pin.items():
            n_positions = sum(1 for i in bad if lems[i] == wrong)
            if len(pins) != 1:
                problem = f"lemma '{wrong}' would map to several pinned lemmas {sorted(pins)}"
            elif proc.count(wrong) != n_positions:
                problem = (f"lemma '{wrong}' occurs {proc.count(wrong)}x in processed_text but at "
                           f"{n_positions} pinned position(s)")
        if problem:
            failures.append((rid, problem))
            continue
        for i in bad:
            log.append({"id": rid, "token": toks[i], "before": lems[i], "after": LEMMA_PINS[toks[i]]})
        mapping = {wrong: next(iter(pins)) for wrong, pins in wrong_to_pin.items()}
        out.at[pos, "lemmatized_text"] = " ".join(LEMMA_PINS[toks[i]] if i in bad else l for i, l in enumerate(lems))
        out.at[pos, "processed_text"] = " ".join(mapping.get(w, w) for w in proc)
    return out, log, failures


def only_pinned_positions_changed(before, after):
    """True when `after` differs from `before` solely at token positions of pinned words."""
    for tk, l0, l1, p0, p1 in zip(before["tokens"], before["lemmatized_text"], after["lemmatized_text"],
                                  before["processed_text"], after["processed_text"]):
        if l0 == l1 and p0 == p1:
            continue
        toks, a, b = parse_tokens(tk), l0.split(), l1.split()
        if toks is None or not (len(toks) == len(a) == len(b)) or len(p0.split()) != len(p1.split()):
            return False
        if any(x != y and t not in LEMMA_PINS for t, x, y in zip(toks, a, b)):
            return False
    return True


def lemma_counts(frame, mask, token):
    counts = Counter()
    for tk, lm in zip(frame.loc[mask, "tokens"], frame.loc[mask, "lemmatized_text"]):
        toks, lems = parse_tokens(tk) or [], lm.split()
        if len(toks) == len(lems):
            counts.update(l for t, l in zip(toks, lems) if t == token)
    return counts



# ==================================================
# 7. VALIDATION
# ==================================================


def text_checks_for_changed(checks, frames, changed, cleaning, validation, nlp_done):
    for split, ids in changed.items():
        frame = frames[split]
        sub = frame[frame[ID].isin(ids)]
        if sub.empty:
            continue
        p = f"{split} (changed rows): "
        checks.add(p + "cleaned_subject = clean_text(subject)",
                   (sub["subject"].map(cleaning.clean_text) == sub["cleaned_subject"]).all())
        checks.add(p + "cleaned_body = clean_text(body)",
                   (sub["body"].map(cleaning.clean_text) == sub["cleaned_body"]).all())
        checks.add(p + "cleaned_text = cleaned_subject + ' ' + cleaned_body",
                   ((sub["cleaned_subject"] + " " + sub["cleaned_body"]).str.strip() == sub["cleaned_text"]).all())
        for name, ok in cleaning.independent_text_checks(sub, prefix=p).items():
            checks.add(name, ok)
        checks.add(p + "cleaned_text never empty", (sub["cleaned_text"].str.strip() != "").all())
        if not nlp_done:
            continue

        def parse(value):
            try:
                parsed = json.loads(value)
                ok = isinstance(parsed, list) and parsed and all(isinstance(t, str) and t.strip() for t in parsed)
                return parsed if ok else None
            except ValueError:
                return None

        parsed = sub["tokens"].map(parse)
        checks.add(p + "tokens: valid non-empty JSON arrays of non-blank strings",
                   parsed.map(lambda v: v is not None).all())
        checks.add(p + "lemmatized_text token count equals tokens count",
                   (sub["lemmatized_text"].str.split().str.len() == parsed.map(lambda v: len(v or []))).all())
        checks.add(p + "lemmatized_text/processed_text use single spaces",
                   all((sub[c] == sub[c].str.replace(r"\s+", " ", regex=True).str.strip()).all()
                       for c in ("lemmatized_text", "processed_text")))
        protected = validation.CORE_PROTECTED
        expected, found = Counter(), Counter()
        for tok_json, lem_text, proc in zip(sub["tokens"], sub["lemmatized_text"], sub["processed_text"]):
            toks, lems = json.loads(tok_json), lem_text.split()
            for tok, lem in zip(toks, lems):
                low = tok.lower()
                if validation.PLACEHOLDER_RE.fullmatch(low) or not any(ch.isalnum() for ch in low):
                    continue
                if lem in protected:
                    expected[lem] += 1
                elif low in protected:
                    expected[low] += 1
            found.update(w for w in proc.split() if w in protected)
        diff = {w: (expected[w], found[w]) for w in set(expected) | set(found) if expected[w] != found[w]}
        checks.add(p + "protected words (negation, modality, urgency) kept with exact counts", not diff,
                   f"{sum(expected.values())} tokens checked" + (f"; mismatches {diff}" if diff else ""))
        bad = {ph: (int(sub["cleaned_text"].str.count(re.escape(ph)).sum()),
                    int(sub["processed_text"].str.count(re.escape(ph)).sum()))
               for ph in validation.PLACEHOLDERS
               if sub["cleaned_text"].str.count(re.escape(ph)).sum() != sub["processed_text"].str.count(re.escape(ph)).sum()}
        checks.add(p + "anonymisation placeholders preserved", not bad, str(bad) if bad else "all counts equal")


def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def jaccard_scan(originals, corrected, changed):
    """Diagnostic only: highest token-set Jaccard between changed rows and the other split,
    before and after the correction. Not a vectoriser and not used for any decision."""
    def tokens(series):
        return [frozenset(str(v).split()) for v in series]

    rows = []
    for side, other in (("test", "train"), ("train", "test")):
        ids = changed[side]
        if not ids:
            continue
        mask_after = corrected[side][ID].isin(ids)
        mask_before = originals[side][ID].isin(ids)
        after_sets = tokens(corrected[side].loc[mask_after, "processed_text"])
        before_sets = tokens(originals[side].loc[mask_before, "processed_text"])
        other_sets = tokens(corrected[other]["processed_text"])
        id_list = corrected[side].loc[mask_after, ID].astype(int).tolist()

        def best(sets):
            result = []
            for s in sets:
                top = 0.0
                for o in other_sets:
                    if not s or not o:
                        continue
                    inter = len(s & o)
                    if inter:
                        top = max(top, inter / len(s | o))
                result.append(top)
            return result

        for rid, b, a in zip(id_list, best(before_sets), best(after_sets)):
            rows.append((side, rid, b, a))
    return rows


def run_validation(originals, corrected, changed, log, failures, cleaning, validation, preparation,
                   nlp_done, guard):
    checks = Checks()
    ids_all = {s: set(map(int, f[ID])) for s, f in corrected.items()}
    train, test = corrected["train"], corrected["test"]

    # ---- A. input and structure ----
    for s in ("train", "test"):
        checks.add(f"{s}: input row count = {EXPECTED_ROWS[s]:,}", len(originals[s]) == EXPECTED_ROWS[s],
                   f"{len(originals[s]):,} rows")
        checks.add(f"{s}: input columns = expected 31-column schema", list(originals[s].columns) == EXPECTED_COLUMNS,
                   f"{originals[s].shape[1]} columns")
        checks.add(f"{s}: corrected row count = {EXPECTED_ROWS[s]:,}", len(corrected[s]) == EXPECTED_ROWS[s],
                   f"{len(corrected[s]):,} rows")
        checks.add(f"{s}: corrected columns identical to original (names and order)",
                   list(corrected[s].columns) == list(originals[s].columns))
        checks.add(f"{s}: source_row_id unique", corrected[s][ID].is_unique)
    checks.add("Train and test share no source_row_id", not (ids_all["train"] & ids_all["test"]),
               f"{len(ids_all['train'] & ids_all['test'])} shared")
    shared_groups = set(train["group_id"]) & set(test["group_id"])
    checks.add("Train and test share no group_id", not shared_groups, f"{len(shared_groups)} shared")
    for s in ("train", "test"):
        v = corrected[s]
        checks.add(f"{s}: queue values valid", v["queue"].isin(preparation.EXPECTED_QUEUES).all())
        checks.add(f"{s}: priority values valid", v["priority"].isin(preparation.EXPECTED_PRIORITIES).all())

    # ---- B. corrections ----
    checks.add("All correction entries applied without failure", not failures,
               f"{len(failures)} failure(s)" if failures else f"{len(CORRECTIONS)} entries, {len(log)} operations")
    checks.add("Every replacement operation is logged",
               len(log) == sum(e[5] for e in CORRECTIONS),
               f"{len(log)} log rows vs {sum(e[5] for e in CORRECTIONS)} expected operations")
    still = []
    for rid, split, field, original, _, _ in CORRECTIONS:
        if original in TERMS and term_pattern(original).search(
                corrected[split].loc[corrected[split][ID] == rid, field].iloc[0]):
            still.append((split, rid, field, original))
    checks.add("No applied original expression remains in its ticket field", not still, str(still[:5]) if still else "")
    unmapped = scan_expressions(corrected, list(TERMS))
    leftovers = {s: sorted(c) for s, c in unmapped.items() if c}
    checks.add("No occurrence of an approved expression is left unmapped anywhere", not leftovers,
               str({k: v[:3] for k, v in leftovers.items()}) if leftovers else "complete")
    before_pre = scan_expressions(originals, list(PRESERVED))
    after_pre = scan_expressions(corrected, list(PRESERVED))
    checks.add("Preserved expressions are unchanged (same counts before/after)",
               all(before_pre[k] == after_pre[k] for k in PRESERVED),
               f"{sum(sum(c.values()) for c in after_pre.values())} occurrences kept")
    missing_known = [rid for _, rid in MENTIONED_MIXED_LANGUAGE_IDS
                     if not any(e[0] == rid for e in CORRECTIONS)]
    checks.add("The 3 known mixed-language tickets are covered in their actual split",
               not missing_known, str(missing_known) if missing_known else "")

    # ---- C. integrity ----
    for s in ("train", "test"):
        o, c = originals[s], corrected[s]
        checks.add(f"{s}: row order identical (source_row_id sequence)", o[ID].tolist() == c[ID].tolist())
        for col in TARGETS:
            checks.add(f"{s}: {col} labels identical", o[col].equals(c[col]))
        checks.add(f"{s}: group_id identical", o["group_id"].equals(c["group_id"]))
        checks.add(f"{s}: label_conflict_group identical", o["label_conflict_group"].equals(c["label_conflict_group"]))
        untouched = [col for col in o.columns if col not in MAY_CHANGE]
        diff_cols = [col for col in untouched if not o[col].equals(c[col])]
        checks.add(f"{s}: all metadata columns identical (only text + derived columns may differ)",
                   not diff_cols, str(diff_cols) if diff_cols else f"{len(untouched)} columns compared")
        is_changed = c[ID].isin(changed[s]).values
        same = o.loc[~is_changed].reset_index(drop=True).equals(c.loc[~is_changed].reset_index(drop=True))
        checks.add(f"{s}: unaffected records identical in every column", same,
                   f"{int((~is_changed).sum()):,} unaffected rows")
        edited = {int(r) for (sp, r) in {(e[1], e[0]) for e in CORRECTIONS} if sp == s}
        checks.add(f"{s}: rows changed = rows listed in the correction table", set(changed[s]) == edited,
                   f"{len(changed[s])} changed vs {len(edited)} listed")
        diff_edit = {col for col in EDITABLE_TEXT
                     if not o.loc[is_changed, col].equals(c.loc[is_changed, col])}
        listed_fields = {e[2] for e in CORRECTIONS if e[1] == s}
        checks.add(f"{s}: only logged fields differ in subject/body", diff_edit <= listed_fields, str(sorted(diff_edit)))

    # ---- D. text consistency of changed rows ----
    text_checks_for_changed(checks, corrected, changed, cleaning, validation, nlp_done)

    # ---- E. processed_text and overlaps ----
    if nlp_done:
        for s in ("train", "test"):
            col = corrected[s]["processed_text"]
            checks.add(f"{s}: processed_text never empty or missing",
                       bool((col.map(lambda v: isinstance(v, str) and v.strip() != "")).all()),
                       f"{int((col.astype(str).str.strip() == '').sum())} empty")
        before = set(originals["train"]["processed_text"].map(norm)) & set(originals["test"]["processed_text"].map(norm))
        after = set(train["processed_text"].map(norm)) & set(test["processed_text"].map(norm))
        checks.add("No NEW exact processed_text overlap between train and test", not (after - before),
                   f"{len(before)} overlaps before, {len(after)} after, {len(after - before)} new")
    for col in ("cleaned_text", "cleaned_body"):
        before = set(originals["train"][col].map(norm)) & set(originals["test"][col].map(norm))
        after = set(train[col].map(norm)) & set(test[col].map(norm))
        checks.add(f"No NEW exact {col} overlap between train and test", not (after - before),
                   f"{len(before)} before, {len(after)} after, {len(after - before)} new")

    residual = residual_tokens(corrected, set(TERMS) | set(PRESERVED))
    checks.add("No unreviewed German-looking token remains (stem scan)", not residual,
               "; ".join(f"{t} ({len(v)} tickets)" for t, v in sorted(residual.items())[:12]) if residual else "none",
               critical=False)

    if guard is not None:
        checks.add(f"spaCy equivalence guard: {guard['n']} unchanged rows re-processed equal their stored values",
                   not guard["bad"], describe_guard(guard))
    else:
        checks.skip("spaCy equivalence guard: unchanged rows re-processed equal their stored values",
                    "not executed (preview mode): tokens / lemmatized_text / processed_text were NOT recomputed")
    return checks, residual


# ==================================================
# 8. SAVING
# ==================================================


def write_outputs(corrected):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    text = corrected["test"].to_csv(index=False, lineterminator="\n")
    TEST_OUT.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    corrected["train"].to_csv(TRAIN_OUT, index=False, encoding="utf-8-sig", lineterminator="\n",
                              compression={"method": "gzip", "mtime": 0})


def saved_file_checks(checks, corrected):
    for split, path in (("train", TRAIN_OUT), ("test", TEST_OUT)):
        saved = read_dataset(path)
        checks.add(f"Saved {split} file: row count and columns", len(saved) == len(corrected[split])
                   and list(saved.columns) == list(corrected[split].columns), f"{len(saved):,} rows")
        checks.add(f"Saved {split} file: every column equals the validated in-memory data",
                   all(saved[c].equals(corrected[split][c]) for c in saved.columns))
    plain = TEST_OUT.stat().st_size
    checks.add("Saved test file is a plain .csv under the 25 MiB rule", plain <= SIZE_LIMIT_BYTES,
               f"{plain / 1048576:.2f} MiB")


# ==================================================
# 9. REPORT
# ==================================================


def build_report(ctx):
    checks, log, failures = ctx["checks"], ctx["log"], ctx["failures"]
    originals, changed = ctx["originals"], ctx["changed"]
    per_term = defaultdict(lambda: {"ops": 0, "tickets": set()})
    for row in log:
        per_term[row["original"]]["ops"] += 1
        per_term[row["original"]]["tickets"].add((row["split"], row["id"]))
    term_rows = []
    for surface, info in sorted(per_term.items(), key=lambda kv: (TERMS[kv[0]][1], kv[0])):
        ids = ", ".join(f"{SPLIT_TAG[s]}:{r}" for s, r in sorted(info["tickets"], key=lambda x: (x[0], x[1])))
        term_rows.append((surface, TERMS[surface][0], TERMS[surface][1], TERMS[surface][2], info["ops"],
                          len(info["tickets"]), ids))
    op_rows = [(r["id"], r["split"], r["field"], r["original"], r["replacement"], r["before"], r["after"])
               for r in sorted(log, key=lambda r: (r["split"], r["id"], r["field"], r["original"]))]
    pre = ctx["preserved_scan"]
    preserved_rows = [(k, PRESERVED[k], sum(pre[k].values()),
                       ", ".join(f"{SPLIT_TAG[s]}:{r}" for (s, r) in sorted(pre[k]))) for k in PRESERVED if pre[k]]
    residual_rows = [(t, len(v), ", ".join(f"{SPLIT_TAG[s]}:{r}" for s, r in sorted(v))[:200])
                     for t, v in sorted(ctx["residual"].items())]
    n_changed = {s: len(v) for s, v in changed.items()}
    nlp_note = ("tokens, lemmatized_text and processed_text were recomputed with the project's spaCy functions"
                if ctx["nlp_done"] else
                "**tokens, lemmatized_text and processed_text were NOT recomputed in this run (preview mode)**")
    status = checks.verdict()
    fp = ctx.get("fingerprint")
    fp_text = "\n".join(f"  * {k}: {v}" for k, v in fp.items()) if fp else "  * not captured (spaCy was not run)"
    return f"""# German-to-English Text Correction Report

**Project:** SmartTicket-NLP | **Task owner:** Hadeel | **Generated:** {ctx['started']}
**Script:** `Preprocessing/German_Text_Correction_Hadeel.py`

## 1. Objective

The datasets are meant for English support-ticket classification (targets `queue` and `priority`). The language
filter kept tickets whose content is predominantly English, but some of them still contain German words, German
product-category descriptions or German-English hybrid terms (e.g. `Smart-Türklingel`, `Anlageanalyse`). Left as
they are, these terms become rare, noisy vocabulary items. This stage translates only the clear German
expressions and re-synchronises the derived text columns of the affected tickets. Labels, groups, split
membership and row order are not touched.

## 2. Original Dataset Summary

| Dataset | File | Rows | Columns |
|---|---|---:|---:|
| Train | `{rel(TRAIN_IN)}` | {len(originals['train']):,} | {originals['train'].shape[1]} |
| Test | `{rel(TEST_IN)}` | {len(originals['test']):,} | {originals['test'].shape[1]} |

Important columns: `source_row_id`, `queue`, `priority` (targets), `group_id`, `label_conflict_group` (grouping),
`language` (original metadata), `subject`, `body`, `cleaned_subject`, `cleaned_body`, `cleaned_text`, `tokens`,
`lemmatized_text`, `processed_text` (text and derived text). Input SHA-256: train `{ctx['hash_in']['train']}`,
test `{ctx['hash_in']['test']}`.

## 3. Language Inspection Findings

`language == "de"` is the language label that came with the original data. It is **not** proof that a ticket is
German: most of those tickets are English text. The detected language (`predicted_language`, produced by the
language-filter stage) and the actual content disagree for them. Full German sentences exist in only three
tickets (train 7870, test 15751, test 28281). All other affected tickets are English text containing isolated
German nouns, compounds or hybrids. The `language` column is deliberately left unchanged for traceability; this
stage does not claim to have corrected it.

> **Source of the mapping.** The earlier inspection report (`Pasted markdown(4).md`, 233 tickets) was not
> available when this mapping was written. The mapping was derived by scanning both datasets for German
> vocabulary (umlauts, German-only tokens, vocabulary used only in `language == "de"` rows, hyphenated
> compounds, mid-sentence capitalised rare words). It therefore may differ from the 233-ticket list and must be
> reviewed against it.

## 4. Correction Methodology

* `TERMS` holds {len(TERMS)} reviewed expressions with English translation, category and confidence. `CORRECTIONS`
  is the frozen table `(source_row_id, split, field, original, replacement, count)` generated from it
  ({len(CORRECTIONS)} entries).
* Before replacing, the script checks that the ticket exists in the expected split (and not in the other), that
  the term definition matches, and that the exact whole-token pattern occurs exactly `count` times.
  Any mismatch is a recorded failure and stops the run before files are written.
* Matching is token-exact: `Maus` does not match inside `Gaming-Maus`, `WLAN` not inside `WLAN-Router`; no global
  substring replacement is used. English words and proper nouns are never in `TERMS`.
* Casing: capitalised replacements are kept, lower-case ones are capitalised only at sentence start and
  title-cased in subjects (the datasets use title-case subjects).
* No online service or translation API is used. Translations are literal, reviewed dictionary entries.
* Judgement call: `WLAN` (German abbreviation of wireless LAN) is translated to `Wi-Fi` (category
  `networking`, confidence medium). To keep the acronym instead, delete the four `WLAN` entries from `TERMS` and regenerate `CORRECTIONS` with
  `--print-mapping`.

## 5. Corrected Records

| Item | Value |
|---|---:|
| Modified training tickets | {n_changed['train']} |
| Modified testing tickets | {n_changed['test']} |
| Replacement operations | {len(log)} |
| Distinct expressions replaced | {len(per_term)} |
| Correction failures | {len(failures)} |

### 5.1 Replaced expressions

{md_table(['German / hybrid expression', 'English', 'Category', 'Confidence', 'Operations', 'Tickets', 'source_row_id (tr = train, te = test)'], [(a, b, c, d, e, f, g) for a, b, c, d, e, f, g in term_rows])}

### 5.2 Detailed correction table (every operation)

{md_table(['source_row_id', 'Split', 'Field', 'Original', 'English', 'Context before', 'Context after'], op_rows)}

## 6. Preserved and Uncertain Expressions

These were searched, counted and verified to be unchanged. They are proper nouns, product names or too uncertain
for a reliable translation.

{md_table(['Expression', 'Reason', 'Occurrences', 'Tickets'], preserved_rows)}

Residual German-looking tokens found by the stem scan that are neither translated nor in the list above
(reviewed warning list):

{md_table(['Token', 'Tickets', 'Where'], residual_rows) if residual_rows else '_None._'}

## 7. Preprocessing Synchronization

Only tickets whose `subject` or `body` changed were reprocessed; every other row keeps its stored values.

1. `cleaned_subject`, `cleaned_body`: `Text_Cleaning_Safa.clean_text` (loaded from the script file; its `main()`
   is not executed). Before relying on it, all stored cleaned columns of the input were compared with its output
   (see the validation table).
2. `cleaned_text` = `(cleaned_subject + " " + cleaned_body).strip()`, the rule used by the cleaning stage.
3. `tokens`, `lemmatized_text`, `processed_text`: `Dataset_Preparation_Hadeel.apply_nlp` with the pipeline from
   `load_spacy_pipeline()` and `build_stopword_set()` (same stopword/negation/placeholder policy). The script
   loads the file without running its `main()`, so nothing is split, grouped or overwritten.
4. {nlp_note}.
5. Guard (critical; a failure stops the run before anything is recomputed or written): {ctx['guard_text']}
6. Lemma pins {json.dumps(LEMMA_PINS)} are installed in the pipeline after the lemmatiser, so the English word
   `data` keeps the lemma `data` for every ticket of both splits, as in the original datasets.

Not recomputed (not text-derived or produced by earlier stages): `answer`, tags, `predicted_language`,
`detection_confidence`, `english_confidence`, `language_filter_category`, `filter_reason`, `detection_evidence`,
`group_id`, `label_conflict_group`.

## 8. Validation Results

**{checks.count(Checks.PASS)} PASS, {checks.count(Checks.WARNING)} WARNING, {checks.count(Checks.NOT_RUN)} NOT RUN, {checks.count(Checks.FAIL)} FAIL. Overall: {status}.**

{md_table(['Check', 'Result', 'Detail'], checks.rows())}

{ctx['near_dup_section']}

Preserving existing `group_id` values does not guarantee that no new semantic near-duplicate overlap appeared:
groups were built from the old text, and translating a term can make two tickets that differed only in that
term more similar. The checks above prove there is no new *exact* overlap; semantic similarity was not re-grouped
on purpose.

## 9. Output Files

| File | Meaning | Place it in |
|---|---|---|
| `train_Hadeel_english_corrected.csv.gz` | corrected training set, {len(originals['train']):,} rows | `Data/Processed/` |
| `test_Hadeel_english_corrected.csv` | corrected test set, {len(originals['test']):,} rows | `Data/Processed/` |
| `German_Text_Correction_Hadeel.py` | this script | `Preprocessing/` |
| `German_Text_Correction_Hadeel.md` | this report | `Reports/` |

{ctx['output_text']}

## 10. Limitations

* **Search coverage.** The German expressions were found by scanning, not by a language model; German words that
  also look like English or are in a rare spelling can be missed. The residual scan above is a safety net, not proof.
* **Ambiguous or malformed expressions** (section 6) were left unchanged on purpose; they remain as rare tokens.
* **Automatic translation risk.** Translations are literal dictionary entries. Several tickets name products
  with a translated product category (e.g. "billing plans for Projektor QuickBooks Online"), so a literal
  translation may not be the original product's real name. Entries marked medium confidence need human review.
* **`answer` and other text columns** are not translated; only `subject` and `body`.
* **Text similarity can change.** See section 8. Existing groups were kept so the split stays comparable.
* **Labels and split membership were preserved** because correcting wording does not change which department or
  priority a ticket belongs to; re-labelling, re-grouping or re-splitting would invalidate every result built on
  the original split.

## 11. Next Step

The corrected datasets are intended for a separate TF-IDF vectorization stage. That stage is not part of this work.

## Environment

* Python {platform.python_version()} on {platform.platform()}
* Packages: {json.dumps(package_versions())}
* spaCy setup used for the derived columns:
{fp_text}
"""


# ==================================================
# 9b. REVISION REPORT (written by --restore-pinned-lemmas)
# ==================================================

REVISION_BEGIN = "<!-- LEMMA-PIN-REVISION:BEGIN -->"
REVISION_END = "<!-- LEMMA-PIN-REVISION:END -->"


def lemma_drift_table(originals, previous, changed, limit=8):
    """Tokens that carry a lemma in re-processed rows that the untouched (original-environment) rows never use."""
    base, fresh = defaultdict(Counter), defaultdict(Counter)
    for split in ("train", "test"):
        keep = ~originals[split][ID].isin(changed[split])
        corrected = previous[split][previous[split][ID].isin(changed[split])]
        for df, target in ((originals[split][keep], base), (corrected, fresh)):
            for tk, lm in zip(df["tokens"], df["lemmatized_text"]):
                toks, lems = parse_tokens(tk) or [], lm.split()
                if len(toks) == len(lems):
                    for t, l in zip(toks, lems):
                        target[t][l] += 1
    rows = []
    for tok, counts in fresh.items():
        if tok in base and any(lem not in base[tok] for lem in counts):
            rows.append((tok, dict(base[tok]), dict(counts)))
    rows.sort(key=lambda r: -sum(r[2].values()))
    return rows[:limit]


def filter_agreement(originals, previous, changed):
    """Compare stopword keep/drop decisions per (token, lemma) between untouched and re-processed rows.

    processed_text is aligned to lemmatized_text greedily; returns (pairs compared, conflicting pairs,
    rows that could not be aligned). A conflict means the same token+lemma is kept in one set of rows
    and dropped in the other."""
    seen = {"base": defaultdict(lambda: [0, 0]), "fresh": defaultdict(lambda: [0, 0])}
    unaligned = 0
    for split in ("train", "test"):
        keep = ~originals[split][ID].isin(changed[split])
        sets = (("base", originals[split][keep]),
                ("fresh", previous[split][previous[split][ID].isin(changed[split])]))
        for name, df in sets:
            for tk, lm, pr in zip(df["tokens"], df["lemmatized_text"], df["processed_text"]):
                toks, lems, proc = parse_tokens(tk) or [], lm.split(), pr.split()
                if len(toks) != len(lems):
                    unaligned += 1
                    continue
                j, marks = 0, []
                for t, l in zip(toks, lems):
                    kept = j < len(proc) and proc[j] == l
                    j += kept
                    marks.append((t, l, kept))
                if j != len(proc):
                    unaligned += 1
                    continue
                for t, l, kept in marks:
                    seen[name][(t, l)][0 if kept else 1] += 1
    both = set(seen["base"]) & set(seen["fresh"])
    conflicts = [k for k in both if (seen["base"][k][0] == 0) != (seen["fresh"][k][0] == 0)
                 and (seen["base"][k][1] == 0) != (seen["fresh"][k][1] == 0)]
    return len(both), conflicts, unaligned


def write_revision_report(ctx, previous_report=None):
    """Append the root-cause analysis and the validation table of this revision to the report.

    Earlier sections are kept; only the Output SHA-256 line is refreshed and a revision notice is added."""
    originals, previous, restored = ctx["originals"], ctx["previous"], ctx["restored"]
    changed, repaired, checks = ctx["changed"], ctx["repaired"], ctx["checks"]
    old_path = Path(previous_report or REPORT)
    old = old_path.read_text(encoding="utf-8") if old_path.is_file() else "# German-to-English Text Correction Report\n"
    old = re.sub(re.escape(REVISION_BEGIN) + r".*?" + re.escape(REVISION_END) + r"\n?", "", old, flags=re.S)

    # ---- evidence, all computed from the files ----
    untouched_lemmas, corrected_lemmas = Counter(), Counter()
    untouched_tickets = 0
    for s in ("train", "test"):
        keep = ~originals[s][ID].isin(changed[s])
        untouched_lemmas += lemma_counts(originals[s], keep, "data")
        corrected_lemmas += lemma_counts(previous[s], ~keep, "data")
        untouched_tickets += int(originals[s].loc[keep, "tokens"].map(lambda t: "data" in (parse_tokens(t) or [])).sum())
    n_data_untouched = sum(untouched_lemmas.values())
    datum_in_source = {s: int(sum(previous[s][c].str.contains(r"\bdatum\b", case=False).sum()
                                  for c in ("subject", "body", "cleaned_text", "tokens")))
                       for s in ("train", "test")}
    datum_prev = {s: int(previous[s]["processed_text"].str.contains(r"\bdatum\b").sum()) for s in ("train", "test")}
    other_drift = [r for r in lemma_drift_table(originals, previous, changed) if r[0] not in LEMMA_PINS]
    irregular = {}
    for word in ("criteria", "media", "analyses", "phenomena", "indices"):
        found = Counter()
        for s_ in ("train", "test"):
            found += lemma_counts(originals[s_], ~originals[s_][ID].isin(changed[s_]), word)
        if found:
            irregular[word] = dict(found)

    pairs, conflicts, unaligned = filter_agreement(originals, previous, changed)
    token_ok = {name: sum("".join(parse_tokens(t) or ["\0"]) == re.sub(r"\s+", "", c)
                          for df in frames for t, c in zip(df["tokens"], df["cleaned_text"]))
                for name, frames in (("inputs", originals.values()), ("previous outputs", previous.values()),
                                     ("repaired outputs", restored.values()))}
    token_total_rows = sum(len(f) for f in originals.values())
    ids_match = re.search(r"differ: \[([\d, ]+)\]", old)
    guard_note, sample_data_rows = "", 0
    if ids_match:
        reported_ids = [int(x) for x in ids_match.group(1).split(",")]
        smp = guard_sample(originals, changed, size=300)
        has_data = smp["tokens"].map(lambda t: "data" in (parse_tokens(t) or []))
        first = [int(r) for r in smp.loc[has_data, ID]][:len(reported_ids)]
        guard_note = (f"The guard sample was reproduced from the script's own selection rule ({len(smp)} rows, "
                      f"{int(has_data.sum())} of them contain the token `data`). The {len(reported_ids)} ids printed in the "
                      f"report are {'exactly' if first == reported_ids else 'NOT'} the first {len(reported_ids)} sample rows that "
                      f"contain `data`; the sample rows without `data` that lie before the last printed id "
                      f"({int(((smp[ID].astype(int) <= reported_ids[-1]) & ~has_data).sum())}) were not reported.")
        sample_data_rows = int(has_data.sum())
    pkgs = re.search(r"\* Packages: (\{.*?\})", old)
    pyv = re.search(r"\* Python ([^\s]+)", old)
    env_note = (f"Python {pyv.group(1) if pyv else '?'}, {pkgs.group(1) if pkgs else 'packages not recorded'}")

    example = ""
    for s in ("train", "test"):
        if repaired[s]:
            rid = repaired[s][0]
            p = previous[s][previous[s][ID] == rid].iloc[0]
            r = restored[s][restored[s][ID] == rid].iloc[0]
            toks = parse_tokens(p["tokens"])
            i = toks.index("data")
            lo, hi = max(0, i - 4), i + 4
            lp, lr = p["lemmatized_text"].split(), r["lemmatized_text"].split()
            pp, pr = p["processed_text"].split(), r["processed_text"].split()
            k = next(j for j, (a, b) in enumerate(zip(pp, pr)) if a != b)
            example = md_table(["Stage (train ticket %d)" % rid, "Before (previous output)", "After (this revision)"], [
                ("cleaned_text", " ".join(toks[lo:hi]), " ".join(toks[lo:hi])),
                ("tokens", " ".join(toks[lo:hi]), " ".join(toks[lo:hi])),
                ("lemmatized_text", " ".join(lp[lo:hi]), " ".join(lr[lo:hi])),
                ("processed_text", " ".join(pp[max(0, k - 4):k + 4]), " ".join(pr[max(0, k - 4):k + 4])),
            ])
            break
    n_all = {s: len(originals[s]) for s in originals}
    token_total = sum(ctx["tokens_repaired"].values())

    section = f"""{REVISION_BEGIN}
## 12. Revision: `data` -> `datum` lemma defect and spaCy guard failure

**Revision run:** {ctx['started']} | **Mode:** `German_Text_Correction_Hadeel.py --restore-pinned-lemmas` (no spaCy in this run).
**Overall status of this revision: {checks.verdict()}** ({checks.count(Checks.PASS)} PASS, {checks.count(Checks.NOT_RUN)} NOT RUN, {checks.count(Checks.FAIL)} FAIL).
Sections 7 and 8 above describe the earlier run: their `126 differences` guard line and its WARNING are superseded by this section.

### 12.1 Problem 1: `data` was lemmatised as `datum`

**Established by the data**

* `datum` is not in the source text of any ticket: {datum_in_source['train']} train / {datum_in_source['test']} test hits across `subject`, `body`, `cleaned_text` and `tokens`. It exists only in `lemmatized_text` / `processed_text`, so it is a lemmatiser output, not genuine text.
* `tokens` keeps `data` in every affected ticket; only the lemma changed.
* The earlier output contained `datum` in {datum_prev['train']} train and {datum_prev['test']} test tickets, all of them among the {len(changed['train'])} + {len(changed['test'])} tickets that the correction run re-processed. The {untouched_tickets:,} untouched tickets that contain `data` still carry `data`.
* In the untouched rows (original build) the token `data` has the lemma `data` in **{untouched_lemmas.get('data', 0):,} of {n_data_untouched:,}** occurrences. In the re-processed rows it became `datum` in **{corrected_lemmas.get('datum', 0)} of {sum(corrected_lemmas.values())}** (`{dict(corrected_lemmas)}`). The choice depends on context, which is how spaCy's rule lemmatiser behaves (it uses the predicted part of speech).
* The original build did apply irregular-plural lemma rules to other words ({'; '.join(f"`{w}` -> {d}" for w, d in irregular.items()) or 'none found'}), so `data` is specifically never mapped to `datum` there.

**Not established.** Why the first build never produced `datum` could not be proven: `Dataset_Preparation_Hadeel.py` and the environment that built the datasets were not available, and spaCy could not be executed in this run. Candidate causes are a different spaCy / `en_core_web_sm` / lemma-table version, a different tagger decision, or a special case in code that was not provided. All three produce the same observable behaviour, and the fix below does not depend on which one it is.

**Fix (two parts, same rule)**

1. *Underlying logic.* `LEMMA_PINS = {json.dumps(LEMMA_PINS)}` is installed as a pipeline component right after the lemmatiser (`install_lemma_pins`, called by `load_nlp_backend`). Every ticket processed by this script, in either split, corrected or not, therefore gets `data` -> `data`, and `row_consistency` fails the run if a pinned token ever carries another lemma. The pin reproduces what the original datasets already contain, so it introduces no new convention.
2. *Existing output.* `restore_pinned_lemmas` repaired **{len(repaired['train'])} train and {len(repaired['test'])} test tickets ({ctx['tokens_repaired']['train']} + {ctx['tokens_repaired']['test']} = {token_total} tokens)**. A position is changed only if its token is `data` and its lemma is not `data`; the wrong lemma must occur in `processed_text` exactly as often as at repaired positions; otherwise the row is refused. No blanket `datum` -> `data` replacement was used.

{example}

### 12.2 Problem 2: the "126 unchanged tickets differ" guard result

* **It is 126 of a 300-row guard sample, not 126 tickets in total.** The guard was a hard stop in the docstring but `critical=False` in the code, so the run continued, re-processed the changed rows with the drifted setup and wrote a file that mixes two lemmatiser behaviours. That is a defect in the validation logic and is fixed: the guard is now critical, runs before anything is recomputed, and writes nothing when it fails.
* **The comparison itself is sound** (exact equality of the stored and re-computed values on the same `cleaned_text`), and the differences follow the rows that contain `data`. {guard_note or 'The guard sample could not be reproduced from the earlier report.'}
* **Cause (consistent with the evidence, not proven complete).** The `data` -> `datum` drift explains the printed ids and affects {corrected_lemmas.get('datum', 0) / max(1, sum(corrected_lemmas.values())):.0%} of `data` tokens in re-processed text; {sample_data_rows} of the 300 sample rows contain `data` and 126 differed. The remaining differences cannot be attributed token by token without re-running spaCy, which is why the new guard records the column and the (token, stored lemma, new lemma) of every difference.
* **Columns.** The old guard compared `tokens`, `lemmatized_text` and `processed_text` together and did not log which differed, so the column attribution for the 126 sample rows is inferred, not observed. In the re-processed tickets `tokens` holds `data` where the lemma is `datum`, i.e. tokenisation was not the changed step; the wrong lemma sits in `lemmatized_text` and, because `datum` is not a stopword, in `processed_text`.
* **Ruled out by the data.** Text normalisation (the earlier run proved `clean_text` reproduces every stored `cleaned_*` value of all {n_all['train']:,} + {n_all['test']:,} rows); stopword policy ({pairs:,} (token, lemma) pairs occur in both untouched and re-processed rows; {len(conflicts)} are kept in one and dropped in the other{' ' + str(conflicts[:5]) if conflicts else ''}; {unaligned} rows could not be aligned); tokenisation (tokens concatenate to the cleaned text in {token_ok['inputs']:,} of {token_total_rows:,} input rows, {token_ok['previous outputs']:,} previous-output rows and {token_ok['repaired outputs']:,} repaired rows, so there is no sign of a tokenisation change, although the tokenisation of untouched rows cannot be re-run without spaCy).
* **Other lemma differences seen.** {'; '.join(f"`{t}`: untouched {a} vs re-processed {b}" for t, a, b in other_drift) or 'none'}. They involve a handful of tickets, look like ordinary tagger decisions in context, and could not be classified as drift. They were left unchanged.
* **Environment.** The correction run used {env_note}. The original build environment is not recorded in any file available here, so the exact required versions are unknown. Find them in the Environment section of the Dataset_Preparation report or the original `pip freeze`, then set `REFERENCE_ENV` in the script; a mismatch then fails the run.
* **Integrity and training impact.** Labels, groups, ids and split membership were never affected. The defect only changed the lemma column of {datum_prev['train']} + {datum_prev['test']} tickets ({datum_prev['train'] / n_all['train']:.2%} of train, {datum_prev['test'] / n_all['test']:.2%} of test) and would have created a separate TF-IDF term `datum` next to `data`.

### 12.3 What changed

| Item | Change |
|---|---|
| `LEMMA_PINS`, `install_lemma_pins`, `load_nlp_backend` | `data` keeps the lemma `data` inside the spaCy pipeline |
| `nlp_equivalence_guard` | critical (FAIL), runs before any recompute or write, 1,000-row sample, records differing columns and token-level lemma differences |
| `Checks` | new status NOT RUN; an overall PASSED is impossible while a check is NOT RUN |
| `row_consistency` | cleaned text, tokens, lemmas and processed_text checked on every row of both splits |
| `reference_env_check`, `nlp_fingerprint` | spaCy, model, pipeline, lemmatiser mode and stopword hash recorded; optional reference environment |
| `--restore-pinned-lemmas` | spaCy-free, token-aligned repair of an existing corrected output |
| Data | `lemmatized_text` and `processed_text` of {len(repaired['train'])} train and {len(repaired['test'])} test tickets; nothing else |

### 12.4 Validation of this revision

{md_table(['Check', 'Result', 'Detail'], checks.rows())}

**Not verified.** The three NOT RUN rows need spaCy and the project modules. Until `German_Text_Correction_Hadeel.py` has been run, without arguments, in an environment where the guard passes, the files are repaired and consistent but not re-validated against a live pipeline.

Output SHA-256 (this revision): train `{ctx['out_hash'].get('train', '-')}`, test `{ctx['out_hash'].get('test', '-')}`.
Previous corrected files: train `{ctx['hash_prev']['train']}`, test `{ctx['hash_prev']['test']}`.
{REVISION_END}
"""
    banner = ("\n> **Revision notice.** Section 12 adds the root-cause analysis of the `data` -> `datum` lemma defect and "
              "of the spaCy guard result, and the validation of the repaired files. Where Sections 7 to 9 mention "
              "`126 differences` or the guard WARNING, Section 12 supersedes them.\n")
    head, _, rest = old.partition("\n")
    text = head + "\n" + banner + rest
    text = re.sub(r"Output SHA-256: train `[0-9a-f]{64}`, test `[0-9a-f]{64}`\.",
                  f"Output SHA-256: train `{ctx['out_hash']['train']}`, test `{ctx['out_hash']['test']}`.", text)
    text = text.rstrip("\n") + "\n\n" + section
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(f"Report: {rel(REPORT)}")


# ==================================================
# 10b. SPACY-FREE LEMMA REPAIR OF AN EXISTING CORRECTED OUTPUT  (--restore-pinned-lemmas)
# ==================================================


def restore_main(previous_paths=None, previous_report=None):
    """Repair `data -> datum` in already-corrected output files without re-running spaCy.

    Reuses the previously computed tokens/lemmas of the corrected rows, but only after proving
    that they belong to exactly the text that this script would produce, and changes only the
    pinned positions (see restore_pinned_lemmas). Everything that needs spaCy or the project
    modules is reported as NOT RUN, so the verdict can never read PASSED from this mode alone."""
    prev_train, prev_test = previous_paths or (TRAIN_OUT, TEST_OUT)
    for path in (TRAIN_IN, TEST_IN, prev_train, prev_test):
        if not Path(path).is_file():
            raise FileNotFoundError(f"File not found: {path}")
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    hash_in = {"train": sha256_of(TRAIN_IN), "test": sha256_of(TEST_IN)}
    hash_prev = {"train": sha256_of(prev_train), "test": sha256_of(prev_test)}
    originals = {"train": read_dataset(TRAIN_IN), "test": read_dataset(TEST_IN)}
    previous = {"train": read_dataset(prev_train), "test": read_dataset(prev_test)}
    checks = Checks()

    for s in ("train", "test"):
        if originals[s][ID].tolist() != previous[s][ID].tolist():
            raise RuntimeError(f"{s}: previous output does not have the input's source_row_id sequence")
    changed = {s: sorted(int(r) for r in previous[s].loc[(previous[s]["subject"] != originals[s]["subject"])
                                                        | (previous[s]["body"] != originals[s]["body"]), ID])
               for s in ("train", "test")}

    restored, log, failures = {}, [], []
    for s in ("train", "test"):
        restored[s], part_log, part_fail = restore_pinned_lemmas(previous[s])
        log += [dict(r, split=s) for r in part_log]
        failures += [(s,) + f for f in part_fail]
    repaired = {s: sorted({r["id"] for r in log if r["split"] == s}) for s in ("train", "test")}
    tokens_repaired = {s: sum(1 for r in log if r["split"] == s) for s in ("train", "test")}
    print(f"Tickets repaired: train {len(repaired['train'])} ({tokens_repaired['train']} tokens), "
          f"test {len(repaired['test'])} ({tokens_repaired['test']} tokens); failures: {len(failures)}")

    # ---- A. structure ----
    ids_all = {s: set(map(int, f[ID])) for s, f in restored.items()}
    for s in ("train", "test"):
        o, p, c = originals[s], previous[s], restored[s]
        checks.add(f"{s}: record count = {EXPECTED_ROWS[s]:,}", len(c) == EXPECTED_ROWS[s], f"{len(c):,} rows")
        checks.add(f"{s}: columns identical to input (names and order)", list(c.columns) == list(o.columns) == EXPECTED_COLUMNS)
        checks.add(f"{s}: source_row_id unique and not missing", c[ID].is_unique and not c[ID].isna().any(),
                   f"{c[ID].nunique():,} distinct ids")
        checks.add(f"{s}: row order identical to input (source_row_id sequence)", o[ID].tolist() == c[ID].tolist())
        checks.add(f"{s}: split membership identical to input (same source_row_id set)", ids_all[s] == set(map(int, o[ID])))
        for col in TARGETS + GROUP_COLUMNS:
            checks.add(f"{s}: {col} identical to input", o[col].equals(c[col]))
        untouched = [col for col in o.columns if col not in MAY_CHANGE]
        diff_cols = [col for col in untouched if not o[col].equals(c[col])]
        checks.add(f"{s}: all {len(untouched)} metadata columns identical to input", not diff_cols, str(diff_cols) if diff_cols else "")
        is_changed = c[ID].isin(changed[s]).values
        checks.add(f"{s}: {int((~is_changed).sum()):,} tickets without German correction identical to input in every column",
                   o.loc[~is_changed].reset_index(drop=True).equals(c.loc[~is_changed].reset_index(drop=True)))
        other = [col for col in c.columns if col not in ("lemmatized_text", "processed_text")]
        checks.add(f"{s}: against the previous corrected file only lemmatized_text/processed_text differ",
                   all(p[col].equals(c[col]) for col in other), f"{len(other)} other columns compared")
        diff_rows = sorted(int(r) for r in c.loc[(p["lemmatized_text"] != c["lemmatized_text"])
                                                 | (p["processed_text"] != c["processed_text"]), ID])
        checks.add(f"{s}: rows that differ from the previous corrected file = rows repaired", diff_rows == repaired[s],
                   f"{len(diff_rows)} rows")
        checks.add(f"{s}: repair touched only token positions of pinned words", only_pinned_positions_changed(p, c))
        checks.add(f"{s}: subject/body (German-to-English corrections) identical to the previously validated output",
                   p["subject"].equals(c["subject"]) and p["body"].equals(c["body"]))
    checks.add("Train and test share no source_row_id", not (ids_all["train"] & ids_all["test"]),
               f"{len(ids_all['train'] & ids_all['test'])} shared")
    shared_groups = set(restored["train"]["group_id"]) & set(restored["test"]["group_id"])
    checks.add("Train and test share no group_id", not shared_groups, f"{len(shared_groups)} shared")
    checks.add("All repairs met their preconditions", not failures, f"{len(failures)} failure(s) {failures[:3]}")

    # ---- B. the defect itself and row-level consistency (ALL rows, both splits) ----
    for s in ("train", "test"):
        n_proc = int(restored[s]["processed_text"].str.contains(r"\bdatum\b").sum())
        n_lem = int(restored[s]["lemmatized_text"].str.contains(r"\bdatum\b").sum())
        src = int(restored[s]["cleaned_text"].str.contains(r"\bdatum\b").sum())
        checks.add(f"{s}: no `datum` in processed_text/lemmatized_text (and none in the source text)",
                   n_proc == 0 and n_lem == 0 and src == 0,
                   f"processed {n_proc}, lemmatized {n_lem}, cleaned_text {src}")
        for name, ok, detail in row_consistency(restored[s]):
            checks.add(f"{s}: {name}", ok, detail)

    # ---- C. leakage ----
    for col in ("processed_text", "cleaned_text", "cleaned_body"):
        before = set(originals["train"][col].map(norm)) & set(originals["test"][col].map(norm))
        after = set(restored["train"][col].map(norm)) & set(restored["test"][col].map(norm))
        checks.add(f"No NEW exact {col} overlap between train and test", not (after - before),
                   f"{len(before)} before, {len(after)} after, {len(after - before)} new")
    checks.add("Original input files unchanged (SHA-256 before = after)",
               hash_in == {"train": sha256_of(TRAIN_IN), "test": sha256_of(TEST_IN)})

    # ---- D. checks that need spaCy / the project modules ----
    for name in ("spaCy equivalence guard: unchanged rows re-processed equal their stored values",
                 "Corrected rows re-processed with a pinned spaCy pipeline equal the repaired values"):
        checks.skip(name, "needs spaCy + en_core_web_sm: not installed in the environment of this run; "
                          "run the script without --restore-pinned-lemmas where spaCy is installed")
    checks.skip("Text_Cleaning_Safa.clean_text reproduces every cleaned_* value / Validate_Preprocessing_Hadeel checks",
                "project modules were not available in the environment of this run")

    wrote = False
    if not checks.failed:
        write_outputs(restored)
        wrote = True
        saved_file_checks(checks, restored)
        out_hash = {"train": sha256_of(TRAIN_OUT), "test": sha256_of(TEST_OUT)}
    else:
        out_hash = {}
        print("CRITICAL CHECK FAILED: no dataset was written.")

    print(f"\nPASS={checks.count('PASS')} WARNING={checks.count('WARNING')} FAIL={checks.count('FAIL')} "
          f"NOT RUN={checks.count('NOT RUN')}  Overall: {checks.verdict()}")
    for name, status, detail in checks.rows():
        if status != "PASS":
            print(f"  [{status}] {name}: {detail}")
    ctx = dict(checks=checks, log=log, failures=failures, originals=originals, previous=previous,
               restored=restored, changed=changed, repaired=repaired, tokens_repaired=tokens_repaired,
               started=started, hash_in=hash_in, hash_prev=hash_prev, out_hash=out_hash, wrote=wrote)
    if wrote:
        write_revision_report(ctx, previous_report)
    return 1 if checks.failed else 0


# ==================================================
# 10. MAIN
# ==================================================


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--restore-pinned-lemmas" in argv:
        return restore_main()
    preview = "--preview" in argv
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    for path in (TRAIN_IN, TEST_IN):
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
    hash_in = {"train": sha256_of(TRAIN_IN), "test": sha256_of(TEST_IN)}
    originals = {"train": read_dataset(TRAIN_IN), "test": read_dataset(TEST_IN)}

    if "--print-mapping" in argv:
        print_mapping(originals)
        return 0
    global CORRECTIONS
    # Rebuild mapping from the current train/test membership, never from an old split.
    CORRECTIONS = generate_corrections(originals)
    if not CORRECTIONS:
        raise RuntimeError("No reviewed German expressions found in current input datasets.")

    print("=" * 60)
    print("SMARTTICKET-NLP | GERMAN-TO-ENGLISH TEXT CORRECTION" + ("  [PREVIEW]" if preview else ""))
    print("=" * 60)

    cleaning = load_module(CLEANING_SCRIPT, "text_cleaning_safa")
    preparation = load_module(PREPARATION_SCRIPT, "dataset_preparation_hadeel")
    validation = load_module(VALIDATION_SCRIPT, "validate_preprocessing_hadeel")

    corrected, log, failures = apply_corrections(originals)
    changed = {s: sorted({int(r["id"]) for r in log if r["split"] == s}) for s in ("train", "test")}
    print(f"Tickets changed: train {len(changed['train'])}, test {len(changed['test'])}; "
          f"operations: {len(log)}; failures: {len(failures)}")
    for f in failures:
        print("CORRECTION FAILURE:", f)

    recompute_cleaning(corrected, changed, cleaning)

    guard, guard_text, nlp_done, fingerprint = None, "not executed (preview mode).", False, None
    if not preview and not failures:
        run_nlp, nlp, stopwords = load_nlp_backend(preparation)
        fingerprint = nlp_fingerprint(nlp, stopwords)
        guard = nlp_equivalence_guard(originals, changed, run_nlp)
        guard_text = describe_guard(guard)
        if guard["bad"]:
            print("NLP GUARD FAILED: " + guard_text)
            print("The installed spaCy setup does not reproduce the stored derived columns of unchanged rows.\n"
                  "Nothing is recomputed and no dataset is written: restore the environment that built the datasets.")
        else:
            recompute_nlp(corrected, changed, run_nlp)
            nlp_done = True

    checks, residual = run_validation(originals, corrected, changed, log, failures, cleaning, validation,
                                      preparation, nlp_done, guard)

    if nlp_done:
        for s in ("train", "test"):
            for name, ok, detail in row_consistency(corrected[s]):
                checks.add(f"{s}: {name}", ok, detail)
        reference_env_check(checks, fingerprint)

    # Equivalence of the cleaning function with the stored input columns (all rows).
    for s in ("train", "test"):
        o = originals[s]
        stored_ok = ((o["subject"].map(cleaning.clean_text) == o["cleaned_subject"]).all()
                     and (o["body"].map(cleaning.clean_text) == o["cleaned_body"]).all()
                     and ((o["cleaned_subject"] + " " + o["cleaned_body"]).str.strip() == o["cleaned_text"]).all())
        checks.add(f"{s}: Text_Cleaning_Safa.clean_text reproduces ALL stored cleaned_* values of the input",
                   stored_ok, f"{len(o):,} rows compared")

    near_rows = jaccard_scan(originals, corrected, changed) if nlp_done else []
    risky = [r for r in near_rows if r[3] >= NEAR_DUP_JACCARD and r[2] < NEAR_DUP_JACCARD]
    checks.add(f"Changed rows newly reaching token-set Jaccard >= {NEAR_DUP_JACCARD:.2f} with the other split",
               not risky if nlp_done else False,
               f"{len(risky)} row(s): {[(r[0], r[1]) for r in risky[:10]]}" if nlp_done
               else "not executed (needs processed_text)", critical=False)
    if nlp_done:
        top = sorted(near_rows, key=lambda r: -r[3])[:10]
        near_section = ("### Near-duplicate diagnostic (changed rows, token-set Jaccard against the other split)\n\n"
                        "Diagnostic only; it is not TF-IDF and was not used to change anything.\n\n"
                        + md_table(["Split", "source_row_id", "Max Jaccard before", "Max Jaccard after"],
                                   [(r[0], r[1], f"{r[2]:.3f}", f"{r[3]:.3f}") for r in top]))
    else:
        near_section = "_Near-duplicate diagnostic not executed (requires processed_text)._"

    wrote = False
    if not checks.failed and nlp_done and not preview:
        write_outputs(corrected)
        wrote = True
        saved_file_checks(checks, corrected)
        out_hash = {"train": sha256_of(TRAIN_OUT), "test": sha256_of(TEST_OUT)}
        output_text = ("Output SHA-256: train `%s`, test `%s`." % (out_hash["train"], out_hash["test"]))
    elif preview:
        output_text = "_Preview mode: no dataset was written._"
    else:
        output_text = "**No dataset was written because a critical check failed.**"
    checks.add("Original input files unchanged (SHA-256 before = after)",
               hash_in == {"train": sha256_of(TRAIN_IN), "test": sha256_of(TEST_IN)})

    ctx = dict(checks=checks, log=log, failures=failures, originals=originals, changed=changed,
               started=started, hash_in=hash_in, nlp_done=nlp_done, guard_text=guard_text,
               preserved_scan=scan_expressions(originals, list(PRESERVED)), residual=residual,
               near_dup_section=near_section, output_text=output_text, fingerprint=fingerprint)
    report = build_report(ctx)
    if preview:
        print(f"\nPreview: PASS={checks.count('PASS')} WARNING={checks.count('WARNING')} FAIL={checks.count('FAIL')} "
              f"NOT RUN={checks.count('NOT RUN')}")
        for name, status, detail in checks.rows():
            if status != "PASS":
                print(f"  [{status}] {name}: {detail}")
        return 1 if checks.failed else 0

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(f"\nPASS={checks.count('PASS')} WARNING={checks.count('WARNING')} FAIL={checks.count('FAIL')} "
          f"NOT RUN={checks.count('NOT RUN')}  Overall: {checks.verdict()}")
    for name, status, detail in checks.rows():
        if status != "PASS":
            print(f"  [{status}] {name}: {detail}")
    print(f"Report: {rel(REPORT)}")
    if wrote:
        print(f"Outputs: {rel(TRAIN_OUT)}, {rel(TEST_OUT)}")
    return 1 if checks.failed else 0


if __name__ == "__main__":
    if TRAIN_OUT.exists() or TEST_OUT.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite existing Rerun_Results outputs.")
    sys.exit(main())