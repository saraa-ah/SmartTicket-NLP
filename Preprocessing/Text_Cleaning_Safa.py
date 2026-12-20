"""
SmartTicket-NLP | Stage 3: Text Cleaning

Input:
    Data/Processed/duplicates_missing_processed.csv

Outputs:
    Data/Processed/text_cleaning_processed.csv.gz
    Reports/text_cleaning_report.md

Run:
    python Preprocessing/Text_Cleaning_Safa.py

Requires:
    pandas

Cleaning operations (in order):
    1. Case folding
    2. HTML line-break tag removal using BR_RE (<br\\s*/?>)
    3. URL removal
    4. Email address removal
    5. Literal escaped newline / carriage return / tab removal
       (including double-escaped forms such as \\\\n)
    6. Actual newline / carriage return / tab normalization
    7. Whitespace normalization and trimming

Intentionally preserved:
    punctuation, digits, technical terms, error codes, negation words,
    anonymization placeholders (<email>, <name>, <tel_num>, <acc_num>).

Tokenization, Lemmatization, Stemming, and Stopword Removal
are deferred to the next stage.
"""

from pathlib import Path
import hashlib
import re
import pandas as pd


# ==================================================
# 1. PROJECT PATHS AND CONSTANTS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT / "Rerun_Results" / "Data" / "Processed"
    / "duplicates_missing_processed_Remas.csv"
)

OUTPUT = (
    ROOT / "Rerun_Results" / "Data" / "Processed"
    / "text_cleaning_processed_Safa.csv.gz"
)

REPORT = ROOT / "Rerun_Results" / "Reports" /"Preprocessing"/ "text_cleaning_report.md"

TEXT_COLUMNS = ("subject", "body")
LABEL_COLUMNS = ("queue", "priority")

NEW_COLUMNS = (
    "cleaned_subject",
    "cleaned_body",
    "cleaned_text"
)

PLACEHOLDERS = ("<email>", "<name>", "<tel_num>", "<acc_num>")
PRESERVED_PUNCTUATION = "?!,.-_/'"
# ==================================================
# 2. REGULAR EXPRESSIONS (used by cleaning only)
# ==================================================

BR_RE = re.compile(r"<br\s*/?>")

URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+"
)

EMAIL_RE = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
)

# One or more backslashes followed by n, r or t.
# Handles single, double and longer escaped forms.
ESCAPED_WHITESPACE_RE = re.compile(r"\\+[nrt]")

SPACE_RE = re.compile(r"\s+")


# ==================================================
# 3. TEXT CLEANING FUNCTION
#    IMPORTANT: Cleaning behavior intentionally unchanged.
# ==================================================

def clean_text(value):

    if value is None or pd.isna(value):
        return ""

    text = str(value).casefold()

    text = BR_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)

    # Remove literal escaped newline, carriage return and tab.
    text = ESCAPED_WHITESPACE_RE.sub(" ", text)

    # Normalize actual newline, carriage return and tab.
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\t", " ")

    # Normalize all whitespace and trim.
    text = SPACE_RE.sub(" ", text).strip()

    return text


# ==================================================
# 4. INDEPENDENT VALIDATION HELPERS
#    Plain string operations; no cleaning regexes.
# ==================================================

def has_bad_whitespace_or_control(text):
    for ch in set(text):
        if ch != " " and (
            ch.isspace() or ord(ch) < 32 or ord(ch) == 127
        ):
            return True
    return False


def has_email_like_token(text):
    for token in text.split(" "):
        at = token.find("@")
        if 0 < at < len(token) - 1 and "." in token[at + 1:]:
            return True
    return False


def has_url_like_text(text):
    return (
        "http://" in text
        or "https://" in text
        or "www." in text
    )


def has_escape_residue(text):
    """Return True if literal escaped whitespace sequences remain."""
    return (
        "\\n" in text
        or "\\r" in text
        or "\\t" in text
    )


def strip_escape_sequences_plain(text):
    """
    Independently remove runs of backslashes followed by n, r or t.
    Other backslashes are preserved.
    """
    out = []
    i = 0
    size = len(text)

    while i < size:
        if text[i] == "\\":
            j = i
            while j < size and text[j] == "\\":
                j += 1

            if j < size and text[j] in ("n", "r", "t"):
                # Drop the entire backslash run and the following letter.
                i = j + 1
            else:
                # Preserve ordinary backslashes.
                out.append(text[i:j])
                i = j
        else:
            out.append(text[i])
            i += 1

    return "".join(out)


def strip_br_tags_plain(text):
    """
    Independently remove tags accepted by BR_RE: <br>, optional
    whitespace before an optional slash, then >. This intentionally
    does not accept a space after the slash (for example, <br/ >).
    """
    out = []
    i = 0
    size = len(text)

    while i < size:
        if text.startswith("<br", i):
            j = i + 3
            while j < size and text[j].isspace():
                j += 1

            if j < size and text[j] == "/":
                j += 1

            if j < size and text[j] == ">":
                i = j + 1
                continue

        out.append(text[i])
        i += 1

    return "".join(out)


def content_signature(text):
    """Remove whitespace so only non-whitespace content is compared."""
    return "".join(text.split())


def expected_signature(raw_subject, raw_body):
    """
    Independently re-derive expected content using plain string operations:
    casefold, remove <br> tags accepted by BR_RE, remove backslash runs
    followed by n/r/t, preserve unrelated backslashes, then remove whitespace.
    """
    text = (raw_subject + " " + raw_body).casefold()
    text = strip_br_tags_plain(text)
    text = strip_escape_sequences_plain(text)

    return content_signature(text)


def independent_text_checks(frame, prefix=""):
    """
    Checks on cleaned columns that do not use the cleaning regexes.
    """
    results = {}

    for col in NEW_COLUMNS:
        s = frame[col]

        results[f"{prefix}{col}: all values are strings"] = bool(
            s.map(lambda v: isinstance(v, str)).all()
        )

        results[
            f"{prefix}{col}: no escaped \\n \\r \\t residue"
        ] = bool(
            not s.map(has_escape_residue).any()
        )

        results[f"{prefix}{col}: no newline/CR/tab (actual)"] = bool(
            not s.map(
                lambda t: "\n" in t or "\r" in t or "\t" in t
            ).any()
        )

        results[
            f"{prefix}{col}: only plain spaces as whitespace"
        ] = bool(
            not s.map(has_bad_whitespace_or_control).any()
        )

        results[f"{prefix}{col}: no double spaces"] = bool(
            not s.map(lambda t: "  " in t).any()
        )

        results[f"{prefix}{col}: no leading/trailing space"] = bool(
            s.map(lambda t: t == t.strip(" ")).all()
        )

        results[f"{prefix}{col}: already case-folded"] = bool(
            s.map(lambda t: t == t.casefold()).all()
        )

        results[f"{prefix}{col}: no <br> tags"] = bool(
            not s.map(lambda t: "<br" in t).any()
        )

        results[f"{prefix}{col}: no URLs"] = bool(
            not s.map(has_url_like_text).any()
        )

        results[f"{prefix}{col}: no email addresses"] = bool(
            not s.map(has_email_like_token).any()
        )

    return results


# ==================================================
# 5. UNIT TESTS FOR clean_text AND VALIDATOR CONSISTENCY
# ==================================================

def run_unit_tests():

    B = "\\"

    cases = [
        # Literal escaped sequences
        ("literal newline", f"hello{B}nworld", "hello world"),
        ("literal CR", f"hello{B}rworld", "hello world"),
        ("literal tab", f"hello{B}tworld", "hello world"),
        ("literal CRLF", f"a{B}r{B}nb", "a b"),
        ("repeated literal newlines",
         f"Dear Team,{B}n{B}nI need help",
         "dear team, i need help"),
        ("literal escape at start", f"{B}nhello", "hello"),
        ("literal escape at end", f"hello{B}n", "hello"),
        ("literal escape glued to next word", f"a{B}nnext", "a next"),

        # Double / triple escaped
        ("double-escaped newline", f"a{B}{B}nb", "a b"),
        ("double-escaped CRLF",
         f"a{B}{B}r{B}{B}nb", "a b"),
        ("triple-escaped tab", f"a{B}{B}{B}tb", "a b"),

        # Actual control characters
        ("actual newline", "a\nb", "a b"),
        ("actual CRLF", "a\r\nb", "a b"),
        ("actual tab", "a\tb", "a b"),
        ("mixed literal and actual",
         f"a{B}n\nb\t{B}tc", "a b c"),

        # Whitespace
        ("repeated spaces", "a    b", "a b"),
        ("leading/trailing", "   a b   ", "a b"),
        ("non-breaking space", "a\u00a0\u00a0b", "a b"),
        ("only whitespace", " \n\t ", ""),

        # Empty / missing / non-string
        ("empty string", "", ""),
        ("None", None, ""),
        ("NaN", float("nan"), ""),
        ("integer", 123, "123"),

        # HTML line breaks
        ("br", "a<br>b", "a b"),
        ("br self-closing", "a<br/>b", "a b"),
        ("br spaced", "a<br />b", "a b"),
        ("br uppercase", "a<BR>b", "a b"),
        ("br repeated", "a<br><br>b", "a b"),
        ("br at ends", "<br>a<br>", "a"),
        ("br space before closing angle", "a<br >b", "a b"),
        ("br multiple spaces before slash", "a<br  />b", "a b"),
        ("br newline before slash", "a<br\n/>b", "a b"),
        ("br slash followed by space is not accepted",
         "a<br/ >b", "a<br/ >b"),

        # Placeholders
        ("email placeholder", "Mail <EMAIL> now", "mail <email> now"),
        ("name placeholder", "Hi <NAME>,", "hi <name>,"),
        ("tel placeholder", "Call <TEL_NUM>.", "call <tel_num>."),
        ("acc placeholder", "Account <ACC_NUM>!", "account <acc_num>!"),
        ("placeholder next to br",
         "<name><br><tel_num>", "<name> <tel_num>"),

        # URLs / emails
        ("https url", "see https://x.com/a?b=1 now", "see now"),
        ("www url", "go to www.example.org/path now", "go to now"),
        ("email address", "mail john.doe@example.com please", "mail please"),
        ("bare domain kept", "using monday.com daily",
         "using monday.com daily"),

        # Technical content
        ("error code", "Error 0x80070005 (E-404)!",
         "error 0x80070005 (e-404)!"),
        ("punctuation", "Why? Urgent! don't re-try_it /var/log, ok.",
         "why? urgent! don't re-try_it /var/log, ok."),
        ("numbers", "Order 12345, 3.14 and v2.0-rc1",
         "order 12345, 3.14 and v2.0-rc1"),
        ("negations", "CANNOT login, NOT working, won't load, no access",
         "cannot login, not working, won't load, no access"),

        # Case folding
        ("casefold", "Straße ABC", "strasse abc"),
    ]

    failures = []
    assertions = 0

    # Main cleaning and idempotence tests.
    for name, raw, expected in cases:
        got = clean_text(raw)
        assertions += 1

        if got != expected:
            failures.append((name, raw, expected, got))

        once = clean_text(raw)
        twice = clean_text(once)
        assertions += 1

        if twice != once:
            failures.append((name + " (idempotence)", raw, once, twice))

    # Ordinary backslashes must remain unchanged.
    extra = [
        ("Windows-like path", f"c:{B}users{B}bob"),
        ("regex token", f"regex {B}d+ ok"),
        ("trailing backslash", f"x{B}"),
        ("multiple ordinary backslashes", f"a{B}{B}{B}b"),
    ]

    for name, raw in extra:
        got = clean_text(raw)
        assertions += 1

        if got != raw.casefold():
            failures.append((name, raw, raw.casefold(), got))

    # Validator consistency tests. URL/email cases are excluded because
    # their removal is intentional and is handled by separate checks.
    consistency_count = 0

    for name, raw, _expected in cases:
        if not isinstance(raw, str):
            continue

        folded = raw.casefold()

        if has_url_like_text(folded) or "@" in folded:
            continue

        expected = expected_signature(raw, "")
        got = content_signature(clean_text(raw))
        assertions += 1
        consistency_count += 1

        if expected != got:
            failures.append((
                name + " (validator consistency)",
                raw,
                expected,
                got
            ))

    for name, raw in extra:
        expected = expected_signature(raw, "")
        got = content_signature(clean_text(raw))
        assertions += 1
        consistency_count += 1

        if expected != got:
            failures.append((
                name + " (validator consistency)",
                raw,
                expected,
                got
            ))

    if failures:
        for failure in failures:
            print(
                f"UNIT TEST FAILED: {failure[0]}\n"
                f"  input   : {failure[1]!r}\n"
                f"  expected: {failure[2]!r}\n"
                f"  got     : {failure[3]!r}"
            )

        raise AssertionError(
            f"{len(failures)} unit test(s) failed."
        )

    return assertions


# ==================================================
# 6. INPUT VALIDATION
# ==================================================

def validate_input(df):

    required = set(
        TEXT_COLUMNS
        + LABEL_COLUMNS
        + ("source_row_id",)
    )

    missing = sorted(required.difference(df.columns))

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")

    if df["source_row_id"].isna().any():
        raise ValueError("source_row_id contains missing values.")

    if not df["source_row_id"].is_unique:
        raise ValueError("source_row_id contains duplicate values.")

    blank = df[list(TEXT_COLUMNS)].apply(
        lambda col: col.astype(str).str.strip().eq("")
    )

    if blank.all(axis=1).any():
        raise ValueError("Some tickets have no subject or body.")

    blank_labels = df[list(LABEL_COLUMNS)].apply(
        lambda col: col.astype(str).str.strip().eq("")
    )

    if blank_labels.any().any():
        raise ValueError("Queue or priority contains empty values.")

    existing = [col for col in NEW_COLUMNS if col in df.columns]

    if existing:
        raise ValueError(
            f"Input already contains cleaned columns: {existing}"
        )


# ==================================================
# 7. SMALL UTILITIES
# ==================================================

def get_file_size_mib(path):
    return path.stat().st_size / (1024 * 1024)


def sha256_of(path):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def read_csv_safely(path, **extra):
    # Keep every source column as text. This prevents pandas from parsing
    # and reformatting floating-point metadata during a pass-through stage.
    # Callers may explicitly override dtype if numeric parsing is required.
    extra.setdefault("dtype", str)

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False,
        keep_default_na=False,
        **extra
    )


def report_checks(title, checks):

    print(f"\n{title}:")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    failures = [name for name, ok in checks.items() if not ok]

    if failures:
        raise AssertionError(f"{title} failed: {failures}")


def table_rows(checks):
    return "\n".join(
        f"| {name} | {'PASS' if ok else 'FAIL'} |"
        for name, ok in checks.items()
    )


# ==================================================
# 8. MAIN PROCESSING
# ==================================================

def main():

    print("=" * 55)
    print("SMARTTICKET-NLP | STAGE 3: TEXT CLEANING")
    print("=" * 55)

    # Unit tests run before any data is processed.
    unit_test_count = run_unit_tests()
    print(f"\nUnit tests: {unit_test_count} assertions PASS")

    if not INPUT.is_file():
        raise FileNotFoundError(f"Input file not found: {INPUT}")

    df = read_csv_safely(INPUT)

    validate_input(df)

    original = df.copy(deep=True)
    original_columns = list(df.columns)
    original_count = len(df)

    print(f"\nInput rows: {original_count:,}")
    print(f"Original columns: {len(original_columns)}")

    # ==================================================
    # 9. CLEAN SUBJECT AND BODY
    # ==================================================

    for col in TEXT_COLUMNS:
        df[f"cleaned_{col}"] = df[col].map(clean_text)

    df["cleaned_text"] = (
        df["cleaned_subject"] + " " + df["cleaned_body"]
    ).str.strip()

    cleaned_columns = list(NEW_COLUMNS)

    # ==================================================
    # 10. PROCESSING VALIDATION
    # ==================================================

    expected_combined = (
        df["cleaned_subject"] + " " + df["cleaned_body"]
    ).str.strip()

    checks = {
        "Row count preserved":
            len(df) == original_count,

        "Original columns preserved":
            df[original_columns].equals(original),

        "Source IDs unchanged":
            df["source_row_id"].equals(original["source_row_id"]),

        "Queue labels unchanged":
            df["queue"].equals(original["queue"]),

        "Priority labels unchanged":
            df["priority"].equals(original["priority"]),

        "Exactly three columns added":
            (
                len(df.columns) == len(original_columns) + 3
                and list(df.columns[-3:]) == cleaned_columns
            ),

        "No empty combined texts":
            df["cleaned_text"].ne("").all(),

        "cleaned_text equals cleaned_subject + cleaned_body":
            df["cleaned_text"].equals(expected_combined),
    }

    checks.update(independent_text_checks(df))

    # Independent content-preservation check.
    mismatched_rows = []
    skipped_url_email_rows = 0

    for rid, subj, body, cleaned in zip(
        df["source_row_id"],
        original["subject"],
        original["body"],
        df["cleaned_text"],
    ):
        raw_joined = (subj + " " + body).casefold()

        if has_url_like_text(raw_joined) or "@" in raw_joined:
            skipped_url_email_rows += 1
            continue

        if expected_signature(subj, body) != content_signature(cleaned):
            mismatched_rows.append(rid)

    checks["Content preserved (independent re-derivation)"] = (
        not mismatched_rows
    )

    # Placeholder counts must be preserved per row.
    placeholder_ok = True

    for placeholder in PLACEHOLDERS:
        before = (
            original["subject"].str.casefold().map(
                lambda text: text.count(placeholder)
            )
            + original["body"].str.casefold().map(
                lambda text: text.count(placeholder)
            )
        )

        after = (
            df["cleaned_subject"].map(
                lambda text: text.count(placeholder)
            )
            + df["cleaned_body"].map(
                lambda text: text.count(placeholder)
            )
        )

        if not before.equals(after):
            placeholder_ok = False

    checks["Anonymization placeholders preserved"] = placeholder_ok

    # Every '<' not belonging to a <br> tag must remain.
    angle_ok = True

    for col in TEXT_COLUMNS:
        folded = original[col].str.casefold()

        before = folded.map(
            lambda text: text.count("<") - text.count("<br")
        )

        after = df[f"cleaned_{col}"].map(
            lambda text: text.count("<")
        )

        if not before.equals(after):
            angle_ok = False

    checks["Non-<br> angle-bracket tokens preserved"] = angle_ok

    # Preserved punctuation counts, excluding <br> tags and
    # rows containing URLs/emails (which are intentionally removed).
    punct_ok = True

    for col in TEXT_COLUMNS:
        for char in PRESERVED_PUNCTUATION:

            def stripped(text):
                return strip_br_tags_plain(text.casefold())

            before = original[col].map(stripped)
            after = df[f"cleaned_{col}"]

            no_url_email = ~original[col].str.casefold().map(
                lambda text: has_url_like_text(text) or "@" in text
            )

            if not before[no_url_email].map(
                lambda text: text.count(char)
            ).equals(
                after[no_url_email].map(
                    lambda text: text.count(char)
                )
            ):
                punct_ok = False

    checks["Punctuation ? ! , . - _ / ' preserved"] = punct_ok

    report_checks("Processing Validation", checks)

    # ==================================================
    # 11. SAVE COMPRESSED DATASET
    # ==================================================

    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Rerun output already exists; use a fresh Rerun_Results folder.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
        compression={
            "method": "gzip",
            "compresslevel": 9,
            "mtime": 0
        }
    )

    print("\nCompressed dataset saved successfully.")

    # ==================================================
    # 12. SAVED FILE VALIDATION
    # ==================================================

    saved = read_csv_safely(OUTPUT, compression="gzip")
    fresh_input = read_csv_safely(INPUT)

    # Compare original columns as text to detect formatting changes
    # that numeric comparisons could otherwise hide.
    saved_text = read_csv_safely(
        OUTPUT,
        compression="gzip",
        dtype=str
    )

    input_text = read_csv_safely(
        INPUT,
        dtype=str
    )

    save_checks = {
        "Saved row count":
            len(saved) == len(df),

        "Saved column names":
            list(saved.columns) == list(df.columns),

        "Saved Source IDs":
            saved["source_row_id"].equals(
                fresh_input["source_row_id"]
            ),

        "Saved Queue labels":
            saved["queue"].equals(fresh_input["queue"]),

        "Saved Priority labels":
            saved["priority"].equals(fresh_input["priority"]),

        "All original columns saved (vs fresh input read)":
            saved[original_columns].equals(fresh_input),

        "Original columns identical as raw text (dtype=str)":
            saved_text[original_columns].equals(input_text),

        "Saved cleaned subject":
            saved["cleaned_subject"].equals(df["cleaned_subject"]),

        "Saved cleaned body":
            saved["cleaned_body"].equals(df["cleaned_body"]),

        "Saved cleaned text":
            saved["cleaned_text"].equals(df["cleaned_text"]),

        "Saved file has no empty cleaned_text":
            saved["cleaned_text"].ne("").all(),
    }

    save_checks.update(
        independent_text_checks(saved, prefix="Saved ")
    )

    report_checks("Saved File Validation", save_checks)

    # ==================================================
    # 13. FILE SIZE VALIDATION
    # ==================================================

    file_size = get_file_size_mib(OUTPUT)

    print("\nFile Size Information:")
    print(f"Compressed file size: {file_size:.2f} MiB")

    if file_size <= 25:
        size_status = "Within GitHub web upload limit"
        print("Size Check: PASS")
    elif file_size <= 100:
        size_status = "Use Git from VS Code"
        print("Size Check: WARNING")
    else:
        size_status = "Exceeds normal GitHub Git limit"
        print("Size Check: FAILED")

    # ==================================================
    # 14. GENERATE REPORT
    # ==================================================

    empty_original_subjects = int(
        original["subject"].str.strip().eq("").sum()
    )

    empty_cleaned_subjects = int(
        df["cleaned_subject"].eq("").sum()
    )

    empty_cleaned_bodies = int(
        df["cleaned_body"].eq("").sum()
    )

    br_tags = int(
        sum(
            original[col].str.casefold().map(
                lambda text: text.count("<br")
            ).sum()
            for col in TEXT_COLUMNS
        )
    )

    br_rows = int(
        (
            original["subject"].str.casefold().str.contains(
                "<br", regex=False
            )
            | original["body"].str.casefold().str.contains(
                "<br", regex=False
            )
        ).sum()
    )

    escaped_rows = int(
        (
            original["subject"].map(has_escape_residue)
            | original["body"].map(has_escape_residue)
        ).sum()
    )

    placeholder_lines = "\n".join(
        f"| `{placeholder}` | "
        + str(
            int(
                (
                    original["subject"].str.casefold().map(
                        lambda text: text.count(placeholder)
                    )
                    + original["body"].str.casefold().map(
                        lambda text: text.count(placeholder)
                    )
                ).sum()
            )
        )
        + " | "
        + str(
            int(
                (
                    df["cleaned_subject"].map(
                        lambda text: text.count(placeholder)
                    )
                    + df["cleaned_body"].map(
                        lambda text: text.count(placeholder)
                    )
                ).sum()
            )
        )
        + " |"
        for placeholder in PLACEHOLDERS
    )

    input_hash = sha256_of(INPUT)
    output_hash = sha256_of(OUTPUT)

    report = f"""# Text Cleaning Report

**Project:** SmartTicket-NLP

**Stage:** 3 — Text Cleaning

**Input:** `Data/Processed/duplicates_missing_processed.csv`

**Output:** `Data/Processed/text_cleaning_processed.csv.gz`

## Dataset Overview

| Metric | Value |
|---|---:|
| Input Rows | {original_count:,} |
| Output Rows | {len(df):,} |
| Original Columns | {len(original_columns)} |
| Output Columns | {len(df.columns)} |
| Added Columns | {len(NEW_COLUMNS)} |
| Removed Rows | {original_count - len(df)} |
| Empty Original Subjects | {empty_original_subjects:,} |
| Empty Cleaned Subjects | {empty_cleaned_subjects:,} |
| Empty Cleaned Bodies | {empty_cleaned_bodies:,} |
| Rows With Literal Escape Sequences (input) | {escaped_rows:,} |
| Rows With HTML Line-Break Tags (input) | {br_rows:,} |
| HTML Line-Break Tags Replaced | {br_tags:,} |
| Compressed File Size | {file_size:.2f} MiB |

Empty subjects are kept as empty strings. `cleaned_text` is built from
subject and body, so no row has empty `cleaned_text`.

## Cleaning Operations

Operations are applied in this order to `subject` and `body`:

1. Case folding.
2. HTML line-break tag replacement: tags matching `<br\\s*/?>` are
   replaced with a space. This includes `<br>`, `<br >`, `<br/>`,
   `<br />` and `<br  />`; a space after the slash is not accepted.
3. URL removal.
4. Email address removal.
5. Literal escaped newline, carriage return, and tab removal,
   including double-escaped forms such as `\\\\n`. The complete
   backslash run and following letter are replaced with a space.
6. Actual newline, carriage return, and tab normalization.
7. Whitespace normalization and trimming.

Then `cleaned_text` is created from `cleaned_subject` and `cleaned_body`.

Intentionally preserved:

- Punctuation (`? ! , . - _ / '`), digits, technical terms and error codes.
- Negation words (no stopword removal is performed).
- Anonymization placeholders (`<email>`, `<name>`, `<tel_num>`,
  `<acc_num>`) and other non-`<br>` angle-bracket tokens.
- Ordinary backslashes that are not part of escaped `\\n`, `\\r`
  or `\\t` sequences.
- Original text columns, `source_row_id`, `queue` and `priority`.
- No rows removed; no duplicate or missing-value processing repeated.

Known limitations:

- Bare domain names such as `monday.com` are kept (not treated as URLs).
- Paragraph boundaries are not retained (they become single spaces).
- Any backslash run followed by `n`, `r` or `t` is treated as an
  escaped whitespace sequence. This can affect a hypothetical Windows
  path such as `c:\\temp`, where `\\t` is interpreted as a tab
  escape. Other backslashes are intentionally preserved.
- Validation checks for leftover escaped `\\n`, `\\r` and `\\t`
  sequences; it does not require all backslashes to be absent.

## Placeholder Preservation

| Placeholder | Occurrences Before | Occurrences After |
|---|---:|---:|
{placeholder_lines}

## New Columns

- `cleaned_subject`
- `cleaned_body`
- `cleaned_text`

## Deferred Operations

The following operations are deferred to the next preprocessing stage:

- Tokenization
- Lemmatization
- Stemming
- Optional Stopword Removal

## Unit Tests

{unit_test_count} assertions ran and passed before data processing.
They cover the cleaning cases, idempotence, ordinary backslash
preservation, and consistency between the independent expected-content
validator and `clean_text()`. URL/email cases are excluded from the
validator-consistency comparison because their removal is intentional.

## Processing Validation

Checks below are independent of the cleaning regular expressions.
They use plain string operations and verify that no escaped `\\n`,
`\\r` or `\\t` residue remains while allowing unrelated backslashes.
The content-preservation check re-derives expected text from raw input
and compares it with cleaned text for every row without a URL or email
({skipped_url_email_rows:,} rows skipped because URLs and emails are
removed on purpose).

| Check | Result |
|---|---|
{table_rows(checks)}

## Saved File Validation

The saved file is re-read and compared with a fresh read of the input.
Original columns are also compared as text (`dtype=str`) to detect
changes in their textual representations.

| Check | Result |
|---|---|
{table_rows(save_checks)}

## File Size Validation

**Compressed Size:** {file_size:.2f} MiB

**GitHub Status:** {size_status}

## Reproducibility

The file is written with `\\n` line endings (independent of the
operating system) and a fixed gzip timestamp. All CSV columns are read as
text (`dtype=str`) so floating-point metadata is not parsed and reformatted
during this pass-through stage. The saved original columns are compared
with the input as raw text. Re-running with the same input and compatible
pandas/zlib versions should produce the same output bytes. The CSV is
saved with a UTF-8 BOM; read it with `encoding="utf-8-sig"`.

| File | SHA-256 |
|---|---|
| Input CSV | `{input_hash}` |
| Output (compressed) | `{output_hash}` |

## Modeling Notes

Use `cleaned_text` as an optional input for subsequent NLP feature engineering.

The `source_row_id` column is preserved for tracking purposes only.

The `queue` and `priority` columns remain unchanged and will be used
as target labels.

Do not use `answer` as a predictive input if it contains information
generated after ticket handling.

If stopword removal is applied later, do not remove negation words.

Compare preprocessing choices using validation data before model selection.

## Final Status

**Unit Tests: PASSED**

**Text Cleaning: PASSED**

**Data Preservation: PASSED**

**Saved File Validation: PASSED**
"""

    REPORT.write_text(report, encoding="utf-8")

    # ==================================================
    # 15. FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 55)
    print("STAGE 3 TEXT CLEANING: COMPLETED")
    print("=" * 55)

    print(f"Rows preserved: {len(df):,}")
    print(f"Original columns: {len(original_columns)}")
    print(f"Output columns: {len(df.columns)}")
    print(f"Added columns: {len(NEW_COLUMNS)}")
    print(f"<br> tags replaced: {br_tags:,}")
    print(f"Rows with escaped whitespace sequences: {escaped_rows:,}")
    print(f"Compressed file size: {file_size:.2f} MiB")
    print(f"Input SHA-256: {input_hash}")
    print(f"Output SHA-256: {output_hash}")

    print(f"\nOutput: {OUTPUT}")
    print(f"Report: {REPORT}")
    print("\nAll validations: PASS")


if __name__ == "__main__":
    main()
