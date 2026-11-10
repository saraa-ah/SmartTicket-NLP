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
    2. HTML line-break tag removal (<br>, <br/>, <br />)
    3. URL removal
    4. Email address removal
    5. Literal escaped newline / carriage return / tab removal
       (including double-escaped forms such as \\\\n)
    6. Actual newline / carriage return / tab normalization
    7. Whitespace normalization and trimming

Intentionally preserved:
    punctuation, digits, technical terms, error codes, negation words,
    and anonymization placeholders (<email>, <name>, <tel_num>, <acc_num>).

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
    ROOT / "Data" / "Processed"
    / "duplicates_missing_processed.csv"
)

OUTPUT = (
    ROOT / "Data" / "Processed"
    / "text_cleaning_processed.csv.gz"
)

REPORT = ROOT / "Reports" / "text_cleaning_report.md"

TEXT_COLUMNS = ("subject", "body")
LABEL_COLUMNS = ("queue", "priority")

NEW_COLUMNS = (
    "cleaned_subject",
    "cleaned_body",
    "cleaned_text"
)

# Anonymization placeholders that must survive cleaning untouched.
PLACEHOLDERS = ("<email>", "<name>", "<tel_num>", "<acc_num>")

# Characters whose presence is intentionally preserved.
PRESERVED_PUNCTUATION = "?!,.-_/'"

# Plain-string forms of HTML line breaks, used ONLY by the independent
# validation (the cleaning itself uses BR_RE below).
BR_VARIANTS = ("<br>", "<br/>", "<br />")


# ==================================================
# 2. REGULAR EXPRESSIONS (used by cleaning only)
# ==================================================

# <br>, <br/>, <br />  (case already folded; tolerant of extra spaces)
BR_RE = re.compile(r"<br\s*/?>")

URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+"
)

EMAIL_RE = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
)

# One or more backslashes followed by n, r or t.
# Handles single (\n) and double-escaped (\\n, \\\n ...) sequences,
# so no stray backslash is left behind.
ESCAPED_WHITESPACE_RE = re.compile(r"\\+[nrt]")

SPACE_RE = re.compile(r"\s+")


# ==================================================
# 3. TEXT CLEANING FUNCTION
# ==================================================

def clean_text(value):

    if value is None or pd.isna(value):
        return ""

    text = str(value).casefold()

    # HTML line breaks become spaces (placeholders such as <email>
    # are NOT touched because they are not <br> tags).
    text = BR_RE.sub(" ", text)

    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)

    # Remove literal escaped newline, carriage return, tab
    text = ESCAPED_WHITESPACE_RE.sub(" ", text)

    # Remove actual newline, carriage return, tab
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\t", " ")

    # Normalize whitespace (also handles NBSP, U+2028, etc.)
    text = SPACE_RE.sub(" ", text).strip()

    return text


# ==================================================
# 4. UNIT TESTS FOR clean_text (run before any data)
# ==================================================

def run_unit_tests():

    B = "\\"  # a single backslash character

    cases = [
        # ---- literal escaped sequences ----
        ("literal newline", f"hello{B}nworld", "hello world"),
        ("literal CR", f"hello{B}rworld", "hello world"),
        ("literal tab", f"hello{B}tworld", "hello world"),
        ("literal CRLF", f"a{B}r{B}nb", "a b"),
        ("repeated literal newlines", f"Dear Team,{B}n{B}nI need help",
         "dear team, i need help"),
        ("literal escape at start", f"{B}nhello", "hello"),
        ("literal escape at end", f"hello{B}n", "hello"),
        ("literal escape glued to next word", f"a{B}nnext", "a next"),

        # ---- double / triple escaped ----
        ("double-escaped newline", f"a{B}{B}nb", "a b"),
        ("double-escaped CRLF", f"a{B}{B}r{B}{B}nb", "a b"),
        ("triple-escaped tab", f"a{B}{B}{B}tb", "a b"),

        # ---- actual control characters ----
        ("actual newline", "a\nb", "a b"),
        ("actual CRLF", "a\r\nb", "a b"),
        ("actual tab", "a\tb", "a b"),
        ("mixed literal and actual", f"a{B}n\nb\t{B}tc", "a b c"),

        # ---- whitespace ----
        ("repeated spaces", "a    b", "a b"),
        ("leading/trailing", "   a b   ", "a b"),
        ("non-breaking space", "a\u00a0\u00a0b", "a b"),
        ("only whitespace", " \n\t ", ""),

        # ---- empty / missing / non-string ----
        ("empty string", "", ""),
        ("None", None, ""),
        ("NaN", float("nan"), ""),
        ("integer", 123, "123"),

        # ---- HTML line breaks ----
        ("br", "a<br>b", "a b"),
        ("br self-closing", "a<br/>b", "a b"),
        ("br spaced", "a<br />b", "a b"),
        ("br uppercase", "a<BR>b", "a b"),
        ("br repeated", "a<br><br>b", "a b"),
        ("br at ends", "<br>a<br>", "a"),

        # ---- placeholders preserved ----
        ("email placeholder", "Mail <EMAIL> now", "mail <email> now"),
        ("name placeholder", "Hi <NAME>,", "hi <name>,"),
        ("tel placeholder", "Call <TEL_NUM>.", "call <tel_num>."),
        ("acc placeholder", "Account <ACC_NUM>!", "account <acc_num>!"),
        ("placeholder next to br", "<name><br><tel_num>",
         "<name> <tel_num>"),

        # ---- URLs / emails ----
        ("https url", "see https://x.com/a?b=1 now", "see now"),
        ("www url", "go to www.example.org/path now", "go to now"),
        ("email address", "mail john.doe@example.com please",
         "mail please"),
        ("bare domain kept", "using monday.com daily",
         "using monday.com daily"),

        # ---- technical content preserved ----
        ("error code", "Error 0x80070005 (E-404)!",
         "error 0x80070005 (e-404)!"),
        ("punctuation", "Why? Urgent! don't re-try_it /var/log, ok.",
         "why? urgent! don't re-try_it /var/log, ok."),
        ("numbers", "Order 12345, 3.14 and v2.0-rc1",
         "order 12345, 3.14 and v2.0-rc1"),
        ("negations", "CANNOT login, NOT working, won't load, no access",
         "cannot login, not working, won't load, no access"),

        # ---- case folding ----
        ("casefold", "Straße ABC", "strasse abc"),
    ]

    failures = []

    for name, raw, expected in cases:
        got = clean_text(raw)
        if got != expected:
            failures.append((name, raw, expected, got))

    # Idempotence: cleaning twice must equal cleaning once.
    for name, raw, _ in cases:
        once = clean_text(raw)
        if clean_text(once) != once:
            failures.append((name + " (idempotence)", raw, once,
                            clean_text(once)))

    if failures:
        for f in failures:
            print(f"UNIT TEST FAILED: {f[0]}\n"
                  f"  input   : {f[1]!r}\n"
                  f"  expected: {f[2]!r}\n"
                  f"  got     : {f[3]!r}")
        raise AssertionError(
            f"{len(failures)} unit test(s) failed."
        )

    return len(cases) * 2  # each case runs a cleaning + idempotence check


# ==================================================
# 5. INDEPENDENT VALIDATION HELPERS
#    (plain string operations, NOT the cleaning regexes)
# ==================================================

def has_bad_whitespace_or_control(text):
    # Only the plain space is allowed. Any other whitespace
    # (tab, newline, CR, NBSP, U+2028 ...) or control character fails.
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
    return ("http://" in text or "https://" in text or "www." in text)


def content_signature(text):
    # Remove every whitespace character so only content remains.
    return "".join(text.split())


def expected_signature(raw_subject, raw_body):
    """
    Independent re-derivation of what the cleaned text must contain,
    using only str.replace / str.split (no regex):
    casefold, drop <br> variants, drop \\n \\r \\t escapes and any
    leftover backslashes, then drop all whitespace.
    """
    text = (raw_subject + " " + raw_body).casefold()

    for tag in BR_VARIANTS:
        text = text.replace(tag, "")

    for esc in ("\\n", "\\r", "\\t"):
        text = text.replace(esc, "")

    text = text.replace("\\", "")

    return content_signature(text)


def independent_text_checks(frame, prefix=""):
    """
    Checks on the three cleaned columns that do not use
    ESCAPED_WHITESPACE_RE, URL_RE, EMAIL_RE, BR_RE or SPACE_RE.
    """
    results = {}

    for col in NEW_COLUMNS:
        s = frame[col]

        results[f"{prefix}{col}: all values are strings"] = bool(
            s.map(lambda v: isinstance(v, str)).all()
        )
        results[f"{prefix}{col}: no backslash"] = bool(
            not s.map(lambda t: "\\" in t).any()
        )
        results[f"{prefix}{col}: no newline/CR/tab (actual)"] = bool(
            not s.map(
                lambda t: "\n" in t or "\r" in t or "\t" in t
            ).any()
        )
        results[f"{prefix}{col}: only plain spaces as whitespace"] = bool(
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
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    if df["source_row_id"].isna().any():
        raise ValueError(
            "source_row_id contains missing values."
        )

    if not df["source_row_id"].is_unique:
        raise ValueError(
            "source_row_id contains duplicate values."
        )

    # Whitespace-only values count as empty.
    blank = df[list(TEXT_COLUMNS)].apply(
        lambda col: col.astype(str).str.strip().eq("")
    )

    if blank.all(axis=1).any():
        raise ValueError(
            "Some tickets have no subject or body."
        )

    blank_labels = df[list(LABEL_COLUMNS)].apply(
        lambda col: col.astype(str).str.strip().eq("")
    )

    if blank_labels.any().any():
        raise ValueError(
            "Queue or priority contains empty values."
        )

    existing = [
        col for col in NEW_COLUMNS
        if col in df.columns
    ]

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

    failures = [n for n, ok in checks.items() if not ok]

    if failures:
        raise AssertionError(
            f"{title} failed: {failures}"
        )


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

    # ---- unit tests first: fail fast before touching data ----
    unit_test_count = run_unit_tests()
    print(f"\nUnit tests: {unit_test_count} assertions PASS")

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Input file not found: {INPUT}"
        )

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
        df["cleaned_subject"]
        + " "
        + df["cleaned_body"]
    ).str.strip()

    cleaned_columns = list(NEW_COLUMNS)

    # ==================================================
    # 10. PROCESSING VALIDATION
    # ==================================================

    expected_combined = (
        df["cleaned_subject"]
        + " "
        + df["cleaned_body"]
    ).str.strip()

    checks = {

        "Row count preserved":
            len(df) == original_count,

        "Original columns preserved":
            df[original_columns].equals(original),

        "Source IDs unchanged":
            df["source_row_id"].equals(
                original["source_row_id"]
            ),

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

    # Independent text checks (no cleaning regexes involved).
    checks.update(independent_text_checks(df))

    # Content-preservation check: re-derive the expected content with
    # plain string operations and compare with the cleaned text.
    # Rows containing URLs or emails are excluded because those are
    # removed on purpose.
    mismatched_rows = []
    skipped_url_email_rows = 0

    for rid, subj, body, cleaned in zip(
        df["source_row_id"],
        original["subject"],
        original["body"],
        df["cleaned_text"],
    ):
        raw_joined = (subj + " " + body).casefold()

        if (
            has_url_like_text(raw_joined)
            or "@" in raw_joined
        ):
            skipped_url_email_rows += 1
            continue

        if expected_signature(subj, body) != content_signature(cleaned):
            mismatched_rows.append(rid)

    checks["Content preserved (independent re-derivation)"] = (
        not mismatched_rows
    )

    # Placeholders must be preserved exactly (counts per row).
    placeholder_ok = True

    for ph in PLACEHOLDERS:
        before = (
            original["subject"].str.casefold().map(lambda t: t.count(ph))
            + original["body"].str.casefold().map(lambda t: t.count(ph))
        )
        after = (
            df["cleaned_subject"].map(lambda t: t.count(ph))
            + df["cleaned_body"].map(lambda t: t.count(ph))
        )
        if not before.equals(after):
            placeholder_ok = False

    checks["Anonymization placeholders preserved"] = placeholder_ok

    # Every '<' that was not part of a <br> tag must still exist.
    angle_ok = True

    for col in TEXT_COLUMNS:
        folded = original[col].str.casefold()
        before = folded.map(
            lambda t: t.count("<") - t.count("<br")
        )
        after = df[f"cleaned_{col}"].map(lambda t: t.count("<"))
        if not before.equals(after):
            angle_ok = False

    checks["Non-<br> angle-bracket tokens preserved"] = angle_ok

    # Preserved punctuation counts, excluding the characters that
    # appear inside <br> tags and rows with URLs/emails.
    punct_ok = True

    for col in TEXT_COLUMNS:
        for ch in PRESERVED_PUNCTUATION:

            def stripped(t):
                t = t.casefold()
                for tag in BR_VARIANTS:
                    t = t.replace(tag, "")
                return t

            before = original[col].map(stripped)
            after = df[f"cleaned_{col}"]

            no_url = ~original[col].str.casefold().map(
                lambda t: has_url_like_text(t) or "@" in t
            )

            if not (
                before[no_url].map(lambda t: t.count(ch)).equals(
                    after[no_url].map(lambda t: t.count(ch))
                )
            ):
                punct_ok = False

    checks["Punctuation ? ! , . - _ / ' preserved"] = punct_ok

    report_checks("Processing Validation", checks)

    # ==================================================
    # 11. SAVE COMPRESSED DATASET
    # ==================================================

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
    #     (compared against a fresh re-read of the input file,
    #      not only against in-memory objects)
    # ==================================================

    saved = read_csv_safely(OUTPUT, compression="gzip")
    fresh_input = read_csv_safely(INPUT)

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
                lambda t: t.count("<br")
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
            original["subject"].str.contains("\\", regex=False)
            | original["body"].str.contains("\\", regex=False)
        ).sum()
    )

    placeholder_lines = "\n".join(
        f"| `{ph}` | "
        + str(
            int(
                (
                    original["subject"].str.casefold().map(
                        lambda t: t.count(ph)
                    )
                    + original["body"].str.casefold().map(
                        lambda t: t.count(ph)
                    )
                ).sum()
            )
        )
        + " | "
        + str(
            int(
                (
                    df["cleaned_subject"].map(lambda t: t.count(ph))
                    + df["cleaned_body"].map(lambda t: t.count(ph))
                ).sum()
            )
        )
        + " |"
        for ph in PLACEHOLDERS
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
2. HTML line-break tag replacement: `<br>`, `<br/>` and `<br />`
   are replaced with a space (new in this version).
3. URL removal.
4. Email address removal.
5. Literal escaped newline, carriage return, and tab removal,
   including double-escaped forms such as `\\\\n` (the backslash
   run is removed together with the letter, so no stray backslash
   remains).
6. Actual newline, carriage return, and tab normalization.
7. Whitespace normalization and trimming.

Then `cleaned_text` is created from `cleaned_subject` and `cleaned_body`.

Intentionally preserved:

- Punctuation (`? ! , . - _ / '`), digits, technical terms and error codes.
- Negation words (no stopword removal is performed).
- Anonymization placeholders (`<email>`, `<name>`, `<tel_num>`,
  `<acc_num>`) and any other non-`<br>` angle-bracket token.
- Original text columns, `source_row_id`, `queue` and `priority`.
- No rows removed; no duplicate or missing-value processing repeated.

Known limitations:

- Bare domain names such as `monday.com` are kept (not treated as URLs).
- Paragraph boundaries are not retained (they become single spaces).
- Any backslash followed by `n`, `r` or `t` is treated as an escape
  sequence, including in a hypothetical Windows path such as `c:\\temp`.
  The dataset contains no such paths (the independent check below would
  fail if any backslash remained).

## Placeholder Preservation

| Placeholder | Occurrences Before | Occurrences After |
|---|---:|---:|
{placeholder_lines}

## New Columns

- `cleaned_subject`
- `cleaned_body`
- `cleaned_text`

## Deferred Operations

The following operations are deferred
to the next preprocessing stage:

- Tokenization
- Lemmatization
- Stemming
- Optional Stopword Removal

## Unit Tests

{unit_test_count} assertions on `clean_text` ran and passed before any data was processed.
They cover literal `\\n`, `\\r` and `\\t`, double and triple-escaped
sequences, actual newline, carriage return and tab characters, mixed
sequences, repeated, leading and trailing whitespace, non-breaking space,
empty, `None`, NaN and non-string input, `<br>` variants, placeholders,
URLs, emails, bare domains, error codes, numbers, punctuation, negations,
case folding, and idempotence (cleaning twice equals cleaning once).

## Processing Validation

Checks below are independent of the cleaning regular expressions: they use
plain string operations (`in`, `count`, `replace`, `split`, `isspace`).
The content-preservation check re-derives the expected text from the raw
input and compares it with the cleaned text for every row that has no URL
or email ({skipped_url_email_rows:,} rows skipped because URLs and emails
are removed on purpose).

| Check | Result |
|---|---|
{table_rows(checks)}

## Saved File Validation

The saved file is re-read and compared with a fresh read of the input file
(not only with in-memory objects).

| Check | Result |
|---|---|
{table_rows(save_checks)}

## File Size Validation

**Compressed Size:** {file_size:.2f} MiB

**GitHub Status:** {size_status}

## Reproducibility

The file is written with `\\n` line endings (independent of the operating
system) and a fixed gzip timestamp, so re-running the script on the same
input with the same pandas/zlib versions produces identical bytes. The CSV is saved with a UTF-8 BOM; read it with
`encoding="utf-8-sig"`.

| File | SHA-256 |
|---|---|
| Input CSV | `{input_hash}` |
| Output (compressed) | `{output_hash}` |

## Modeling Notes

Use `cleaned_text` as an optional input
for subsequent NLP feature engineering.

The `source_row_id` column is preserved
for tracking purposes only.

The `queue` and `priority` columns remain
unchanged and will be used as target labels.

Do not use `answer` as a predictive input
if it contains information generated
after ticket handling.

If stopword removal is applied later, do not remove negation words.

Compare preprocessing choices using
validation data before model selection.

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
    print(f"Compressed file size: {file_size:.2f} MiB")

    print(f"\nOutput: {OUTPUT}")
    print(f"Report: {REPORT}")

    print("\nAll validations: PASS")


if __name__ == "__main__":
    main()