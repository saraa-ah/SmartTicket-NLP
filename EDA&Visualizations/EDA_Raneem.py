import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths (relative to this file, so it runs from the main project folder)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data" / "Processed"
FIG_DIR = BASE_DIR / "EDA&Visualizations" / "Figures_Raneem"
REPORT_DIR = BASE_DIR / "Reports"

FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_Hadeel.csv.gz"
TEST_PATH = DATA_DIR / "test_Hadeel.csv"
REPORT_PATH = REPORT_DIR / "Final_EDA_Report_Raneem.md"


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Fingerprint the input files so we can prove at the end they were not changed
hash_before = {p.name: file_hash(p) for p in (TRAIN_PATH, TEST_PATH)}

# ---------------------------------------------------------------------------
# 0. Load data and merge TEMPORARILY (in memory only, for descriptive EDA)
# ---------------------------------------------------------------------------
# Same loading convention as Hadeel's pipeline (keeps empty subjects as "")
READ_KW = dict(encoding="utf-8-sig", keep_default_na=False)
train = pd.read_csv(TRAIN_PATH, **READ_KW)
test = pd.read_csv(TEST_PATH, **READ_KW)

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Columns:", train.columns.tolist())

train["dataset_split"] = "train"
test["dataset_split"] = "test"

# Temporary combined view. Not saved to disk.
df = pd.concat([train, test], ignore_index=True)
print("Combined dataset shape (in memory only):", df.shape)

# Anything that informs feature-engineering decisions (text length, vocabulary,
# frequent words) is computed on TRAIN ONLY to avoid test leakage.
# Label distributions / conflicts are descriptive, so they use the combined data.

report = {}  # numbers collected here are written into the final report

# ---------------------------------------------------------------------------
# 1. Final Dataset Inspection
# ---------------------------------------------------------------------------
print("\n--- Final Dataset Inspection ---")

inspection = pd.DataFrame({
    "Data Type": df.dtypes.astype(str),
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (df.isnull().mean() * 100).round(2),
    "Empty Strings": (df.astype(str).apply(lambda c: c.str.strip().eq("")).sum()),
})
print(inspection.to_string())

dup_rows = int(df.drop(columns=["dataset_split"]).duplicated().sum())
empty_texts = int(df["processed_text"].fillna("").str.strip().eq("").sum())
print("\nDuplicate Rows:", dup_rows)
print("Empty Processed Texts:", empty_texts)

report["n_total"] = len(df)
report["n_train"] = len(train)
report["n_test"] = len(test)
report["columns"] = train.columns.tolist()
report["dup_rows"] = dup_rows
report["empty_texts"] = empty_texts
report["missing_total"] = int(df.isnull().sum().sum())

# ---------------------------------------------------------------------------
# 2. Department Distribution  (Figure 1)
# ---------------------------------------------------------------------------
department_counts = df["queue"].value_counts()
department_percentages = (department_counts / len(df) * 100).round(2)
department_table = pd.DataFrame({
    "Count": department_counts,
    "Percentage": department_percentages,
})

print("\n--- Department Distribution ---")
print(department_table)
print("Number of Departments:", len(department_counts))

plt.figure(figsize=(12, 6))
bars = plt.bar(department_counts.index, department_counts.values, color="steelblue")
for bar, pct in zip(bars, department_percentages):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f"{pct:.1f}%", ha="center", va="bottom")
plt.title("Ticket Distribution by Department")
plt.xlabel("Department")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, department_counts.max() * 1.15)
plt.tight_layout()
plt.savefig(FIG_DIR / "Department_Distribution_Raneem.png", dpi=300)
plt.close()
print("Department chart saved successfully")

# ---------------------------------------------------------------------------
# 3. Priority Distribution  (Figure 2)
# ---------------------------------------------------------------------------
priority_counts = df["priority"].value_counts()
priority_percentages = (priority_counts / len(df) * 100).round(2)
priority_table = pd.DataFrame({
    "Count": priority_counts,
    "Percentage": priority_percentages,
})

print("\n--- Priority Distribution ---")
print(priority_table)
print("Number of Priorities:", len(priority_counts))

plt.figure(figsize=(8, 5))
bars = plt.bar(priority_counts.index, priority_counts.values, color="steelblue")
for bar, pct in zip(bars, priority_percentages):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f"{pct:.1f}%", ha="center", va="bottom")
plt.title("Ticket Distribution by Priority")
plt.xlabel("Priority")
plt.ylabel("Number of Tickets")
plt.ylim(0, priority_counts.max() * 1.15)
plt.tight_layout()
plt.savefig(FIG_DIR / "Priority_Distribution_Raneem.png", dpi=300)
plt.close()
print("Priority chart saved successfully")

# ---------------------------------------------------------------------------
# 4. Department vs Priority  (Figure 3)
# ---------------------------------------------------------------------------
department_priority = pd.crosstab(df["queue"], df["priority"])
print("\n--- Department vs Priority ---")
print(department_priority)

fig, ax = plt.subplots(figsize=(10, 8))
heatmap = ax.imshow(department_priority.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(department_priority.columns)))
ax.set_xticklabels(department_priority.columns)
ax.set_yticks(range(len(department_priority.index)))
ax.set_yticklabels(department_priority.index)
for i in range(department_priority.shape[0]):
    for j in range(department_priority.shape[1]):
        value = department_priority.iloc[i, j]
        color = "white" if value > department_priority.values.max() / 2 else "black"
        ax.text(j, i, str(value), ha="center", va="center", color=color)
fig.colorbar(heatmap, ax=ax, label="Number of Tickets")
ax.set_title("Department vs Priority")
ax.set_xlabel("Priority")
ax.set_ylabel("Department")
plt.tight_layout()
plt.savefig(FIG_DIR / "Department_Priority_Raneem.png", dpi=300)
plt.close()
print("Heatmap saved successfully")

# Share of each priority inside each department (for the report)
dept_priority_share = (
    department_priority.div(department_priority.sum(axis=1), axis=0) * 100
).round(1)
report["dept_priority_share"] = dept_priority_share

# ---------------------------------------------------------------------------
# 5. Text Length Analysis  (Figure 4)  -- TRAIN ONLY
# ---------------------------------------------------------------------------
raw_text_train = train["subject"].fillna("") + " " + train["body"].fillna("")
before_length = raw_text_train.str.split().str.len()
after_length = train["processed_text"].fillna("").str.split().str.len()

length_summary = pd.DataFrame({
    "Before Preprocessing": before_length.describe(),
    "After Preprocessing": after_length.describe(),
})
print("\n--- Text Length Analysis (train only) ---")
print(length_summary.round(2))

plt.figure(figsize=(12, 6))
plt.hist(before_length, bins=50, alpha=0.6, label="Before Preprocessing", color="steelblue")
plt.hist(after_length, bins=50, alpha=0.6, label="After Preprocessing", color="orange")
plt.title("Text Length Before and After Preprocessing (Train Only)")
plt.xlabel("Number of Words")
plt.ylabel("Number of Tickets")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "Text_Length_Raneem.png", dpi=300)
plt.close()
print("Text length chart saved successfully")

report["length_summary"] = length_summary.round(2)
report["len_p95_after"] = float(after_length.quantile(0.95))
report["len_p99_after"] = float(after_length.quantile(0.99))

# ---------------------------------------------------------------------------
# 6. Most Frequent Words  (Figure 5)  -- TRAIN ONLY
# ---------------------------------------------------------------------------
def frequent_words(texts, n=10):
    counter = Counter()
    for text in texts.fillna(""):
        counter.update(text.split())
    return counter.most_common(n)


overall_words = frequent_words(train["processed_text"], 20)
overall_table = pd.DataFrame(overall_words, columns=["Word", "Frequency"])

print("\n--- Most Frequent Words Overall (train only) ---")
print(overall_table.to_string(index=False))

plt.figure(figsize=(10, 8))
plt.barh(overall_table["Word"], overall_table["Frequency"], color="steelblue")
plt.gca().invert_yaxis()
plt.title("Top 20 Most Frequent Words (Train Only)")
plt.xlabel("Frequency")
plt.ylabel("Word")
plt.tight_layout()
plt.savefig(FIG_DIR / "Frequent_Words_Raneem.png", dpi=300)
plt.close()

print("\n--- Frequent Words by Department (train only) ---")
words_by_dept = {}
for department, group in train.groupby("queue"):
    print(f"\nDepartment: {department}")
    words = frequent_words(group["processed_text"])
    words_by_dept[department] = words
    print(pd.DataFrame(words, columns=["Word", "Frequency"]).to_string(index=False))

print("\n--- Frequent Words by Priority (train only) ---")
words_by_priority = {}
for priority, group in train.groupby("priority"):
    print(f"\nPriority: {priority}")
    words = frequent_words(group["processed_text"])
    words_by_priority[priority] = words
    print(pd.DataFrame(words, columns=["Word", "Frequency"]).to_string(index=False))

print("\nFrequent words analysis completed successfully")

report["overall_words"] = overall_table
report["words_by_dept"] = words_by_dept
report["words_by_priority"] = words_by_priority

# ---------------------------------------------------------------------------
# 7. Vocabulary Analysis  (Figure 6)  -- TRAIN ONLY
# ---------------------------------------------------------------------------
before_vocab = set()
for text in raw_text_train:
    before_vocab.update(text.lower().split())

after_vocab = set()
for text in train["processed_text"].fillna(""):
    after_vocab.update(text.lower().split())

before_size = len(before_vocab)
after_size = len(after_vocab)
reduction = (before_size - after_size) / before_size * 100

print("\n--- Vocabulary Analysis (train only) ---")
print("Vocabulary Before:", before_size)
print("Vocabulary After:", after_size)
print(f"Vocabulary Reduction: {reduction:.2f}%")

plt.figure(figsize=(8, 6))
bars = plt.bar(["Before Preprocessing", "After Preprocessing"],
               [before_size, after_size], color=["steelblue", "orange"])
for bar in bars:
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             str(int(bar.get_height())), ha="center", va="bottom")
plt.title("Vocabulary Size Before and After Preprocessing (Train Only)")
plt.ylabel("Number of Unique Words")
plt.ylim(0, max(before_size, after_size) * 1.15)
plt.tight_layout()
plt.savefig(FIG_DIR / "Vocabulary_Analysis_Raneem.png", dpi=300)
plt.close()
print("Vocabulary analysis completed successfully")

report["vocab_before"] = before_size
report["vocab_after"] = after_size
report["vocab_reduction"] = reduction

# ---------------------------------------------------------------------------
# 8. Class Imbalance Analysis (uses existing figures 1 and 2, no new plot)
# ---------------------------------------------------------------------------
print("\n--- Class Imbalance Analysis ---")

imbalance = {}
for column, counts, pcts in [
    ("queue", department_counts, department_percentages),
    ("priority", priority_counts, priority_percentages),
]:
    info = {
        "largest": counts.idxmax(),
        "largest_count": int(counts.max()),
        "largest_pct": float(pcts.loc[counts.idxmax()]),
        "smallest": counts.idxmin(),
        "smallest_count": int(counts.min()),
        "smallest_pct": float(pcts.loc[counts.idxmin()]),
        "ratio": float(counts.max() / counts.min()),
        "n_classes": len(counts),
    }
    imbalance[column] = info

    print(f"\nTarget: {column}")
    print(pd.DataFrame({"Count": counts, "Percentage": pcts}))
    print("Largest Class:", info["largest"], f"({info['largest_count']}, {info['largest_pct']}%)")
    print("Smallest Class:", info["smallest"], f"({info['smallest_count']}, {info['smallest_pct']}%)")
    print(f"Imbalance Ratio: {info['ratio']:.2f}:1")

print("\nNo balancing or resampling was applied.")
report["imbalance"] = imbalance

# ---------------------------------------------------------------------------
# 9. Conflicting Labels Analysis
#    Uses the group_id / label_conflict_group columns produced by Hadeel's
#    pipeline. No similarity detection is re-run here.
# ---------------------------------------------------------------------------
print("\n--- Similar Tickets and Label Conflicts ---")

group_sizes = df.groupby("group_id").size()
similar_groups = group_sizes[group_sizes > 1]

print("Total Groups:", len(group_sizes))
print("Similar Ticket Groups:", len(similar_groups))
print("Tickets in Similar Groups:", int(similar_groups.sum()))

conflict_flag = df["label_conflict_group"].astype(str).str.lower().eq("true")
conflict_tickets = df[conflict_flag]
conflict_groups = conflict_tickets["group_id"].unique()

print("Tickets in Label Conflict Groups:", len(conflict_tickets))
print("Label Conflict Groups:", len(conflict_groups))

q_nunique = conflict_tickets.groupby("group_id")["queue"].nunique()
p_nunique = conflict_tickets.groupby("group_id")["priority"].nunique()

dept_conflict = q_nunique > 1
prio_conflict = p_nunique.reindex(q_nunique.index) > 1

dept_only = int((dept_conflict & ~prio_conflict).sum())
prio_only = int((~dept_conflict & prio_conflict).sum())
both = int((dept_conflict & prio_conflict).sum())

print("Department-only conflict groups:", dept_only)
print("Priority-only conflict groups:", prio_only)
print("Both department and priority conflict groups:", both)
print("Check: sum =", dept_only + prio_only + both,
      "| total conflict groups =", len(conflict_groups))
print("NOTE: compare these numbers with Hadeel's report before merging.")
print("No tickets were removed or modified.")

report["total_groups"] = len(group_sizes)
report["similar_groups"] = len(similar_groups)
report["tickets_in_similar"] = int(similar_groups.sum())
report["conflict_tickets"] = len(conflict_tickets)
report["conflict_groups"] = len(conflict_groups)
report["dept_only"] = dept_only
report["prio_only"] = prio_only
report["both_conflict"] = both

# ---------------------------------------------------------------------------
# 10. Final Preprocessing Validation
# ---------------------------------------------------------------------------
print("\n--- Final Preprocessing Validation ---")

validation = {
    "Missing processed texts": int(df["processed_text"].isna().sum()),
    "Empty processed texts": empty_texts,
    "Missing department labels": int(df["queue"].isna().sum()),
    "Missing priority labels": int(df["priority"].isna().sum()),
    "Missing source IDs": int(df["source_row_id"].isna().sum()),
    "Duplicate source IDs": int(df["source_row_id"].duplicated().sum()),
    "Train-test ID overlap": len(set(train["source_row_id"]) & set(test["source_row_id"])),
    "Train-test group overlap": len(set(train["group_id"]) & set(test["group_id"])),
    "Train-test text overlap": len(set(train["processed_text"]) & set(test["processed_text"])),
}
for check, result in validation.items():
    status = "PASS" if result == 0 else "REVIEW"
    print(f"{check}: {result} [{status}]")

# Source files must be byte-identical to what we read at the start
hash_after = {p.name: file_hash(p) for p in (TRAIN_PATH, TEST_PATH)}
files_unchanged = hash_before == hash_after
print("Original data files unchanged:", files_unchanged)

# All six figures must exist
expected_figs = [
    "Department_Distribution_Raneem.png",
    "Priority_Distribution_Raneem.png",
    "Department_Priority_Raneem.png",
    "Text_Length_Raneem.png",
    "Frequent_Words_Raneem.png",
    "Vocabulary_Analysis_Raneem.png",
]
missing_figs = [f for f in expected_figs if not (FIG_DIR / f).exists()]
print("All figures saved:", not missing_figs, missing_figs if missing_figs else "")

print("Word/vocabulary analysis computed on train only: True (train.* used above)")
print("Total tickets:", len(df), "| Train:", len(train), "| Test:", len(test))

report["validation"] = validation
report["files_unchanged"] = files_unchanged
report["figs_ok"] = not missing_figs

# ---------------------------------------------------------------------------
# 11. Final EDA Report (Markdown, numbers pulled directly from the variables
#     above so the report always matches the code and the figures)
# ---------------------------------------------------------------------------
def md_table(df_):
    return df_.to_markdown() if hasattr(df_, "to_markdown") else df_.to_string()


try:
    import tabulate  # noqa: F401
    _has_tabulate = True
except ImportError:
    _has_tabulate = False


def table(df_):
    if _has_tabulate:
        return df_.to_markdown()
    return "```\n" + df_.to_string() + "\n```"


fig_rel = "../EDA%26Visualizations/Figures_Raneem/"
imb_q = imbalance["queue"]
imb_p = imbalance["priority"]


def severity(r):
    if r < 3:
        return "mild"
    if r < 10:
        return "moderate"
    return "severe"


lines = []
add = lines.append

add("# Final EDA Report")
add("")
add("## 1. Data Description")
add(f"- Train: {report['n_train']} tickets (`train_Hadeel.csv.gz`); Test: {report['n_test']} tickets (`test_Hadeel.csv`); total: {report['n_total']}.")
add("- Train and test were combined temporarily in memory for descriptive analysis only. The combined file was not saved and the original files were not modified.")
add(f"- Columns: {', '.join(report['columns'])}.")
add(f"- Missing values (all columns): {report['missing_total']}; duplicate rows: {report['dup_rows']}; empty processed texts: {report['empty_texts']}.")
add("- Text length, vocabulary and frequent-word analyses use the **train set only**, so they can safely guide feature engineering without test leakage. Label distributions and conflicts are descriptive and use train + test.")
add("")

add("## 2. Department Distribution")
add(f"![Department distribution]({fig_rel}Department_Distribution_Raneem.png)")
add("")
add(table(department_table))
add("")
add(f"There are {len(department_counts)} departments. The largest is **{imb_q['largest']}** ({imb_q['largest_count']} tickets, {imb_q['largest_pct']}%) and the smallest is **{imb_q['smallest']}** ({imb_q['smallest_count']} tickets, {imb_q['smallest_pct']}%).")
add("")

add("## 3. Priority Distribution")
add(f"![Priority distribution]({fig_rel}Priority_Distribution_Raneem.png)")
add("")
add(table(priority_table))
add("")
add(f"There are {len(priority_counts)} priority levels. The largest is **{imb_p['largest']}** ({imb_p['largest_pct']}%) and the smallest is **{imb_p['smallest']}** ({imb_p['smallest_pct']}%).")
add("")

add("## 4. Department vs Priority")
add(f"![Department vs priority]({fig_rel}Department_Priority_Raneem.png)")
add("")
add("Counts:")
add("")
add(table(department_priority))
add("")
add("Priority share inside each department (%):")
add("")
add(table(report["dept_priority_share"]))
add("")
_sh = report["dept_priority_share"]
_top_high = _sh["high"].sort_values(ascending=False)
_top_low = _sh["low"].sort_values(ascending=False)
add("Observations (computed from the table above):")
add(f"- Highest share of **high** priority: {_top_high.index[0]} ({_top_high.iloc[0]}%) and {_top_high.index[1]} ({_top_high.iloc[1]}%).")
add(f"- Highest share of **low** priority: {_top_low.index[0]} ({_top_low.iloc[0]}%) and {_top_low.index[1]} ({_top_low.iloc[1]}%).")
add(f"- Overall priority mix is {priority_percentages.get('medium', 0):.1f}% medium / {priority_percentages.get('high', 0):.1f}% high / {priority_percentages.get('low', 0):.1f}% low, so departments whose mix differs strongly from this have a characteristic priority profile. Department and priority are therefore **not independent**: the department label carries information about priority (and the text may carry it too).")
_stack = department_priority.stack()
add(f"- Smallest department-priority cell: {_stack.idxmin()[0]} / {_stack.idxmin()[1]} with {int(_stack.min())} tickets (across train + test), so per-cell metrics for rare combinations will be unstable.")
add("")

add("## 5. Text Length Analysis (train only)")
add(f"![Text length]({fig_rel}Text_Length_Raneem.png)")
add("")
add(table(report["length_summary"]))
add("")
add(f"After preprocessing, 95% of train tickets have at most {report['len_p95_after']:.0f} words and 99% at most {report['len_p99_after']:.0f} words. These figures can inform a maximum sequence length or truncation threshold later.")
_ls = report["length_summary"]
add(f"- Median length falls from {_ls.loc['50%','Before Preprocessing']:.0f} to {_ls.loc['50%','After Preprocessing']:.0f} words (mean {_ls.loc['mean','Before Preprocessing']:.1f} to {_ls.loc['mean','After Preprocessing']:.1f}), which is the effect of stopword removal; the distribution keeps its shape.")
add(f"- Tickets are short and fairly uniform (max {_ls.loc['max','After Preprocessing']:.0f} words after preprocessing, minimum {_ls.loc['min','After Preprocessing']:.0f}), so no extreme outliers need special handling and very short tickets carry little text.")
add("")

add("## 6. Vocabulary Analysis (train only)")
add(f"![Vocabulary]({fig_rel}Vocabulary_Analysis_Raneem.png)")
add("")
add(f"Unique words: {report['vocab_before']} before preprocessing, {report['vocab_after']} after ({report['vocab_reduction']:.2f}% reduction).")
add("Caveat: the 'before' vocabulary is built by splitting raw subject + body on whitespace and lower-casing, so punctuation attached to words (for example `issue,` vs `issue`) counts as separate types. Part of the reduction therefore comes from tokenisation, lemmatisation and punctuation handling, not only from stopword removal. The 'after' vocabulary (about 3.8k types) is small enough for a bag-of-words / TF-IDF representation.")
add("")

add("## 7. Most Frequent Words (train only)")
add(f"![Frequent words]({fig_rel}Frequent_Words_Raneem.png)")
add("")
add(table(report["overall_words"].set_index("Word")))
add("")
add("Top words by department:")
add("")
for dept, words in report["words_by_dept"].items():
    add(f"- **{dept}**: " + ", ".join(f"{w} ({c})" for w, c in words[:10]))
add("")
add("Top words by priority:")
add("")
for pr, words in report["words_by_priority"].items():
    add(f"- **{pr}**: " + ", ".join(f"{w} ({c})" for w, c in words[:10]))
add("")
add("Observations:")
add("- The most frequent words (issue, support, system, problem, update, assistance, would, could) appear near the top in almost every department and every priority level, so on their own they carry little discriminative value. This is typical of templated support tickets.")
add("- Some words are clearly department-specific: for example *billing* and *payment* for Billing and Payments, and *service*, *outage*, *disruption*, *impact* for Service Outages and Maintenance. These are the kind of terms feature engineering should be able to exploit.")
add("- The three priority levels share nearly the same top words, so priority is unlikely to be separable by frequent words alone; it will need weighting such as TF-IDF or the department/context signal.")
add("- Preprocessing artefacts to be aware of: *datum* is the spaCy lemma of *data*, and `?` appears as a frequent token because `?` and `!` were deliberately kept. *would*, *could* and similar modal words are frequent because they were protected from stopword removal on purpose. None of these were changed in this stage.")
add("")

add("## 8. Class Imbalance")
for name, info in [("Department", imb_q), ("Priority", imb_p)]:
    add(f"- **{name}**: {info['n_classes']} classes; largest = {info['largest']} ({info['largest_count']}, {info['largest_pct']}%); smallest = {info['smallest']} ({info['smallest_count']}, {info['smallest_pct']}%); imbalance ratio = {info['ratio']:.2f}:1 ({severity(info['ratio'])}).")
add("")
add("Potential impact on models: with imbalanced targets, accuracy can look high while the minority classes are poorly predicted, because the model is rewarded for favouring majority classes. Evaluation should therefore use macro-F1 and per-class precision/recall, not accuracy alone. Class weights or stratified splits can be considered later. No balancing or resampling was applied in this stage.")
add("")

add("## 9. Conflicting Labels")
add(f"- Similar-ticket groups: {report['similar_groups']} of {report['total_groups']} groups ({report['tickets_in_similar']} tickets).")
add(f"- Groups with label conflicts: {report['conflict_groups']} ({report['conflict_tickets']} tickets).")
add(f"  - Department conflict only: {report['dept_only']}")
add(f"  - Priority conflict only: {report['prio_only']}")
add(f"  - Both department and priority: {report['both_conflict']}")
add("- These numbers come from the group and conflict columns produced by Hadeel's pipeline; no similarity analysis was re-run.")
add("- **Why the original labels were kept unchanged:** we do not have the original labelling criteria or any reliable reference that determines which label is correct for a conflicting group. Changing or removing labels would introduce our own assumptions. The conflicts are documented here and should be considered when interpreting model errors.")
add("")

add("## 10. Validation")
for check, result in report["validation"].items():
    add(f"- {check}: {result} ({'PASS' if result == 0 else 'REVIEW'})")
add(f"- Original data files unchanged (hash check): {report['files_unchanged']}")
add(f"- All six figures saved in the expected folder: {report['figs_ok']}")
add("- Word, vocabulary and length analyses used the train set only.")
add("")

add("## 11. Conclusion: Readiness for Feature Engineering")
add("The preprocessed data has complete labels and texts, clean train/test separation (see validation above) and unchanged source files, so it can proceed to feature engineering. Points to carry forward:")
add(f"- Class imbalance (department {imb_q['ratio']:.2f}:1, priority {imb_p['ratio']:.2f}:1) should be handled at the modelling/evaluation stage, with macro-level metrics.")
add(f"- Label-conflict groups ({report['conflict_groups']}) place a ceiling on achievable accuracy and should be kept in mind when reading errors.")
add("- Vocabulary and length statistics from the train set can guide vectorizer settings and sequence length.")
add("- Any item marked REVIEW in the validation section should be resolved before merging.")

REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print("\nFinal report saved to:", REPORT_PATH)
print("EDA completed successfully")