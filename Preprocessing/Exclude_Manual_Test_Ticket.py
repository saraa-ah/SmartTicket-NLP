"""Apply the approved manual exclusion of source_row_id 9697 from Test only."""
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Rerun_Results" / "Data" / "Processed"
SOURCE = DATA / "test_Hadeel_english_corrected.csv"
OUTPUT = DATA / "test_Hadeel_model_ready.csv"
REPORT = ROOT / "Rerun_Results" / "Reports" / "Preprocessing" / "Manual_Test_Exclusion_9697.md"
ID = "source_row_id"
TICKET = "9697"

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    if not SOURCE.is_file(): raise FileNotFoundError(SOURCE)
    if OUTPUT.exists() or REPORT.exists(): raise FileExistsError("Refusing to overwrite existing manual-exclusion outputs.")
    df=pd.read_csv(SOURCE, dtype={ID:str}, low_memory=False)
    if ID not in df: raise KeyError(f"Missing {ID}")
    ids=df[ID].astype(str)
    matches=int(ids.eq(TICKET).sum())
    if matches != 1: raise ValueError(f"Expected exactly one ticket {TICKET}; found {matches}")
    before=len(df); removed=df.loc[ids.eq(TICKET)].iloc[0]
    result=df.loc[~ids.eq(TICKET)].copy()
    if len(result)!=before-1: raise AssertionError("Exactly one row must be removed")
    if result[ID].astype(str).eq(TICKET).any(): raise AssertionError("9697 remains in Test")
    if result[ID].duplicated().any(): raise AssertionError("Duplicate IDs in final Test")
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(OUTPUT,index=False,encoding="utf-8-sig",lineterminator="\n")
    saved=pd.read_csv(OUTPUT,dtype={ID:str},low_memory=False)
    if len(saved)!=before-1 or saved[ID].astype(str).eq(TICKET).any(): raise AssertionError("Saved output validation failed")
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text(
        "# Manual Test Exclusion Record\n\n"
        "- Decision: approved manual exclusion of one ticket from the held-out Test set.\n"
        f"- Ticket identifier: `{TICKET}` (`{ID}`).\n"
        "- Scope: Test only; Train and Stage 3 source data are unchanged.\n"
        "- Timing: after Stage 4 grouped split and German text correction, before preprocessing validation and Feature Engineering.\n"
        "- Rationale: documented manual risk-control decision after review of the known similar ticket pair; the pair did not meet the frozen Stage 4 direct-link thresholds, so this exclusion is an explicit manual exception, not an outcome of automatic grouping or a change to its thresholds.\n"
        f"- Rows before: {before:,}.\n- Rows removed: 1.\n- Rows after: {len(saved):,}.\n"
        f"- Input SHA-256: `{sha256(SOURCE)}`.\n- Output SHA-256: `{sha256(OUTPUT)}`.\n"
        "- Validation: PASS; exactly one matching row removed, no other row intentionally modified.\n", encoding="utf-8")
    print(f"Manual exclusion PASS: {before:,} -> {len(saved):,}; removed {TICKET}")
    print(f"Output: {OUTPUT}\nReport: {REPORT}")

if __name__ == "__main__": main()
