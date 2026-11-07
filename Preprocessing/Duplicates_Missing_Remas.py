from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

INPUT_FILE = PROJECT_DIR / "Data" / "english_candidates.csv"
OUTPUT_FILE = PROJECT_DIR / "Data" / "Duplicates_Missing_Processed.csv"
REPORT_FILE = PROJECT_DIR / "Reports" / "Duplicates_Missing_Report.md"

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File not found: {INPUT_FILE}")
    
    df = pd.read_csv(INPUT_FILE)
    rows_before = len(df)
    print("Rows before processing:", rows_before)

    df=df.replace(r'^\s*$', pd.NA,regex=True)

    missing_before = df.isna().sum()
    print("\nMissing values before processing:")
    print(missing_before)

    duplicate_rows = int(df.duplicated().sum())
    print("Duplicate rows:", duplicate_rows)

    df = df.drop_duplicates().copy()
    rows_after_duplicates = len(df)

    required_columns = ["body", "subject", "answer"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")
        
    missing_body = int(df["body"].isna().sum())
    df = df.dropna(subset=["body"]).copy()
    missing_subject = int(df["subject"].isna().sum())
    missing_answer = int(df["answer"].isna().sum())
    df["subject"] = df["subject"].fillna("")
    df["answer"] = df["answer"].fillna("")

    missing_after = df.isna().sum()
    rows_after = len(df)
    print("\nMissing values after processing:")
    print(missing_after)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    missing_before_table ="\n".join([f"|{column}|{count}|"for column, count in missing_before.items()])
    missing_after_table ="\n".join([f"|{column}|{count}|"for column, count in missing_after.items()])

    report = f"""
    
PART 2: DUPLICATES & MISSING VALUES Report"\n\n"
Purpose,"","\n\n" 
To ensure data quality and integrity by detecting and removing fully duplicate rows to prevent data leakage 
and biased model performance, and to handle missing value in core text columns (bode, subject, answer) .
This step is guarantees that only comlete and clean records are passed to the next stage of the NLP pipeline, 
enabling accurate text preprocessing and reliable model training.

Dataset Summary
|Metric|Value|
|---|---|
|Rows before processing:| {rows_before}|
|Duplicate rows found:| {duplicate_rows}|
|Rows after removing duplicates:| {rows_after_duplicates}|
|Rows after processing:| {rows_after}|


Missing values before Processing:
|Coulumn|Missing Values|
|---|---|
|Missing values before:{missing_before_table}|


Missing Values Details:
|Coulumn|Missing Values|
|---|---| 
|Missing body values: {missing_body}|
|Missing subject values: {missing_subject}|
|Missing answer values: {missing_answer}|


Missing values after Processing:
|Coulumn|Missing Values|
|---|---|
|Missing values after:{missing_after_table}|

 Method and limitations
  Method:The following methodology was applied to handle duplicate records and missing values in the dataset.
 -Duplicate Detection "\n"
 Duplicate rows are identified based on exact matching across all columns using df.duplicated().
 The first occurrence of each record is retained, while additional identical rows are counted as duplicates."\n"
 -Handling Empty and Whitespace Values "\n"
 Cells containing only whitespace characters, such as spaces or tabs, are converted into missing values."\n"
 -Handling Missing Values in Body"\n"
 The number of missing values in the body column is calculated. Rows with missing body values are
 then removed because this column contains the main ticket text required for subsequent text-processing stages."\n"
 -Handling Missing Values in Subject "\n"
 Missing values in the subject column are replaced with empty strings ("") instead of removing the entire records. 
 This helps preserve the remaining information in the dataset."\n"
 -Handling Missing Values in Answer "\n"
 Missing values in the answer column are also replaced with empty strings ("") to preserve
 records that may contain other useful information."\n"
 -Saving the Processed Data "\n"
 The processed dataset is saved as a new CSV file. 
 A Markdown report is also generated to document the cleaning operations and their results."\n"
  #limitations"\n"
 -Whitespace Handling: Only cells containing whitespace characters without actual content
   are treated as missing values."\n"
 -Empty String Replacement: Replacing missing subject and answer values with empty strings does 
 not recover the original missing information."\n"
 -Other Columns: Missing values in other columns are not directly handled in this 
 stage and may remain in the processed dataset."\n"
 -Scope of Processing: This stage focuses only on duplicate detection and missing-value handling. 
 Advanced text-cleaning operations, such as tokenization and text normalization, are not included."\n"

Output Files"\n"
 This stage generates two  main output files:"\n"
 Processed Dataset:"\n"
 File name: Duplicates_Missing_Processed.csv "\n"
 Location: Data folder "\n"

 Processing Report:"\n"
 File name: Duplicates_Missing_Report.md"\n"
 Location: Reports folder "\n"

 
In conclusion"\n"
 the Duplicates and Missing Values stage successfully
 applies essential data-cleaning operations to the SmartTicket-NLP dataset."\n"
 The process identifies and removes completely duplicated records, removes rows that do not contain
 the main ticket text, and replaces missing values in the subject and answer columns with empty strings."\n"
 Finally, the cleaned dataset is saved as a new CSV file, and a Markdown report is generated to 
 document the operations and their results."\n"
 This stage provides a cleaner and more organized dataset that can be used in the next stages of the NLP project."\n"

"""
    REPORT_FILE.write_text(report, encoding="utf-8")
    print("\nProcessing completed successfully!")
    print("Output:", OUTPUT_FILE)
    print("Report:", REPORT_FILE)

if __name__ == "__main__":
    main()