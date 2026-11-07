
    
PART 2: DUPLICATES & MISSING VALUES Report"

"
Purpose,"","

" 
To ensure data quality and integrity by detecting and removing fully duplicate rows to prevent data leakage 
and biased model performance, and to handle missing value in core text columns (bode, subject, answer) .
This step is guarantees that only comlete and clean records are passed to the next stage of the NLP pipeline, 
enabling accurate text preprocessing and reliable model training.

Dataset Summary
|Metric|Value|
|---|---|
|Rows before processing:| 19371|
|Duplicate rows found:| 0|
|Rows after removing duplicates:| 19371|
|Rows after processing:| 19371|


Missing values before Processing:
|Coulumn|Missing Values|
|---|---|
|Missing values before:|subject|2634|
|body|0|
|answer|6|
|type|0|
|queue|0|
|priority|0|
|language|0|
|version|0|
|tag_1|0|
|tag_2|6|
|tag_3|73|
|tag_4|1950|
|tag_5|9293|
|tag_6|15388|
|tag_7|18082|
|tag_8|19049|
|source_row_id|0|
|predicted_language|0|
|detection_confidence|0|
|english_confidence|0|
|language_filter_category|0|
|filter_reason|0|
|detection_evidence|0||


Missing Values Details:
|Coulumn|Missing Values|
|---|---| 
|Missing body values: 0|
|Missing subject values: 2634|
|Missing answer values: 6|


Missing values after Processing:
|Coulumn|Missing Values|
|---|---|
|Missing values after:|subject|0|
|body|0|
|answer|0|
|type|0|
|queue|0|
|priority|0|
|language|0|
|version|0|
|tag_1|0|
|tag_2|6|
|tag_3|73|
|tag_4|1950|
|tag_5|9293|
|tag_6|15388|
|tag_7|18082|
|tag_8|19049|
|source_row_id|0|
|predicted_language|0|
|detection_confidence|0|
|english_confidence|0|
|language_filter_category|0|
|filter_reason|0|
|detection_evidence|0||

 Method and limitations
  Method:The following methodology was applied to handle duplicate records and missing values in the dataset.
 -Duplicate Detection "
"
 Duplicate rows are identified based on exact matching across all columns using df.duplicated().
 The first occurrence of each record is retained, while additional identical rows are counted as duplicates."
"
 -Handling Empty and Whitespace Values "
"
 Cells containing only whitespace characters, such as spaces or tabs, are converted into missing values."
"
 -Handling Missing Values in Body"
"
 The number of missing values in the body column is calculated. Rows with missing body values are
 then removed because this column contains the main ticket text required for subsequent text-processing stages."
"
 -Handling Missing Values in Subject "
"
 Missing values in the subject column are replaced with empty strings ("") instead of removing the entire records. 
 This helps preserve the remaining information in the dataset."
"
 -Handling Missing Values in Answer "
"
 Missing values in the answer column are also replaced with empty strings ("") to preserve
 records that may contain other useful information."
"
 -Saving the Processed Data "
"
 The processed dataset is saved as a new CSV file. 
 A Markdown report is also generated to document the cleaning operations and their results."
"
  #limitations"
"
 -Whitespace Handling: Only cells containing whitespace characters without actual content
   are treated as missing values."
"
 -Empty String Replacement: Replacing missing subject and answer values with empty strings does 
 not recover the original missing information."
"
 -Other Columns: Missing values in other columns are not directly handled in this 
 stage and may remain in the processed dataset."
"
 -Scope of Processing: This stage focuses only on duplicate detection and missing-value handling. 
 Advanced text-cleaning operations, such as tokenization and text normalization, are not included."
"

Output Files"
"
 This stage generates two  main output files:"
"
 Processed Dataset:"
"
 File name: Duplicates_Missing_Processed.csv "
"
 Location: Data folder "
"

 Processing Report:"
"
 File name: Duplicates_Missing_Report.md"
"
 Location: Reports folder "
"

 
In conclusion"
"
 the Duplicates and Missing Values stage successfully
 applies essential data-cleaning operations to the SmartTicket-NLP dataset."
"
 The process identifies and removes completely duplicated records, removes rows that do not contain
 the main ticket text, and replaces missing values in the subject and answer columns with empty strings."
"
 Finally, the cleaned dataset is saved as a new CSV file, and a Markdown report is generated to 
 document the operations and their results."
"
 This stage provides a cleaner and more organized dataset that can be used in the next stages of the NLP project."
"

