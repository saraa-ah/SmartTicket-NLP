"""Run the approved SmartTicket-NLP preprocessing pipeline sequentially."""
from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parent
STEPS=[
 "Preprocessing/language_filtering_sara.py",
 "Preprocessing/Duplicates_Missing_Remas.py",
 "Preprocessing/Text_Cleaning_Safa.py",
 "Preprocessing/Dataset_Preparation_Hadeel.py",
 "Preprocessing/German_Text_Correction_Hadeel.py",
 "Preprocessing/Exclude_Manual_Test_Ticket.py",
 "Preprocessing/Validate_Preprocessing_Hadeel.py",
]
for step in STEPS:
 print("\n"+"="*78+"\nRUNNING: "+step+"\n"+"="*78,flush=True)
 subprocess.run([sys.executable,str(ROOT/step)],cwd=ROOT,check=True)
print("\nPREPROCESSING PIPELINE COMPLETED SUCCESSFULLY.")
