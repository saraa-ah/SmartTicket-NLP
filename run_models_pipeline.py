#!/usr/bin/env python3
"""SmartTicket-NLP: safe final model-training, CV comparison, and test evaluation.

Run from the project root in the activated root .venv:
    python run_models_pipeline.py

Uses the already-approved Rerun_Results data/features. Does NOT rerun preprocessing
or feature engineering. Backs up existing Data/Processed, Features, model outputs,
comparison outputs, and Evaluation before replacing/creating anything.
"""
from __future__ import annotations
import sys, os, shutil, subprocess, time, json, traceback
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
RERUN = ROOT / 'Rerun_Results'
STAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
BACKUP = ROOT / 'Archive' / 'model_pipeline_backups' / STAMP
LOGDIR = ROOT / 'Reports' / 'Model_Pipeline'
LOG = LOGDIR / 'model_pipeline.log'

STEPS = [
 ('Create fresh shared group-aware CV splits', ROOT/'Models/Shared/01_Create_CV_Splits.py'),
 ('Model One - Logistic Regression', ROOT/'Models/Model_One/train_logistic_regression_one_file.py'),
 ('Model Two - Linear SVM', ROOT/'Models/Model_Two/train_linear_svm_one_file.py'),
 ('Model Three - Multinomial Naive Bayes', ROOT/'Models/Model_Three/train_multinomial_nb.py'),
 ('Model Four - Random Forest', ROOT/'Models/Random_Forest/train_random_forest.py'),
 ('Cross-validation model comparison', ROOT/'Models/Model_Comparison/compare_models.py'),
 ('Final held-out test evaluation', ROOT/'Evaluation/evaluate_models.py'),
]

def log(msg):
    print(msg, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as f: f.write(msg+'\n')

def run(label, script):
    if not script.is_file(): raise FileNotFoundError(f'Missing script: {script}')
    log('\n'+'='*76+'\n'+label+'\n'+'='*76)
    t=time.perf_counter()
    p=subprocess.run([sys.executable,'-u',str(script)],cwd=ROOT,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','PYTHONUNBUFFERED':'1'},text=True,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
    out=p.stdout or ''
    if out:
        print(out,end='' if out.endswith('\n') else '\n',flush=True)
        with LOG.open('a',encoding='utf-8') as f: f.write(out+'\n')
    log(f'Exit code: {p.returncode} | elapsed: {time.perf_counter()-t:.1f}s')
    if p.returncode: raise RuntimeError(f'{label} failed; see {LOG}')

def backup_path(path: Path):
    if not path.exists(): return
    dest=BACKUP/path.relative_to(ROOT)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if path.is_dir(): shutil.copytree(path,dest,dirs_exist_ok=True)
    else: shutil.copy2(path,dest)

def promote_file(src: Path,dst: Path):
    if not src.is_file(): raise FileNotFoundError(f'Missing Rerun input: {src}')
    backup_path(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)

def promote_dir(src: Path, dst: Path):
    if not src.is_dir():
        raise FileNotFoundError(f'Missing Rerun feature folder: {src}')

    backup_path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)

def validate_promoted_inputs():
    train_path=ROOT/'Data/Processed/train_Hadeel_english_corrected.csv.gz'
    test_path=ROOT/'Data/Processed/test_Hadeel_model_ready.csv'
    train=pd.read_csv(train_path,usecols=['source_row_id','group_id','processed_text','queue','priority'])
    test=pd.read_csv(test_path,usecols=['source_row_id','group_id','processed_text','queue','priority'])
    if len(train)!=15497 or len(test)!=3873: raise ValueError(f'Unexpected row counts: train={len(train)}, test={len(test)}')
    for name,df in [('train',train),('test',test)]:
        if df.isna().any().any() or not df.source_row_id.is_unique or df.processed_text.str.strip().eq('').any():
            raise ValueError(f'{name}: missing values, duplicate IDs, or empty processed_text')
        ids=df[['source_row_id','group_id']].reset_index(drop=True)
        for folder in ['Remas','Safa']:
            ref=pd.read_csv(ROOT/f'Features/{folder}/{name}_row_ids.csv',usecols=['source_row_id','group_id'])
            if not ids.equals(ref.reset_index(drop=True)): raise ValueError(f'{name}: row alignment mismatch in Features/{folder}')
        extra=pd.read_csv(ROOT/f'Features/Remas/extra_features_{name}.csv')
        if not ids.equals(extra[['source_row_id','group_id']].reset_index(drop=True)):
            raise ValueError(f'{name}: extra numerical features are misaligned')
        numeric=['word_count','char_count','subject_length','body_length','has_subject']
        if not np.isfinite(extra[numeric].to_numpy(dtype=float)).all(): raise ValueError(f'{name}: non-finite numeric features')
        for target in ['queue','priority']:
            matrix=sparse.load_npz(ROOT/f'Features/Safa/{target}_{name}_features.npz')
            if matrix.shape[0]!=len(df): raise ValueError(f'{target}/{name}: feature matrix row count mismatch')
            if not np.isfinite(matrix.data).all(): raise ValueError(f'{target}/{name}: non-finite sparse values')
    if set(train.source_row_id).intersection(set(test.source_row_id)):
        raise ValueError('Train/Test source_row_id overlap')
    log('Input validation PASS: train=15497, test=3873; IDs, numeric features, and feature-matrix rows align.')

def main():
    LOGDIR.mkdir(parents=True,exist_ok=True)
    if LOG.exists():
        old_log_backup = BACKUP / LOG.relative_to(ROOT)
        old_log_backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(LOG, old_log_backup)
    LOG.write_text(f'SmartTicket-NLP model pipeline started: {datetime.now().astimezone().isoformat()}\n',encoding='utf-8')
    log(f'Project root: {ROOT}')
    log(f'Python: {sys.executable} ({sys.version.split()[0]})')
    if sys.prefix==sys.base_prefix: raise RuntimeError('Activate the root .venv first (see WINDOWS_SETUP.md).')
    # Required scripts and rerun artifacts are checked before any mutation.
    for _,p in STEPS:
        if not p.is_file(): raise FileNotFoundError(f'Missing required script: {p}')
    for rel in [
      'Data/Processed/train_Hadeel_english_corrected.csv.gz','Data/Processed/test_Hadeel_model_ready.csv',
      'Features/Remas/extra_features_train.csv','Features/Remas/extra_features_test.csv',
      'Features/Remas/train_row_ids.csv','Features/Remas/test_row_ids.csv',
      'Features/Safa/train_row_ids.csv','Features/Safa/test_row_ids.csv',
      'Features/Safa/queue_train_features.npz','Features/Safa/priority_train_features.npz',
      'Features/Safa/queue_test_features.npz','Features/Safa/priority_test_features.npz',
      'Features/Safa/selected_feature_config.json']:
        if not (RERUN/rel).is_file(): raise FileNotFoundError(f'Missing required Rerun artifact: {RERUN/rel}')
    # Preserve prior state before promoting canonical inputs or generating new outputs.
    for rel in ['Models/Shared','Models/Model_One','Models/Model_Two','Models/Model_Three','Models/Random_Forest','Models/Model_Comparison','Evaluation']:
        backup_path(ROOT/rel)
    # Promote only canonical final inputs; other files under Data/Processed remain untouched.
    promote_file(RERUN/'Data/Processed/train_Hadeel_english_corrected.csv.gz',ROOT/'Data/Processed/train_Hadeel_english_corrected.csv.gz')
    promote_file(RERUN/'Data/Processed/test_Hadeel_model_ready.csv',ROOT/'Data/Processed/test_Hadeel_model_ready.csv')
    for folder in ['Hadeel','Remas','Safa','Task2_FeatureSelection']:
        promote_dir(RERUN/'Features'/folder,ROOT/'Features'/folder)
    validate_promoted_inputs()
    # The split script writes only training-derived, group-aware folds.
    for label,script in STEPS: run(label,script)
    # Verify expected final outputs before declaring success.
    required_outputs=[
      'Models/Model_One/artifacts/best_queue_logistic_regression.joblib','Models/Model_One/artifacts/best_priority_logistic_regression.joblib',
      'Models/Model_Two/best_queue_linear_svc.joblib','Models/Model_Two/best_priority_linear_svc.joblib',
      'Models/Model_Three/models/best_queue_multinomial_nb.joblib','Models/Model_Three/models/best_priority_multinomial_nb.joblib',
      'Models/Random_Forest/best_queue_model.joblib','Models/Random_Forest/best_priority_model.joblib',
      'Models/Model_Comparison/cv_comparison.csv','Evaluation/test_comparison.csv','Evaluation/evaluation_manifest.json','Evaluation/Evaluation_Report.md']
    missing=[x for x in required_outputs if not (ROOT/x).is_file()]
    if missing: raise FileNotFoundError('Pipeline ended but expected outputs are missing:\n- '+'\n- '.join(missing))
    log('\nSUCCESS: all four models trained; CV comparison completed; held-out test evaluation completed.')
    log(f'Backup: {BACKUP}')
    log(f'Log: {LOG}')
    return 0

if __name__=='__main__':
    try: raise SystemExit(main())
    except Exception as e:
        try: log(f'\nPIPELINE STOPPED: {e}\n{traceback.format_exc()}')
        except Exception: pass
        raise SystemExit(1)
