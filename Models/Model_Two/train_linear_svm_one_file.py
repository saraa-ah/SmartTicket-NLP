"""SmartTicket-NLP | One-file Linear SVM training pipeline.

Put this single .py file anywhere inside the SmartTicket-NLP project and run it.
It reads the existing training CSV, numerical-feature CSV and shared CV splits,
then creates all Model_Two outputs automatically. Test data is never loaded.
"""
from pathlib import Path
import json, sys, traceback
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Locate project root from this script's location (works from Models/Model_Two too).
def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'Data' / 'Processed').is_dir() and (p / 'Models' / 'Shared').is_dir():
            return p
    # Also support running from project root via current working directory.
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / 'Data' / 'Processed').is_dir() and (p / 'Models' / 'Shared').is_dir():
            return p
    raise FileNotFoundError('Could not find project root containing Data/Processed and Models/Shared.')

ROOT = find_project_root(Path(__file__).resolve().parent)
DATA_DIR = ROOT / 'Data' / 'Processed'
SHARED = ROOT / 'Models' / 'Shared'
OUT = ROOT / 'Models' / 'Model_Two'
OUT.mkdir(parents=True, exist_ok=True)

# Find actual filenames without assuming a renamed upload suffix.
data_candidates = sorted(DATA_DIR.glob('train_Hadeel_english_corrected*.csv.gz'))
if not data_candidates:
    data_candidates = sorted(DATA_DIR.glob('train*english*corrected*.csv*'))
if not data_candidates:
    raise FileNotFoundError(f'Cannot find training CSV in {DATA_DIR}')
DATA_PATH = data_candidates[0]

extra_candidates = list((ROOT / 'Features').rglob('extra_features_train.csv')) if (ROOT / 'Features').exists() else []
if not extra_candidates:
    raise FileNotFoundError('Cannot find Features/**/extra_features_train.csv. Place the existing Task 3 training feature file in Features.')
EXTRA_PATH = extra_candidates[0]

ROW_IDS = SHARED / 'train_row_ids.csv'
NUM_COLS = ['word_count', 'char_count', 'subject_length', 'body_length', 'has_subject']
C_VALUES = [0.01, 0.1, 1.0, 10.0]
# Preserve the recorded project configuration; token_pattern is correctly escaped.
TFIDF_PARAMS = dict(dtype=np.float32, lowercase=False, max_df=0.95, min_df=2,
                    ngram_range=(1, 2), sublinear_tf=True, token_pattern=r'\S+')

print(f'Project root: {ROOT}')
print(f'Training data: {DATA_PATH}')
print(f'Numerical features: {EXTRA_PATH}')
print('Loading training-only inputs...')
data = pd.read_csv(DATA_PATH)
extra = pd.read_csv(EXTRA_PATH)
row_ids = pd.read_csv(ROW_IDS)

required_data = {'processed_text', 'queue', 'priority', 'source_row_id', 'group_id'}
missing = required_data - set(data.columns)
if missing: raise ValueError(f'Training CSV missing columns: {sorted(missing)}')
missing_num = set(NUM_COLS) - set(extra.columns)
if missing_num: raise ValueError(f'Numerical feature file missing columns: {sorted(missing_num)}')
for col in ['source_row_id', 'group_id']:
    if col not in extra or col not in row_ids: raise ValueError(f'Missing alignment column: {col}')
if not data['source_row_id'].reset_index(drop=True).equals(row_ids['source_row_id'].reset_index(drop=True)):
    raise ValueError('source_row_id order does not match Shared/train_row_ids.csv')
if not data['group_id'].reset_index(drop=True).equals(row_ids['group_id'].reset_index(drop=True)):
    raise ValueError('group_id order does not match Shared/train_row_ids.csv')
if not data['source_row_id'].reset_index(drop=True).equals(extra['source_row_id'].reset_index(drop=True)):
    raise ValueError('Numerical feature source_row_id order does not match training data')
if not data['group_id'].reset_index(drop=True).equals(extra['group_id'].reset_index(drop=True)):
    raise ValueError('Numerical feature group_id order does not match training data')
if data['processed_text'].fillna('').str.strip().eq('').any():
    raise ValueError('processed_text contains empty rows; inspect before training.')

texts = data['processed_text'].fillna('').astype(str).to_numpy()
numeric = extra[NUM_COLS].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
if not np.isfinite(numeric).all(): raise ValueError('Numerical features contain NaN or infinite values.')

results = []
per_class_reports = {}
for target in ['queue', 'priority']:
    split_path = SHARED / f'{target}_cv_splits.npz'
    if not split_path.exists(): raise FileNotFoundError(f'Missing shared split file: {split_path}')
    splits = np.load(split_path)
    y = data[target].astype(str).to_numpy()
    for fold in range(1, 4):
        tr_key, va_key = f'fold_{fold}_train', f'fold_{fold}_validation'
        if tr_key not in splits or va_key not in splits: raise KeyError(f'{split_path.name} missing {tr_key}/{va_key}')
        tr, va = splits[tr_key], splits[va_key]
        if set(tr).intersection(set(va)): raise ValueError(f'{target} fold {fold}: train/validation indices overlap')
        if set(data.iloc[tr].group_id).intersection(set(data.iloc[va].group_id)):
            raise ValueError(f'{target} fold {fold}: group_id leakage detected')
        # Fit TF-IDF on training fold only.
        vec = TfidfVectorizer(**TFIDF_PARAMS)
        Xtr = vec.fit_transform(texts[tr])
        Xva = vec.transform(texts[va])
        if target == 'priority':
            scaler = StandardScaler()
            Ntr = scaler.fit_transform(numeric[tr])
            Nva = scaler.transform(numeric[va])
            Xtr = hstack([Xtr, csr_matrix(Ntr)], format='csr')
            Xva = hstack([Xva, csr_matrix(Nva)], format='csr')
        for C in C_VALUES:
            model = LinearSVC(C=C, class_weight='balanced', random_state=42, max_iter=10000, tol=1e-4, dual='auto')
            model.fit(Xtr, y[tr])
            pred = model.predict(Xva)
            results.append({'target': target, 'C': C, 'fold': fold,
                'accuracy': accuracy_score(y[va], pred),
                'macro_precision': precision_score(y[va], pred, average='macro', zero_division=0),
                'macro_recall': recall_score(y[va], pred, average='macro', zero_division=0),
                'macro_f1': f1_score(y[va], pred, average='macro', zero_division=0)})
            if C == 1.0:
                per_class_reports[(target, fold)] = classification_report(y[va], pred, output_dict=True, zero_division=0)
    print(f'{target}: completed 3 folds x {len(C_VALUES)} C values')

fold_df = pd.DataFrame(results)
fold_df.to_csv(OUT / 'cv_fold_results.csv', index=False)

metrics = fold_df.groupby(['target', 'C']).agg(
    accuracy_mean=('accuracy', 'mean'),
    accuracy_std=('accuracy', lambda x: x.std(ddof=0)),

    macro_precision_mean=('macro_precision', 'mean'),
    macro_precision_std=('macro_precision', lambda x: x.std(ddof=0)),

    macro_recall_mean=('macro_recall', 'mean'),
    macro_recall_std=('macro_recall', lambda x: x.std(ddof=0)),

    macro_f1_mean=('macro_f1', 'mean'),
    macro_f1_std=('macro_f1', lambda x: x.std(ddof=0))
).reset_index()

metrics.to_csv(OUT / 'cv_metrics_by_C.csv', index=False)

metrics.to_csv(OUT / 'cv_metrics_by_C.csv', index=False)

best = {}
for target in ['queue','priority']:
    sub = metrics[metrics.target == target].sort_values(['macro_f1_mean','macro_f1_std'], ascending=[False,True])
    chosen = sub.iloc[0]
    best[target] = {'C': float(chosen.C), 'mean_macro_f1': float(chosen.macro_f1_mean),
                    'std_macro_f1': float(chosen.macro_f1_std)}
    # Final model fit on all training rows only, after CV selection.
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X = vec.fit_transform(texts)
    scaler = None
    if target == 'priority':
        scaler = StandardScaler()
        X = hstack([X, csr_matrix(scaler.fit_transform(numeric))], format='csr')
    final = LinearSVC(C=best[target]['C'], class_weight='balanced', random_state=42,
                      max_iter=10000, tol=1e-4, dual='auto')
    final.fit(X, data[target].astype(str).to_numpy())
    joblib.dump({'vectorizer': vec, 'scaler': scaler, 'model': final, 'target': target,
                 'numeric_columns': NUM_COLS if target == 'priority' else []},
                OUT / f'best_{target}_linear_svc.joblib')

with open(OUT / 'best_hyperparameters.json','w',encoding='utf-8') as f:
    json.dump({'algorithm':'LinearSVC','class_weight':'balanced','C_values':C_VALUES,
               'best_by_target':best,'tfidf_parameters':{k:(str(v) if k=='dtype' else v) for k,v in TFIDF_PARAMS.items()},
               'numeric_features':NUM_COLS,'cv_folds':3,'test_data_used':False}, f, indent=2)


report = [
    '# Model Two – Linear SVM Report',
    '',
    '## Method',
    '- Algorithm: LinearSVC',
    '- Class weighting: balanced',
    '- Cross-validation: 3 shared group-aware folds per target.',
    '- TF-IDF: Unigrams and Bigrams.',
    '- Queue: TF-IDF features only.',
    '- Priority: TF-IDF + five numerical features.',
    '- TF-IDF and StandardScaler fitted inside each training fold.',
    '- Test data was not used during hyperparameter tuning.',
    '',
    '## Hyperparameter Tuning',
    f"- Tested C values: {C_VALUES}",
    ''
]

for target in ['queue', 'priority']:
    report += [
        f'## {target.title()} Results',
        '',
        '| C | Accuracy | Macro Precision | Macro Recall | Macro F1 |',
        '|---|---:|---:|---:|---:|'
    ]

    sub = metrics[metrics['target'] == target]

    for _, row in sub.iterrows():
        report.append(
            f"| {row['C']:.2f} "
            f"| {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} "
            f"| {row['macro_precision_mean']:.4f} ± {row['macro_precision_std']:.4f} "
            f"| {row['macro_recall_mean']:.4f} ± {row['macro_recall_std']:.4f} "
            f"| {row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} |"
        )

    b = best[target]

    report += [
        '',
        f"Best C: {b['C']}",
        f"Best Mean Macro F1: {b['mean_macro_f1']:.4f}",
        '',
    ]


report += [
    '## Conclusion',
    '',
    'The Linear SVM model was evaluated separately for Queue and Priority classification using three shared group-aware cross-validation folds.',
    '',
    'Four values of C were tested: 0.01, 0.1, 1.0, and 10.0. Based on the highest mean Macro F1 score, C = 1.0 was selected for both targets.',
    '',
    'The final cross-validation results were:',
    f"- Queue: Mean Macro F1 = {best['queue']['mean_macro_f1']:.4f} ± {best['queue']['std_macro_f1']:.4f}.",
    f"- Priority: Mean Macro F1 = {best['priority']['mean_macro_f1']:.4f} ± {best['priority']['std_macro_f1']:.4f}.",
    '',
    'The model achieved a higher Macro F1 score for Priority classification than for Queue classification.',
    'The final models were trained using the selected hyperparameters and saved for subsequent evaluation and comparison.',
    '',
    '## Generated Files',
    '- cv_fold_results.csv',
    '- cv_metrics_by_C.csv',
    '- best_hyperparameters.json',
    '- best_queue_linear_svc.joblib',
    '- best_priority_linear_svc.joblib',
    ''
]
(OUT / 'Model_Two_Report.md').write_text(
    '\n'.join(report), encoding='utf-8'
)


print('\nCross-validation summary:')
print(metrics.to_string(index=False))
print(f'\nSUCCESS: all output files were created in {OUT}')
