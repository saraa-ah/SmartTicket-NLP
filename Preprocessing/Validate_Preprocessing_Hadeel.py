"""Read-only validation of corrected train and model-ready test datasets.
Run from project root: python Preprocessing/Validate_Preprocessing_Hadeel.py
Requires: pandas, numpy, scikit-learn.
"""
from pathlib import Path
from collections import Counter
import ast
import json
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'Rerun_Results' / 'Data' / 'Processed'
REPORT = ROOT / 'Rerun_Results' / 'Reports' / 'Preprocessing' / 'Validate_Preprocessing_Hadeel.md'
CORRECTION_SCRIPT = ROOT / 'Preprocessing' / 'German_Text_Correction_Hadeel.py'
ID = 'source_row_id'
TEXT_COLUMNS = ('cleaned_subject', 'cleaned_body', 'cleaned_text', 'tokens', 'lemmatized_text', 'processed_text')
# Shared text-protection rules used by German correction validation.
# Keep these definitions aligned with Dataset_Preparation_Hadeel.py.
PLACEHOLDER_RE = re.compile(r"<[a-z_]+>")
PLACEHOLDERS = ("<email>", "<name>", "<tel_num>", "<acc_num>")
CORE_PROTECTED = (
    {"no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither",
     "nor", "without", "cannot", "n't", "n’t", "nt"}
    | {"please", "can", "could", "would", "should", "must", "will", "may",
       "might", "need", "want", "if", "unless", "whether", "because", "but",
       "however", "although", "instead", "only", "else"}
    | {"now", "already", "still", "yet", "again", "always", "once", "ever",
       "before", "after", "until", "during", "since", "first", "last", "next",
       "often", "sometimes", "soon", "immediately", "anymore", "serious"}
)

RESULTS = []
DETAILS = []


def record(name, status, detail):
    RESULTS.append((name, status, str(detail)))
    print(f'[{status}] {name}: {detail}')


def load(stem, required=True):
    paths = [DATA / f'{stem}.csv.gz', DATA / f'{stem}.csv']
    present = [p for p in paths if p.exists()]
    if len(present) != 1:
        if required:
            record(stem, 'FAIL', f'Expected exactly one file; found {len(present)}: {[p.name for p in present]}')
        else:
            record(stem, 'WARNING', 'Original baseline unavailable or ambiguous; baseline comparison skipped')
        return None
    try:
        frame = pd.read_csv(present[0], encoding='utf-8-sig', keep_default_na=False, low_memory=False)
        record(stem, 'PASS', f'{len(frame):,} rows; {len(frame.columns)} columns; {present[0].name}')
        return frame
    except Exception as exc:
        record(stem, 'FAIL', f'Unable to read: {exc}')
        return None


def norm(value):
    return re.sub(r'\s+', ' ', str(value)).strip().casefold()


def tokens_from(value):
    try:
        obj = json.loads(value)
        return obj if isinstance(obj, list) and all(isinstance(t, str) for t in obj) else None
    except (ValueError, TypeError):
        return None


def md_escape(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    out.extend('| ' + ' | '.join(md_escape(v) for v in row) + ' |' for row in rows)
    return '\n'.join(out)


def check_data_lemma(split, df):
    count = 0
    wrong = []
    alignment = []
    datum_lemma = []
    for row in df[[ID, 'tokens', 'lemmatized_text', 'processed_text']].itertuples(index=False, name=None):
        rid, raw, lemma_text, processed = row
        toks = tokens_from(raw)
        if toks is None:
            alignment.append(rid)
            continue
        lemmas = str(lemma_text).split()
        if len(toks) != len(lemmas):
            alignment.append(rid)
            continue
        for tok, lemma in zip(toks, lemmas):
            if tok.casefold() == 'data':
                count += 1
                if lemma.casefold() != 'data':
                    wrong.append((rid, tok, lemma))
        if re.search(r'\bdatum\b', str(lemma_text), re.I) or re.search(r'\bdatum\b', str(processed), re.I):
            datum_lemma.append(rid)
    record(f'{split}: valid token/lemma alignment', 'PASS' if not alignment else 'FAIL',
           f'bad rows={len(alignment)}; examples={alignment[:8]}')
    record(f'{split}: data stays data after lemmatization', 'PASS' if not wrong else 'FAIL',
           f'data token positions={count}; incorrect={len(wrong)}; examples={wrong[:8]}')
    record(f'{split}: no datum in derived text', 'PASS' if not datum_lemma else 'FAIL',
           f'rows with datum={len(datum_lemma)}; examples={datum_lemma[:8]}')
    DETAILS.append(f'### {split}: data/datum\n\n'
                   f'- `data` token positions checked: **{count:,}**\n'
                   f'- Wrong lemma positions: **{len(wrong)}**\n'
                   f'- Rows containing `datum` in derived text: **{len(datum_lemma)}**\n')


def check_baseline(split, corrected, original):
    if original is None:
        return
    if ID not in original.columns:
        record(f'{split}: baseline IDs', 'FAIL', f'Missing {ID}')
        return
    same_ids = corrected[ID].astype(str).tolist() == original[ID].astype(str).tolist()
    record(f'{split}: original split membership and row order', 'PASS' if same_ids else 'FAIL',
           f'corrected={len(corrected)}, original={len(original)}')
    common = [c for c in original.columns if c in corrected.columns and c not in
              ('subject', 'body', 'answer', 'cleaned_subject', 'cleaned_body', 'cleaned_text',
               'tokens', 'lemmatized_text', 'processed_text')]
    if same_ids:
        changed = [c for c in common if not original[c].astype(str).equals(corrected[c].astype(str))]
        record(f'{split}: non-text metadata and labels preserved', 'PASS' if not changed else 'FAIL',
               f'compared {len(common)} columns; changed={changed}')
        changed_rows = int((corrected['cleaned_text'].astype(str) != original['cleaned_text'].astype(str)).sum())
        DETAILS.append(f'### {split}: baseline comparison\n\n'
                       f'- Changed cleaned-text rows: **{changed_rows:,}**\n'
                       f'- Original split order preserved: **{same_ids}**\n')


def correction_terms():
    """Read reviewed TERMS without executing the correction script."""
    if not CORRECTION_SCRIPT.exists():
        record('German correction script', 'WARNING', 'Script not found')
        return None
    tree = ast.parse(CORRECTION_SCRIPT.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TERMS' for t in node.targets):
            return ast.literal_eval(node.value)
    record('German correction terms', 'WARNING', 'Literal TERMS dictionary not found')
    return None


def check_german(data, baselines):
    terms = correction_terms()
    if terms is None:
        return
    if any(baselines.get(s) is None for s in ('train', 'test')):
        record('German correction audit', 'WARNING', 'Original train/test needed to verify translations')
        return
    # Unlike the frozen CORRECTIONS list, the correction script REGENERATES its
    # mapping from the current baseline splits at runtime. Rebuild the audit from
    # the actual source_row_id and subject/body values, never from stale split tags.
    surfaces = sorted(terms, key=len, reverse=True)
    # Whole-word/compound boundaries, with longest surface taking precedence.
    pattern = re.compile(r'(?<!\w)(?<!\w-)(?:' + '|'.join(re.escape(x) for x in surfaces) + r')(?!\w|-[A-Za-z])')
    expected, absent, residual, unchanged, changed_ids = [], [], [], [], set()
    for split in ('train', 'test'):
        orig = baselines[split].set_index(ID, drop=False)
        corr = data[split].set_index(ID, drop=False)
        for rid, old in orig.iterrows():
            if rid not in corr.index:
                continue
            new = corr.loc[rid]
            for field in ('subject', 'body'):
                before, after = str(old[field]), str(new[field])
                for match in pattern.finditer(before):
                    surface = match.group(0)
                    expected.append((split, rid, field, surface))
                    if before == after:
                        unchanged.append((split, rid, field, surface))
                    if re.search(r'(?<!\w)' + re.escape(surface) + r'(?!\w)', after):
                        residual.append((split, rid, field, surface))
                    if before != after:
                        changed_ids.add((split, rid))
    record('German: reviewed expressions changed in target fields',
           'PASS' if not unchanged else 'FAIL',
           f'baseline occurrences={len(expected)}; unchanged fields={len(unchanged)}; examples={unchanged[:8]}')
    record('German: original expressions absent after correction',
           'PASS' if not residual else 'FAIL',
           f'remaining original expressions={len(residual)}; examples={residual[:8]}')
    record('German: reviewed source expressions found', 'PASS' if expected else 'WARNING',
           f'{len(expected)} occurrences; {len(changed_ids)} distinct tickets')
    DETAILS.append('### German correction audit (current baseline splits)\n\n'
                   f'- Reviewed terms: **{len(terms)}**\n'
                   f'- Original expression occurrences matched: **{len(expected)}**\n'
                   f'- Distinct tickets with reviewed expressions: **{len(changed_ids)}**\n'
                   f'- Unchanged targeted fields: **{len(unchanged)}**\n'
                   f'- Residual German expressions in corrected target fields: **{len(residual)}**\n'
                   '- The static CORRECTIONS list is not used because the correction script rebuilds it from current splits.\n'
                   '- This audit checks reviewed terms, not every possible German expression.\n')
    if unchanged or residual:
        DETAILS.append(table(['Split','Source ID','Field','Expression'], (unchanged + residual)[:50]))


def near_duplicates(train, test, threshold=0.90, max_rows=30, col='cleaned_text', ngram_range=(1, 2)):
    if col not in train or col not in test:
        return
    a = train[col].astype(str)
    b = test[col].astype(str)
    exact = set(a.map(norm)) & set(b.map(norm))
    exact.discard('')
    record(f'Exact cross-split {col} duplicates', 'PASS' if not exact else 'WARNING',
           f'distinct duplicate texts={len(exact)}')
    for field in ('source_row_id', 'group_id'):
        if field in train and field in test:
            overlap = set(train[field].astype(str)) & set(test[field].astype(str))
            record(f'Cross-split {field} overlap', 'PASS' if not overlap else 'FAIL',
                   f'overlap={len(overlap)}; examples={list(sorted(overlap))[:8]}')
    # Sparse cosine similarity: no dense train-by-test matrix.
    try:
        vectorizer = TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True)
        train_matrix = vectorizer.fit_transform(a)
        test_matrix = vectorizer.transform(b)
        candidates = []
        for start in range(0, len(test), 128):
            sims = (test_matrix[start:start + 128] @ train_matrix.T).tocsr()
            for i in range(sims.shape[0]):
                row = sims.getrow(i)
                if row.nnz == 0:
                    continue
                j = int(np.argmax(row.data))
                score = float(row.data[j])
                if score >= threshold:
                    candidates.append((str(test.iloc[start+i][ID]), str(train.iloc[row.indices[j]][ID]),
                                       round(score, 4), str(test.iloc[start+i].get('queue', '')),
                                       str(train.iloc[row.indices[j]].get('queue', '')),
                                       str(test.iloc[start+i].get('priority', '')),
                                       str(train.iloc[row.indices[j]].get('priority', ''))))
        candidates.sort(key=lambda x: -x[2])
        record(f'Cross-split near-duplicate screening ({col}, {ngram_range})', 'WARNING' if candidates else 'PASS',
               f'test tickets with max TF-IDF cosine >= {threshold:.2f}: {len(candidates)} / {len(test)}')
        DETAILS.append('### Cross-split near-duplicate candidates\n\n'
                       f'- Measure: {col} word {ngram_range} TF-IDF cosine, trained on training text only\n'
                       f'- Threshold: **{threshold:.2f}**\n'
                       f'- Test tickets above threshold: **{len(candidates)}** / **{len(test)}**\n'
                       '- Similarity is a screening signal, not proof of duplicated incidents.\n')
        if candidates:
            DETAILS.append(table(['Test ID', 'Train ID', 'Cosine', 'Test queue', 'Train queue',
                                  'Test priority', 'Train priority'], candidates[:max_rows]))
    except ValueError as exc:
        record(f'Cross-split near-duplicate screening ({col}, {ngram_range})', 'FAIL', f'Unable to vectorize text: {exc}')

    if col != 'cleaned_text':
        return
    test_pair = test.loc[test[ID].astype(str) == '9697']
    train_pair = train.loc[train[ID].astype(str) == '8557']
    if len(test_pair) == 1 and len(train_pair) == 1:
        tr, te = train_pair.iloc[0], test_pair.iloc[0]
        x, y = set(str(tr['processed_text']).split()), set(str(te['processed_text']).split())
        jaccard = len(x & y) / len(x | y) if (x | y) else 0
        labels_match = all(str(tr[k]) == str(te[k]) for k in ('queue', 'priority'))
        record('Known 9697(test) / 8557(train) pair', 'WARNING' if jaccard >= .9 else 'PASS',
               f'Jaccard={jaccard:.4f}; labels match={labels_match}; '
               f'test group={te.get("group_id")}; train group={tr.get("group_id")}')
        DETAILS.append('### Known ticket pair\n\n'
                       f'- Test ID: `9697`; train ID: `8557`\n'
                       f'- Jaccard on unique processed tokens: **{jaccard:.4f}**\n'
                       f'- Queue and priority agree: **{labels_match}**\n'
                       '- No rows or labels were changed.\n')
    else:
        record('Known 9697(test) / 8557(train) pair removed from evaluation',
               'PASS' if test_pair.empty and len(train_pair) == 1 else 'WARNING',
               f'test ID 9697 present={not test_pair.empty}; train ID 8557 present={len(train_pair) == 1}')


def finish():
    counts = Counter(status for _, status, _ in RESULTS)
    overall = 'FAILED' if counts['FAIL'] else 'PASSED WITH WARNINGS' if counts['WARNING'] else 'PASSED'
    content = [
        '# SmartTicket-NLP — Corrected Dataset Validation',
        f'Generated: {datetime.now().isoformat(timespec="seconds")}',
        '**Read-only validation:** datasets were not written or modified.',
        f'## Summary\n\n**{counts["PASS"]} PASS · {counts["WARNING"]} WARNING · {counts["FAIL"]} FAIL**\n\nOverall: **{overall}**',
        '## Checks\n\n' + table(['Check', 'Status', 'Detail'], RESULTS),
        '## Detailed results\n\n' + '\n\n'.join(DETAILS),
        '## Interpretation\n\nA WARNING is a review item, not necessarily a data error. '
        'The German mapping check audits the reviewed expressions only; it does not prove that every German word in the dataset has been translated. '
        'Near-duplicate screening is heuristic and cannot certify zero leakage.'
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('\n\n'.join(content) + '\n', encoding='utf-8')
    print(f'\nPASS={counts["PASS"]} WARNING={counts["WARNING"]} FAIL={counts["FAIL"]}')
    print(f'Report: {REPORT.relative_to(ROOT)}')
    return 1 if counts['FAIL'] else 0


def main():
    train = load('train_Hadeel_english_corrected')
    full_test = load('test_Hadeel_english_corrected')
    test = load('test_Hadeel_model_ready')
    if train is None or full_test is None or test is None:
        return finish()

    baseline = {'train': load('train_Hadeel', required=False),
                'test': load('test_Hadeel', required=False)}
    required = {ID, 'queue', 'priority', 'group_id', *TEXT_COLUMNS}
    for split, df in [('train', train), ('original corrected test', full_test), ('model-ready test', test)]:
        missing = sorted(required - set(df.columns))
        record(f'{split}: required columns', 'PASS' if not missing else 'FAIL',
               f'missing={missing}; rows={len(df)}')
        if missing:
            return finish()
        record(f'{split}: unique source_row_id', 'PASS' if df[ID].is_unique else 'FAIL',
               f'duplicated IDs={int(df[ID].duplicated().sum())}')
        check_data_lemma(split, df)

    # Full corrected files are checked against original splits; the model-ready
    # test intentionally contains one fewer row and must be checked as a subset.
    check_baseline('train', train, baseline['train'])
    check_baseline('test', full_test, baseline['test'])
    expected = full_test.loc[full_test[ID].astype(str) != '9697'].reset_index(drop=True)
    actual = test.reset_index(drop=True)
    same = (list(actual.columns) == list(expected.columns)
            and actual.equals(expected))
    record('Model-ready test equals corrected test minus only ID 9697',
           'PASS' if same else 'FAIL',
           f'expected rows={len(expected)}; actual rows={len(actual)}; exact match={same}')
    record('Removed ticket 9697 absent from model-ready test',
           'PASS' if not test[ID].astype(str).eq('9697').any() else 'FAIL',
           f'remaining matches={int(test[ID].astype(str).eq("9697").sum())}')
    record('Model-ready train/test row counts',
           'PASS' if len(train) == 15497 and len(test) == 3873 else 'FAIL',
           f'train={len(train)}; test={len(test)}; total={len(train)+len(test)}')
    DETAILS.append('### Model-ready test derivation\n\n'
                   '- Source: `test_Hadeel_english_corrected.csv`\n'
                   '- Evaluation file: `test_Hadeel_model_ready.csv`\n'
                   '- Intended exclusion: `source_row_id=9697` only\n'
                   f'- Exact subset verification: **{same}**\n')

    # Audit all German corrections using the complete corrected test file.
    check_german({'train': train, 'test': full_test}, baseline)
    # Leakage checks use ONLY the actual evaluation test file.
    near_duplicates(train, test)
    near_duplicates(train, test, col='cleaned_body')
    near_duplicates(train, test, col='processed_text', ngram_range=(1, 1))
    return finish()


if __name__ == '__main__':
    sys.exit(main())
