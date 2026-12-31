"""grading_check_v1.0.py -- how much do GSM8K parsing errors change the results?

The runner stored the text of the first \\boxed{...} up to its first closing brace, or the last number in the text.
This sometimes differs from the number the model wrote: a fraction or mixed number read as one of its parts, a sum
read as its first term, or a lost minus sign. This script finds those cases in the saved text, grades them again in a
temporary copy of the repository, reruns the GSM8K analyses on the original and the corrected copy, and compares.
It does not change any file in results/<model>/. Takes several minutes. Needs no tokenizer and no GPU.

Run from anywhere:   python analysis/grading_check_v1.0.py
Writes:              results/summary/grading_check_v1.0.txt
"""
import glob, gzip, json, os, re, shutil, subprocess, sys, tempfile
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = [['analysis/phase1_analysis_v1.0.py'], ['analysis/phase1_replication_boxed_v1.0.py'],
           ['analysis/phase1_extras_v1.1.py'], ['analysis/rerun4096_v1.0.py'], ['analysis/probe_analysis_v1.1.py'],
           ['analysis/signal_variants_v1.4.py'], ['analysis/extraction_split_v1.0.py'],
           ['analysis/zero_confidence_v1.0.py'], ['analysis/lp_precision_check_v1.0.py', '--analyze-only'],
           ['src/masking_test_v1.0.py', 'analyze'], ['src/masking_test_v1.1.py', 'analyze']]


def first_box(text):
    m = re.search(r'\\boxed\{', text)
    if not m:
        return None
    depth, i = 1, m.end()
    while i < len(text) and depth:
        depth += {'{': 1, '}': -1}.get(text[i], 0)
        i += 1
    return None if depth else text[m.end():i - 1]


def arithmetic(s):
    """Value of a written number or plain arithmetic; None for algebra or words."""
    m = re.fullmatch(r'\s*(\d+)\s*\\[dt]?frac\{(\d+)\}\{(\d+)\}\s*', s)
    if m:
        return int(m[1]) + int(m[2]) / int(m[3])
    m = re.fullmatch(r'\s*(\d+)\.?\\overline\{(\d)\}\s*', s)
    if m:
        return int(m[1]) + int(m[2]) / 9
    for old in ('\\left', '\\right', '\\$', '$', '\\,', '\\!', '{,}', ',', '\\%', '%'):
        s = s.replace(old, '')
    s = re.sub(r'\\(text|mathrm|textbf)\s*\{[^{}]*\}', '', s)
    for _ in range(3):
        s = re.sub(r'\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}', r'((\1)/(\2))', s)
    s = s.replace('\\times', '*').replace('\\cdot', '*').replace('\\div', '/').strip().rstrip('.')
    s = s.split('=')[-1]
    if not re.fullmatch(r'[\d\.\s\+\-\*/\(\)]+', s) or re.search(r'[\d\)]\s*\(', s):
        return None
    try:
        return float(eval(s, {'__builtins__': {}}))
    except Exception:
        return None


def written_value(text, method, stored):
    if method == 'boxed':
        box = first_box(text)
        return None if box is None else arithmetic(box)
    numbers = list(re.finditer(r'-?\d[\d,]*(\.\d+)?', text))
    if not numbers:
        return None
    start = numbers[-1].start()
    head, last = text[max(0, start - 40):start], float(numbers[-1][0].replace(',', ''))
    frac = re.search(r'(?:(\d+) )?(\d+)\s*/\s*$', head)
    if frac and last:
        return int(frac[1] or 0) + int(frac[2]) / last
    frac = re.search(r'\\frac\{(\d+)\}\{$', head)
    if frac and last:
        return int(frac[1]) / last
    return -stored if re.search(r'-\s*\\?\$\s*$', head) else None


def rewrite(frame, path):
    crlf = b'\r\n' in open(path, 'rb').read(4000)
    frame.to_csv(path, index=False, lineterminator='\r\n' if crlf else '\n')


def correct_copy(root):
    answered, fixes, wrong_greedy = 0, [], []
    for path in sorted(glob.glob(os.path.join(root, 'results', '*', 'logged', 'gsm8k*.csv'))):
        tokens = path[:-4] + '.tokens.jsonl.gz'
        if not os.path.exists(tokens):
            continue
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        with gzip.open(tokens, 'rt', encoding='utf-8') as f:
            text = {(r['id'], str(r.get('sample', 0))): r['text'] for r in map(json.loads, f)}
        changed = False
        for i, r in d.iterrows():
            if r['got_final_answer'] != 'True' or r['answer_value'] in ('', 'nan'):
                continue
            answered += 1
            stored = float(r['answer_value'])
            value = written_value(text[(r['id'], r['sample'])], r['method'], stored)
            if value is None or abs(value - stored) <= 1e-6:
                continue
            grade = str(abs(value - float(r['correct_answer'])) < 1e-6)
            name = os.path.relpath(path, root).replace(os.sep, '/')
            fixes.append((name, r['id'], r['sample'], stored, value, r['is_correct'], grade))
            if grade != r['is_correct'] and path.endswith('_greedy.csv') and 'rerun' not in path:
                wrong_greedy.append((os.path.dirname(path), 'main' if '-main_' in path else 'heldout', r['id'], grade))
            d.at[i, 'answer_value'], d.at[i, 'is_correct'] = repr(float(value)), grade
            changed = True
        if changed:
            rewrite(d, path)
    for folder, part, qid, grade in wrong_greedy:          # derived files that keep their own copy of the grade
        for path in glob.glob(os.path.join(folder, 'gsm8k_masking_v1.*.csv')):
            d = pd.read_csv(path, dtype=str, keep_default_na=False)
            d.loc[d['key'] == f'{part}:{qid}', 'correct'] = '1' if grade == 'True' else '0'
            rewrite(d, path)
        path = os.path.join(folder, f'gsm8k-{part}_probe.csv')
        if os.path.exists(path):
            d = pd.read_csv(path, dtype=str, keep_default_na=False)
            d.loc[d['id'] == qid, 'final_correct'] = grade
            rewrite(d, path)
    return answered, fixes


def run_all(root):
    env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONIOENCODING='utf-8')
    for script in SCRIPTS:
        done = subprocess.run([sys.executable] + script, cwd=root, env=env, capture_output=True, text=True,
                              encoding='utf-8', errors='replace')
        if done.returncode:
            sys.exit(f'{script[0]} failed:\n{done.stderr[-2000:]}')
        print('  ran', script[0])


def compare(a_root, b_root):
    largest_gap, flips = 0.0, 0
    for path in sorted(glob.glob(os.path.join(a_root, 'results', 'summary', '*.csv'))):
        a, b = pd.read_csv(path), pd.read_csv(os.path.join(b_root, 'results', 'summary', os.path.basename(path)))
        if 'diff' in a:
            gap = (a['diff'] - b['diff']).abs().max()
            largest_gap = largest_gap if pd.isna(gap) else max(largest_gap, gap)
    pattern = r'\[\s*([-+]?\d*\.\d+)\s*,\s*([-+]?\d*\.\d+)\s*\]'
    side = lambda lo, hi, c: 1 if float(lo) > c else -1 if float(hi) < c else 0
    for path in sorted(glob.glob(os.path.join(a_root, 'results', 'summary', '*.txt'))):
        other = os.path.join(b_root, 'results', 'summary', os.path.basename(path))
        for x, y in zip(open(path, encoding='utf-8', errors='replace'), open(other, encoding='utf-8', errors='replace')):
            for p, q in zip(re.findall(pattern, x), re.findall(pattern, y)):
                flips += sum(side(*p, c) != side(*q, c) for c in (0, 0.5))
    return largest_gap, flips


def qwen_pooled(root):
    d = pd.read_csv(os.path.join(root, 'results', 'summary', 'phase1_tables_v1.0.csv'))
    r = d[(d['table'] == 'H1_paired') & (d['model'] == 'Qwen') & (d['set'] == 'pooled')].iloc[0]
    frames = [pd.read_csv(os.path.join(root, 'results', 'qwen2.5-1.5b-instruct', 'logged', f'gsm8k-{s}_greedy.csv'),
                          dtype=str) for s in ('main', 'heldout')]
    g = pd.concat(frames)
    valid = g[g['got_final_answer'] == 'True']
    return (valid['is_correct'] == 'True').mean(), r['diff']


def main():
    with tempfile.TemporaryDirectory() as tmp:
        keep = shutil.ignore_patterns('.git', '__pycache__')
        a_root, b_root = os.path.join(tmp, 'original'), os.path.join(tmp, 'corrected')
        shutil.copytree(ROOT, a_root, ignore=keep)
        shutil.copytree(ROOT, b_root, ignore=keep)
        answered, fixes = correct_copy(b_root)
        print('Running the analyses on the original data')
        run_all(a_root)
        print('Running the analyses on the corrected data')
        run_all(b_root)
        gap, flips = compare(a_root, b_root)
        (acc0, diff0), (acc1, diff1) = qwen_pooled(a_root), qwen_pooled(b_root)
    regraded = [f for f in fixes if f[5] != f[6]]
    lines = ['GSM8K parsing errors and their effect (analysis/grading_check_v1.0.py)', '',
             f'answered generations checked: {answered}',
             f'stored value differs from the written value: {len(fixes)}',
             f'grade changes: {len(regraded)}', '']
    lines += [f'  {f[0]}  {f[1]} sample {f[2]}: stored {f[3]:g}, written {f[4]:.4g}, grade {f[5]} -> {f[6]}' for f in regraded]
    lines += ['', f'Qwen GSM8K pooled accuracy: {acc0:.3f} -> {acc1:.3f}',
              f'Qwen GSM8K pooled AUROC of SC minus LP: {diff0:+.3f} -> {diff1:+.3f}',
              f'largest change in any SC minus signal AUROC difference: {gap:.3f}',
              f'intervals that change side of 0 or 0.5: {flips}',
              'Analyses that need the model tokenizers are not repeated.']
    out = os.path.join(ROOT, 'results', 'summary', 'grading_check_v1.0.txt')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
