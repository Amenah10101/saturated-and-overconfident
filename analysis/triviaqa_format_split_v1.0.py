#!/usr/bin/env python3
"""triviaqa_format_split_v1.0.py -- LP and SC on TriviaQA, split by how the greedy answer was extracted.

Not pre-specified: added after a pre-submission review. The split conditions on a format the model chose,
so it describes where the gap comes from and is not a corrected estimate. Strict grading, the same
questions and definitions as the main TriviaQA table: LP is conf_mean of the greedy answer, SC is the share of
valid samples whose answer_value equals the greedy one. 95% percentile intervals from a question-level
bootstrap with 5000 resamples.

Run from the repository root:  python analysis/triviaqa_format_split_v1.0.py
"""
import csv, os
import numpy as np

csv.field_size_limit(10**9)
MODELS = [('DeepSeek', 'deepseek-r1-1.5b'), ('Qwen', 'qwen2.5-1.5b-instruct'), ('Llama', 'llama3.2-1b')]
BOOT, SEED = 5000, 0
OUT = 'results/summary/triviaqa_format_split_v1.0.txt'


def read(tag, name):
    with open(f'results/{tag}/logged/{name}.csv', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def auroc(y, s):
    """Probability that a correct answer scores above a wrong one; ties count one half."""
    pos, neg = s[y], np.sort(s[~y])
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    return (np.searchsorted(neg, pos, 'left') + np.searchsorted(neg, pos, 'right')).sum() / 2 / (len(pos) * len(neg))


def load(tag):
    samples = {}
    for r in read(tag, 'triviaqa_sample'):
        samples.setdefault(r['id'], []).append(r)
    rows = []
    for r in read(tag, 'triviaqa_greedy'):
        v = r['answer_value']
        valid = [x for x in samples.get(r['id'], []) if x['answer_value'] != '']
        if v == '' or not valid or r['conf_mean'] == '':
            continue
        rows.append((r['method'], r['is_correct'] in ('True', '1'), float(r['conf_mean']),
                     sum(x['answer_value'] == v for x in valid) / len(valid), len(r['model_answer'])))
    return rows


def describe(rows):
    y = np.array([r[1] for r in rows], bool)
    lp = np.array([r[2] for r in rows])
    sc = np.array([r[3] for r in rows])
    rng = np.random.default_rng(SEED)
    diffs = [auroc(y[i], sc[i]) - auroc(y[i], lp[i]) for i in rng.integers(0, len(y), (BOOT, len(y)))]
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return (f'n={len(y):4d}  correct={y.sum():3d}  accuracy={y.mean():.3f}  LP={auroc(y, lp):.3f}  '
            f'SC={auroc(y, sc):.3f}  SC-LP={auroc(y, sc) - auroc(y, lp):+.3f} [{lo:+.3f}, {hi:+.3f}]  '
            f'median answer chars={int(np.median([r[4] for r in rows]))}')


def main():
    lines = ['TRIVIAQA BY ANSWER FORMAT (strict grading; not pre-specified)']
    for name, tag in MODELS:
        rows = load(tag)
        lines += ['', name, f'  {"all":10} {describe(rows)}']
        for method in sorted({r[0] for r in rows}):
            lines.append(f'  {method:10} {describe([r for r in rows if r[0] == method])}')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
