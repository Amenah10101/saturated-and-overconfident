"""review_additions_v1.0.py -- analyses computed after the main results (AURC and equal-mass ECE are planned metrics; the rest are exploratory).

For the nine benchmark-by-model settings of the paper, LP and SC on the same greedy answer:
  [1] AURC of LP and SC, with a paired bootstrap interval of the difference
  [2] AUROC of SC built from k = 1, 2, 3, 5 of the samples (averaged over all choices), against LP
  [3] SC minus LP in AUROC with a Bonferroni interval over the nine settings
  [4] Brier score and ECE with 10 equal-width and 10 equal-mass bins
  [5] number of GSM8K greedy generations that contain two different boxed values
Every number is computed from the CSV files.  Usage: python analysis/review_additions_v1.0.py
Writes results/summary/review_additions_v1.0.txt
"""
import os, sys, re, importlib.util
from itertools import combinations
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


SV = load('sv', os.path.join(HERE, 'signal_variants_v1.1.py'))
BENCHES = [('GSM8K', ['gsm8k-main', 'gsm8k-heldout']), ('TriviaQA', ['triviaqa']), ('ARC-Challenge', ['arc'])]
MODELS = ['DeepSeek', 'Qwen', 'Llama']
B = 5000; B_BONF = 20000; SEED = 20270101
KS = (1, 2, 3, 5)
LINES = []


def say(s=''):
    print(s); LINES.append(s)


def aurc_fast(conf, err):
    """Exact expected AURC under random tie-breaking (same definition as paperlib.aurc)."""
    o = np.argsort(-conf, kind='stable'); c = conf[o]; e = err[o]
    start = np.r_[True, c[1:] != c[:-1]]; g = np.cumsum(start) - 1
    rate = np.bincount(g, weights=e) / np.bincount(g)
    top = np.cumsum(rate[g]); k = np.arange(1, len(c) + 1)
    return float(np.mean(top / k))


def sc_subsets(q, name, benches, k):
    """for every choice of k of the five samples: share of the valid chosen samples that agree with the greedy answer
    (0 when none of the chosen samples is valid). Returns an array (number of subsets, number of questions)."""
    per = {}
    for b in benches:
        s = SV.SETKEY[b]
        g, sm = SV.load_pair(name, b)
        gv = {r['id']: r['answer_value'] for _, r in g.iterrows()}
        for i, d in sm.groupby('id'):
            vals = d.sort_values('sample')['answer_value'].tolist()
            ref = gv[i]; row = []
            for sub in combinations(range(5), k):
                v = [vals[j] for j in sub if isinstance(vals[j], str)]
                row.append((sum(a == ref for a in v) / len(v)) if (v and isinstance(ref, str)) else 0.0)
            per[f'{s}:{i}'] = row
    return np.array([per[x] for x in q.index], float).T


def ties_equal_mass(conf, y, reps=200, seed=0):
    rng = np.random.default_rng(seed); tot = 0.0
    for _ in range(reps):
        p = rng.permutation(len(conf))
        tot += pl.equal_mass_ece(conf[p], y[p])
    return tot / reps


def boxed_values(text):
    out = []
    for m in re.finditer(r'\\boxed\{', text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {'{': 1, '}': -1}.get(text[i], 0); i += 1
        v = pl.normalize(text[m.end():i - 1])
        if v is not None:
            out.append(float(v))
    return out


def main():
    R = {}
    for bi, (bname, benches) in enumerate(BENCHES):
        for mi, m in enumerate(MODELS):
            q, _ = SV.build_q(m, benches)
            valid = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool)
            y = q['correct'].to_numpy(bool)[valid]
            lp = q['conf_mean'].to_numpy(float)[valid]; sc = q['sc_agree'].to_numpy(float)[valid]
            sck = {k: sc_subsets(q, m, benches, k)[:, valid] for k in KS}
            assert np.allclose(sck[5][0], sc), (bname, m, 'five-sample SC differs from stored SC')
            R[(bname, m)] = (lp, sc, y, sck)

    say('[1] AURC (lower is better), exact expectation over ties; difference SC - LP, paired question-level bootstrap, %d resamples' % B)
    for i, ((b, m), (lp, sc, y, _)) in enumerate(R.items()):
        err = (~y).astype(float); n = len(y)
        idx = pl.boot_idx(n, B, SEED + i)
        d = np.array([aurc_fast(sc[j], err[j]) - aurc_fast(lp[j], err[j]) for j in idx])
        lo, hi = pl.pct_ci(d)
        a, c = aurc_fast(lp, err), aurc_fast(sc, err)
        assert abs(a - pl.aurc(lp, y)) < 1e-9 and abs(c - pl.aurc(sc, y)) < 1e-9
        say(f'  {b:14} {m:9} n={n:3d}  LP {a:.3f}  SC {c:.3f}  SC-LP {c - a:+.3f} [{lo:+.3f}, {hi:+.3f}]')

    say('\n[2] AUROC of LP and of SC from k samples, averaged over all choices of k of the five; difference SC(k) - LP, paired bootstrap, %d resamples' % B)
    for i, ((b, m), (lp, sc, y, sck)) in enumerate(R.items()):
        n = len(y); W = pl.boot_weights(n, B, SEED + 100 + i); v = np.ones(n, bool)
        base = pl.w_auroc(pl.pair_matrix(lp), y, v, W)
        say(f'  {b:14} {m:9} LP {pl.auroc(lp, y):.3f}')
        for k in KS:
            point = np.mean([pl.auroc(x, y) for x in sck[k]])
            d = np.mean([pl.w_auroc(pl.pair_matrix(x), y, v, W) for x in sck[k]], axis=0) - base
            lo, hi = pl.pct_ci(d)
            say(f'      SC k={k}: {point:.3f}   SC-LP {point - pl.auroc(lp, y):+.3f} [{lo:+.3f}, {hi:+.3f}]')

    say('\n[3] SC - LP in AUROC with Bonferroni intervals over 9 settings (level 1 - 0.05/9), %d resamples' % B_BONF)
    a = 100 * 0.05 / 9 / 2
    for i, ((b, m), (lp, sc, y, _)) in enumerate(R.items()):
        n = len(y); v = np.ones(n, bool); Gs, Gl = pl.pair_matrix(sc), pl.pair_matrix(lp)
        d = []
        for c in range(4):
            W = pl.boot_weights(n, B_BONF // 4, SEED + 200 + 10 * i + c)
            d.append(pl.w_auroc(Gs, y, v, W) - pl.w_auroc(Gl, y, v, W))
        d = np.concatenate(d); d = d[~np.isnan(d)]
        lo, hi = np.percentile(d, [a, 100 - a])
        say(f'  {b:14} {m:9} SC-LP {pl.auroc(sc, y) - pl.auroc(lp, y):+.3f} [{lo:+.3f}, {hi:+.3f}]')

    say('\n[4] Brier score, ECE (10 equal-width bins) and ECE (10 equal-mass bins, averaged over 200 random tie orders)')
    for (b, m), (lp, sc, y, _) in R.items():
        yy = y.astype(float)
        say(f'  {b:14} {m:9} Brier LP {pl.brier(lp, y):.3f} SC {pl.brier(sc, y):.3f} | ECE width LP {pl.ece(lp, y):.3f} SC {pl.ece(sc, y):.3f} | '
            f'ECE mass LP {ties_equal_mass(lp, yy):.3f} SC {ties_equal_mass(sc, yy):.3f}')

    gap = []
    for (b, m), (lp, sc, y, _) in R.items():
        yy = y.astype(float)
        gap += [abs(pl.ece(c, y) - ties_equal_mass(c, yy)) for c in (lp, sc)]
    say(f'  largest difference between equal-width and equal-mass ECE: {max(gap):.4f}')

    say('\n[5] GSM8K greedy generations with two or more different boxed values')
    for m in MODELS:
        tot = two = 0
        for b in BENCHES[0][1]:
            g, _ = SV.load_pair(m, b)
            for t in g['model_answer']:
                tot += 1
                two += isinstance(t, str) and len(set(boxed_values(t))) > 1
        say(f'  {m:9} {two} of {tot}')

    with open(os.path.join(pl.RES, 'summary', 'review_additions_v1.0.txt'), 'w') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
