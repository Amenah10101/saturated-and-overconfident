"""adaptive_arc_v1.0.py -- H5 (adaptive sampling) on ARC-Challenge, same rule and same decision rule as for GSM8K and TriviaQA.

The rule is fixed in PREREGISTRATION_v1.1 section 7 (kept in later versions) and implemented in phase1_extras_v1.1.py, whose functions are reused here unchanged
(policy_row, adaptive_row, aurc_fast, interp_at). Only the data loading is new: the answer is the letter in `answer_value`, correct when it equals `correct_answer`.
Run:  python analysis/adaptive_arc_v1.0.py        (self-test: --selftest)
Writes results/summary/adaptive_arc_v1.0.txt and adaptive_arc_tables_v1.0.csv
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl
s = importlib.util.spec_from_file_location('px', os.path.join(HERE, 'phase1_extras_v1.1.py')); PX = importlib.util.module_from_spec(s); s.loader.exec_module(PX)
BH5 = 2000; SEED = 20261204; LOG = []; TABLE = []


def say(t=''):
    print(t); LOG.append(t)


def sample_lists(name):
    sm = pd.read_csv(os.path.join(pl.RES, pl.TAGS[name], 'logged', 'arc_sample.csv'), dtype={'answer_value': str, 'correct_answer': str}); out = {}
    for i, g in sm.groupby('id'):
        g = g.sort_values('sample'); gold = g['correct_answer'].iloc[0]
        out[i] = ([a if isinstance(a, str) else None for a in g['answer_value']], g['tokens_used'].to_numpy().astype(float), (lambda a, gold=gold: a is not None and a == gold))
    return out


def evaluate(L, rng):
    ks = sorted(L); n = len(ks)
    fixed = {k: np.array([PX.policy_row(L[q][0], L[q][1], L[q][2], k) for q in ks]) for k in (1, 2, 3, 4, 5)}
    ad = np.array([PX.adaptive_row(L[q][0], L[q][1], L[q][2]) for q in ks])
    def stats(arr, idx=None):
        a = arr if idx is None else arr[idx]
        return PX.aurc_fast(a[:, 0], 1 - a[:, 1]), a[:, 2].mean(), a[:, 1].mean()
    fc = [stats(fixed[k]) for k in (1, 2, 3, 4, 5)]; ac = stats(ad)
    curve = lambda cost, fcs: PX.interp_at([f[1] for f in fcs], [f[0] for f in fcs], cost)
    diff = ac[0] - curve(ac[1], fc); ds = []
    for ix in rng.integers(0, n, size=(BH5, n)):
        fcs = [stats(fixed[k], ix) for k in (1, 2, 3, 4, 5)]; a = stats(ad, ix); c1 = [f[1] for f in fcs]
        if not (min(c1) <= a[1] <= max(c1)) or any(np.diff(c1) <= 0):
            continue
        ds.append(a[0] - curve(a[1], fcs))
    lo, hi = pl.pct_ci(ds)
    return n, ad, fc, ac, diff, lo, hi


def main():
    say('=' * 100); say('H5 ON ARC-CHALLENGE: adaptive sampling vs fixed k   bootstrap %d, seed %d' % (BH5, SEED)); say('=' * 100)
    say('rule: stop after 2 samples if both agree; after 3 if 2 of 3 agree; otherwise 5. Decision (as before): supported if adaptive AURC is not worse than the fixed-k curve at the same tokens by more than 0.01 (interval upper end too).')
    rng = np.random.default_rng(SEED)
    for name in pl.TAGS:
        n, ad, fc, ac, diff, lo, hi = evaluate(sample_lists(name), rng)
        say(f'\n  ARC / {name}   n={n}   mean samples drawn by the adaptive rule: {ad[:, 3].mean():.2f}')
        say(f'    {"policy":12} {"mean tokens":>11} {"accuracy":>8} {"AURC":>7}')
        for k, f in zip((1, 2, 3, 4, 5), fc):
            say(f'    fixed k={k:<4d} {f[1]:11.1f} {f[2]:8.3f} {f[0]:7.3f}')
        say(f'    {"adaptive":12} {ac[1]:11.1f} {ac[2]:8.3f} {ac[0]:7.3f}')
        v = 'SUPPORTED' if (diff <= 0.01 and hi <= 0.01) else ('NOT CLEARLY SUPPORTED (interval upper end above 0.01)' if diff <= 0.01 else 'NOT SUPPORTED')
        say(f'    adaptive AURC minus fixed-curve AURC at the same tokens = {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]  (cost saving against fixed k=5: {100 * (1 - ac[1] / fc[4][1]):.1f}%)   H5 {v}')
        TABLE.append(dict(data='ARC', model=name, n=n, adaptive_samples=ad[:, 3].mean(), adaptive_tokens=ac[1], adaptive_acc=ac[2], adaptive_aurc=ac[0],
                          fixed5_tokens=fc[4][1], fixed5_aurc=fc[4][0], diff=diff, lo=lo, hi=hi, verdict=v))
    say('\nDONE')
    out = os.path.join(pl.RES, 'summary'); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'adaptive_arc_v1.0.txt'), 'w', encoding='utf-8').write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(out, 'adaptive_arc_tables_v1.0.csv'), index=False)


def selftest():
    import tempfile
    ok = True
    def chk(n, c):
        nonlocal ok; print(('PASS  ' if c else 'FAIL  ') + n); ok &= bool(c)
    d = tempfile.mkdtemp(); old = pl.RES; pl.RES = d
    try:
        tag = pl.TAGS['Qwen']; os.makedirs(os.path.join(d, tag, 'logged'))
        rows = []
        for q, ans in (('a1', ['B', 'B', 'C', 'D', 'A']), ('a2', ['A', 'C', 'A', 'D', 'B']), ('a3', ['A', 'B', 'C', 'D', None])):
            for k, a in enumerate(ans):
                rows.append(dict(id=q, sample=k, tokens_used=10 * (k + 1), answer_value=a, correct_answer='B'))
        pd.DataFrame(rows).to_csv(os.path.join(d, tag, 'logged', 'arc_sample.csv'), index=False)
        L = sample_lists('Qwen')
        chk('answers read and gold check works', L['a1'][0][0] == 'B' and L['a1'][2]('B') and not L['a1'][2]('C') and L['a3'][0][4] is None)
        r1 = PX.adaptive_row(*L['a1']); r2 = PX.adaptive_row(*L['a2']); r3 = PX.adaptive_row(*L['a3'])
        chk('a1: first two agree -> stops at 2, cost 10+20=30, correct', r1[3] == 2 and r1[2] == 30 and r1[1] is True and r1[0] == 1.0)
        chk('a2: 2 of 3 agree (A, C, A) -> stops at 3, majority A, wrong', r2[3] == 3 and r2[1] is False)
        chk('a3: no agreement -> 5 samples', r3[3] == 5)
    finally:
        pl.RES = old
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
