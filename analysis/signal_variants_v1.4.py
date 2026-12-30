"""signal_variants_v1.4.py -- does answer-token probability (LP) add information once the agreement count (SC) is known?

Rule fixed in PREREGISTRATION_v1.11.md, entry 29 (written before this script was run). Every number is computed here from the CSV files.
Reuses signal_variants_v1.1.py and paperlib.py unchanged (same questions, same valid set, same bootstrap helpers as the paper's tables).
No parameter is fitted. Nine cells: GSM8K (main + held-out pooled), TriviaQA (strict), ARC-Challenge, for each of the three models.
Per cell, with a 95% percentile interval from one question-level bootstrap shared by all signals (5000 resamples, seed 20261212 + cell index):
  (a) stratified AUROC of LP: share of (correct, wrong) pairs with the same SC value in which the correct answer has the higher LP (ties count 1/2);
      plus the AUROC of LP inside the stratum SC = 1 (all valid samples agree) and inside SC < 1 (evaluable with >= 20 answers, >= 5 correct, >= 5 wrong)
  (b) AUROC of SC with ties broken by LP (score = SC + 0.001 * LP) minus AUROC of SC, as a paired difference
Reading rule (entry 29): LP adds information if the interval of (b) is above 0; no detectable addition if it includes 0; LP lowers the ranking if it is below 0.
AUROC values are read against 0.5 as in entry 27.
Run from anywhere:   python analysis/signal_variants_v1.4.py
Writes: results/summary/signal_variants_v1.4.txt  and  results/summary/signal_variants_tables_v1.4.csv
Self-test (no data):   python analysis/signal_variants_v1.4.py --selftest
"""
import os, sys, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


SV = _load('sv11', os.path.join(HERE, 'signal_variants_v1.1.py'))
SEED = 20261212
EPS = 0.001                       # tie-break weight of LP; distinct SC values differ by >= 0.05 with at most five samples
MIN_N, MIN_CLASS = 20, 5
BENCHES = [('GSM8K', ['gsm8k-main', 'gsm8k-heldout']), ('TriviaQA', ['triviaqa']), ('ARC-Challenge', ['arc'])]
MODELS = ['DeepSeek', 'Qwen', 'Llama']
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def valid_mask(q):
    return (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool)


def same_value(sc):
    s = np.round(np.asarray(sc, float), 9)
    return (s[:, None] == s[None, :]).astype(float)


def strat_auroc(G, S, y, valid, W):
    """AUROC of the score behind G (G[i, j] = 1 if score i > score j, 1/2 if equal) over (correct, wrong) pairs whose S entry is 1.
    Weighted by the bootstrap counts W (one row per resample). With S all ones this is the ordinary AUROC."""
    y = np.asarray(y, bool); v = np.asarray(valid, bool)
    wp = W * (v & y); wn = W * (v & ~y)
    num = ((wp @ (G * S)) * wn).sum(1); den = ((wp @ S) * wn).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[den == 0] = np.nan
    return out


def interval(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) == 0:
        return None
    lo, hi = pl.pct_ci(d)
    return lo, hi, len(d)


def reading_auc(point, iv):
    if point is None or iv is None or np.isnan(point):
        return 'not evaluable'
    if iv[0] > 0.5:
        return 'above chance'
    if iv[1] < 0.5:
        return 'below chance'
    return 'indistinguishable from chance'


def reading_gain(iv):
    if iv is None:
        return 'not evaluable'
    if iv[0] > 0:
        return 'LP adds information'
    if iv[1] < 0:
        return 'LP lowers the ranking'
    return 'no detectable addition'


def analyse(q, seed):
    """All statistics of entry 29 for one cell. q: per-question table with got, sc_has, conf_mean, sc_agree, correct."""
    v = valid_mask(q); y = q['correct'].to_numpy(bool)
    lp = q['conf_mean'].to_numpy(float); sc = q['sc_agree'].to_numpy(float)
    n = len(q); W = pl.boot_weights(n, SV.B, seed); W1 = np.ones((1, n))
    ones = np.ones((n, n))
    sclp = sc + EPS * np.nan_to_num(lp)
    G_lp, G_sc, G_tb = (pl.pair_matrix(np.nan_to_num(x)) for x in (lp, sc, sclp))
    S = same_value(np.nan_to_num(sc))
    res = dict(n=int(v.sum()), n_correct=int(y[v].sum()), n_wrong=int((~y[v]).sum()), acc=float(y[v].mean()) if v.any() else np.nan)
    one = (np.round(np.nan_to_num(sc), 9) == 1.0)
    strata = {'all': np.ones(n, bool), 'sc=1': one, 'sc<1': ~one}
    for key, G, SS in (('auc_lp', G_lp, ones), ('auc_sc', G_sc, ones), ('auc_tb', G_tb, ones)):
        p = strat_auroc(G, SS, y, v, W1)[0]; d = strat_auroc(G, SS, y, v, W)
        res[key] = (p, interval(d))
    # (b) paired difference tie-break minus SC
    p = strat_auroc(G_tb, ones, y, v, W1)[0] - strat_auroc(G_sc, ones, y, v, W1)[0]
    d = strat_auroc(G_tb, ones, y, v, W) - strat_auroc(G_sc, ones, y, v, W)
    res['gain'] = (p, interval(d))
    # (a) stratified AUROC of LP, whole set and the two strata
    for name, m in strata.items():
        vv = v & m
        ok = (name == 'all') or (vv.sum() >= MIN_N and y[vv].sum() >= MIN_CLASS and (~y[vv]).sum() >= MIN_CLASS)
        if not ok:
            res['strat_' + name] = (None, None, int(vv.sum()), int(y[vv].sum()))
            continue
        p = strat_auroc(G_lp, S, y, vv, W1)[0]; d = strat_auroc(G_lp, S, y, vv, W)
        res['strat_' + name] = (p, interval(d), int(vv.sum()), int(y[vv].sum()))
    vals = np.round(sc[v], 9); u = np.unique(vals)
    res['sc_counts'] = {float(a): (int((vals == a).sum()), int(y[v][vals == a].sum())) for a in u}
    gaps = np.diff(u)
    res['min_sc_gap'] = float(gaps.min()) if len(gaps) else np.nan
    return res


def fmt_iv(p, iv):
    return 'n/a' if p is None or iv is None or np.isnan(p) else f'{p:.3f} [{iv[0]:.3f},{iv[1]:.3f}]'


def fmt_gain(p, iv):
    return 'n/a' if iv is None or np.isnan(p) else f'{p:+.4f} [{iv[0]:+.4f},{iv[1]:+.4f}]'


def main():
    say('=' * 118)
    say('DOES LP ADD INFORMATION TO SC? (entry 29)  bootstrap resamples %d, seed %d + cell index.  Tie-break score = SC + %.3f x LP.' % (SV.B, SEED, EPS))
    say('=' * 118)
    cell = 0; readings = {}
    for bname, benches in BENCHES:
        for m in MODELS:
            q, _ = SV.build_q(m, benches)
            r = analyse(q, SEED + cell)
            say(f'\n  {bname} / {m}   n={r["n"]}  correct {r["n_correct"]}  wrong {r["n_wrong"]}  accuracy {r["acc"]:.3f}')
            say('    answers at each SC value (n, correct): ' + ', '.join(f'{k:.2f}: {a} ({b})' for k, (a, b) in r['sc_counts'].items()))
            say(f'    smallest gap between two SC values: {r["min_sc_gap"]:.3f}' + ('' if np.isnan(r['min_sc_gap']) or r['min_sc_gap'] >= 0.05 - 1e-9 else '   <-- below 0.05: the tie-break could reorder SC, check before reading'))
            for lab, key in (('AUROC LP', 'auc_lp'), ('AUROC SC', 'auc_sc'), ('AUROC SC, ties broken by LP', 'auc_tb')):
                p, iv = r[key]; say(f'      {lab:30} {fmt_iv(p, iv)}')
            p, iv = r['gain']; rd = reading_gain(iv)
            say(f'      {"tie-break minus SC (paired)":30} {fmt_gain(p, iv)}  -> {rd}')
            readings[(bname, m)] = rd
            for name, lab in (('all', 'stratified AUROC of LP (same SC value)'), ('sc=1', 'AUROC of LP inside SC = 1'), ('sc<1', 'AUROC of LP inside SC < 1')):
                p, iv, nn, nc = r['strat_' + name]
                rr = reading_auc(p, iv)
                extra = '' if p is not None else f'  (n={nn}, correct {nc}: below the evaluability rule)'
                say(f'      {lab:40} {fmt_iv(p, iv)}  -> {rr}{extra}')
            row = dict(benchmark=bname, model=m, n=r['n'], n_correct=r['n_correct'], accuracy=r['acc'], min_sc_gap=r['min_sc_gap'])
            for key in ('auc_lp', 'auc_sc', 'auc_tb', 'gain'):
                p, iv = r[key]; row[key] = p; row[key + '_lo'] = np.nan if iv is None else iv[0]; row[key + '_hi'] = np.nan if iv is None else iv[1]
            row['gain_reading'] = rd
            for name in ('all', 'sc=1', 'sc<1'):
                p, iv, nn, nc = r['strat_' + name]; k = 'strat_' + name.replace('=', 'eq').replace('<', 'lt')
                row[k] = np.nan if p is None else p; row[k + '_lo'] = np.nan if iv is None else iv[0]; row[k + '_hi'] = np.nan if iv is None else iv[1]
                row[k + '_n'] = nn; row[k + '_reading'] = reading_auc(p, iv)
            TABLE.append(row); cell += 1
    cnt = pd.Series(list(readings.values())).value_counts()
    say('\n' + '-' * 118)
    say('COUNT OF CELLS BY READING OF (b) (a count, not a test; no correction for multiple comparisons): ' + ', '.join(f'{k}: {v}' for k, v in cnt.items()))
    say('\nDONE')
    os.makedirs(SV.OUT, exist_ok=True)
    with open(os.path.join(SV.OUT, 'signal_variants_v1.4.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(SV.OUT, 'signal_variants_tables_v1.4.csv'), index=False)
    return 0


def _brute_strat(lp, sc, y):
    """loop version of the stratified AUROC, for the self-test"""
    num = den = 0.0
    for i in range(len(y)):
        if not y[i]:
            continue
        for j in range(len(y)):
            if y[j] or round(sc[i], 9) != round(sc[j], 9):
                continue
            den += 1; num += 1.0 if lp[i] > lp[j] else (0.5 if lp[i] == lp[j] else 0.0)
    return num / den if den else np.nan


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)

    def table(lp, sc, y, got=None):
        n = len(y)
        return pd.DataFrame(dict(got=True if got is None else got, sc_has=True, conf_mean=lp, sc_agree=sc, correct=y), index=[f'k{i}' for i in range(n)])
    rng = np.random.default_rng(3); n = 400; y = rng.random(n) < .55
    levels = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    sc = np.clip(np.where(y, rng.choice(levels, n, p=[.02, .05, .13, .3, .5]), rng.choice(levels, n, p=[.3, .3, .2, .13, .07])), 0, 1)
    # case A: LP is independent noise
    A = analyse(table(rng.random(n), sc, y), 7)
    check('noise LP: stratified AUROC interval contains 0.5', A['strat_all'][1][0] <= .5 <= A['strat_all'][1][1])
    check('noise LP: tie-break gain interval contains 0', A['gain'][1][0] <= 0 <= A['gain'][1][1] and reading_gain(A['gain'][1]) == 'no detectable addition')
    # case B: LP carries information inside every SC stratum
    lpB = np.clip(0.5 + 0.25 * (y - .5) + rng.normal(0, .12, n), 0, 1)
    B = analyse(table(lpB, sc, y), 7)
    check('informative-within-strata LP: stratified AUROC above chance', reading_auc(B['strat_all'][0], B['strat_all'][1]) == 'above chance')
    check('informative-within-strata LP: tie-break gain above 0', B['gain'][1][0] > 0 and reading_gain(B['gain'][1]) == 'LP adds information')
    check('tie-break AUROC is higher than SC AUROC when LP adds information', B['auc_tb'][0] > B['auc_sc'][0])
    # case C: LP only repeats SC (a noisy copy of SC, no information beyond it)
    lpC = np.clip(sc + rng.normal(0, .08, n), 0, 1)
    C = analyse(table(lpC, sc, y), 7)
    check('LP that only repeats SC: stratified AUROC indistinguishable from chance', reading_auc(C['strat_all'][0], C['strat_all'][1]) == 'indistinguishable from chance')
    check('LP that only repeats SC: gain interval contains 0', C['gain'][1][0] <= 0 <= C['gain'][1][1])
    check('LP that only repeats SC: ordinary AUROC of LP is clearly above chance (so the stratified reading is not trivial)', reading_auc(C['auc_lp'][0], C['auc_lp'][1]) == 'above chance')
    # case D: LP reversed inside strata
    lpD = np.clip(0.5 - 0.25 * (y - .5) + rng.normal(0, .12, n), 0, 1)
    D = analyse(table(lpD, sc, y), 7)
    check('reversed LP: stratified AUROC below chance', reading_auc(D['strat_all'][0], D['strat_all'][1]) == 'below chance')
    check('reversed LP: tie-break gain below 0', reading_gain(D['gain'][1]) == 'LP lowers the ranking')
    # exact checks on small data against loops
    m = 60; ys = rng.random(m) < .5; scs = rng.choice([0.0, 0.5, 1.0], m); lps = np.round(rng.random(m), 1)
    qq = table(lps, scs, ys); res = analyse(qq, 1)
    check('stratified AUROC equals a brute-force loop', abs(res['strat_all'][0] - _brute_strat(lps, scs, ys)) < 1e-12)
    check('plain AUROC equals the library AUROC', abs(res['auc_sc'][0] - pl.auroc(scs, ys)) < 1e-12 and abs(res['auc_lp'][0] - pl.auroc(lps, ys)) < 1e-12)
    tb = scs + EPS * lps
    check('tie-break AUROC equals the library AUROC of SC + 0.001 LP', abs(res['auc_tb'][0] - pl.auroc(tb, ys)) < 1e-12)
    check('tie-break never reverses the order given by SC (all distinct pairs)', all(tb[i] > tb[j] for i in range(m) for j in range(m) if scs[i] > scs[j]))
    check('with one SC value the stratified AUROC is the ordinary AUROC of LP', abs(analyse(table(lps, np.full(m, .6), ys), 1)['strat_all'][0] - pl.auroc(lps, ys)) < 1e-12)
    check('same seed gives the same interval', analyse(qq, 1)['gain'] == analyse(qq, 1)['gain'] and analyse(qq, 1)['strat_all'][1] == analyse(qq, 1)['strat_all'][1])
    # exclusions and edge cases
    q5 = table(rng.random(n), sc, y, got=np.arange(n) >= 50); r5 = analyse(q5, 2)
    check('questions without an answer are left out', r5['n'] == n - 50 and abs(r5['auc_sc'][0] - pl.auroc(sc[50:], y[50:])) < 1e-12)
    q6 = table(rng.random(n), sc, np.zeros(n, bool)); r6 = analyse(q6, 2)
    check('one class only: not evaluable', r6['auc_sc'][1] is None and reading_gain(r6['gain'][1]) == 'not evaluable' and reading_auc(r6['auc_sc'][0], r6['auc_sc'][1]) == 'not evaluable')
    tiny = np.arange(n) < 15
    r7 = analyse(table(rng.random(n), np.where(tiny, 1.0, np.minimum(sc, 0.8)), y), 2)
    check('a stratum below the size rule (15 answers at SC = 1) is not evaluated', r7['strat_sc=1'][0] is None and r7['strat_sc=1'][2] == 15 and r7['strat_sc<1'][0] is not None)
    lo = pd.DataFrame(dict(got=True, sc_has=True, conf_mean=rng.random(30), sc_agree=np.where(np.arange(30) < 25, .5, 1.0), correct=np.arange(30) % 2 == 0), index=[f'k{i}' for i in range(30)])
    r8 = analyse(lo, 2)
    check('stratum SC = 1 with 5 answers is not evaluated', r8['strat_sc=1'][0] is None)
    check('the smallest gap between SC values is reported', abs(analyse(qq, 1)['min_sc_gap'] - 0.5) < 1e-12)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
