"""signal_variants_v1.3.py -- intervals for LP and SC on the copying-test subsets (GSM8K answers with and without an earlier mention).

Rule fixed in PREREGISTRATION_v1.10.md, entry 27 (written before this script was run). Every number is computed here.
Reuses signal_variants_v1.2.py (which reuses signal_variants_v1.1.py) unchanged: same questions, same subsets, same span re-derivation.
Adds only: the AUROC of LP and of SC in each subset with a 95% percentile interval (question-level bootstrap, 5000 resamples, seed 20261211),
and the reading of the LP interval against 0.5. It also repeats the paired SC - LP numbers of entry 21 with the seeds of entry 21, so they can be
compared with results/summary/signal_variants_v1.2.txt.
Run from anywhere:   python analysis/signal_variants_v1.3.py
Needs the GSM8K greedy token logs (results/<model>/logged/gsm8k-*_greedy.tokens.jsonl.gz) and the local tokenizers of the three models.
Writes: results/summary/signal_variants_v1.3.txt  and  results/summary/signal_variants_tables_v1.3.csv
Self-test (no data, no tokenizer):   python analysis/signal_variants_v1.3.py --selftest
"""
import os, sys, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('sv12', os.path.join(HERE, 'signal_variants_v1.2.py'))
V2 = importlib.util.module_from_spec(_s); _s.loader.exec_module(V2)
SV = V2.SV; pl = SV.pl; TAGS = V2.TAGS
SEED = 20261211
BENCHES = V2.BENCHES
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def answered(q):
    return (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool)


def auroc_interval(q, mask, col, seed):
    """AUROC of column col on the answered questions in mask, with a 95% percentile interval from the question-level bootstrap.
    Returns (point, lo, hi, number of usable resamples), or None when the subset is empty or has one class only."""
    m = answered(q) & mask.to_numpy().astype(bool)
    y = q['correct'].to_numpy(bool)
    if m.sum() == 0 or y[m].all() or (~y[m]).all():
        return None
    x = np.nan_to_num(q[col].to_numpy(float))
    W = pl.boot_weights(len(q), SV.B, seed)
    d = pl.w_auroc(pl.pair_matrix(x), y, m, W)
    d = d[~np.isnan(d)]
    lo, hi = pl.pct_ci(d)
    return pl.auroc(x[m], y[m]), lo, hi, int(len(d))


def reading(iv):
    """entry 27: reading of an AUROC interval against 0.5"""
    if iv is None:
        return 'not evaluable'
    if iv[1] > 0.5:
        return 'above chance'
    if iv[2] < 0.5:
        return 'below chance'
    return 'indistinguishable from chance'


def fmt(iv):
    return 'n/a' if iv is None else f'{iv[0]:.3f} [{iv[1]:.3f},{iv[2]:.3f}]'


def main():
    say('=' * 110)
    say('COPYING TEST, INTERVALS (entry 27): LP and SC AUROC with 95%% intervals on GSM8K (main + held-out) answers with and without an earlier mention.  bootstrap resamples %d, seed %d' % (SV.B, SEED))
    say('=' * 110)
    for mi, name in enumerate(TAGS):
        q, _ = SV.build_q(name, BENCHES)
        o, why = SV.token_variants(name, BENCHES, q)
        if o is None:
            say(f'  {name:9} skipped: {why}'); return 1
        stats, reasons = o
        say(f'\n  {name}: span re-derivation reproduces {stats["ok"]} of {stats["rows"]} answered questions' + (f'; excluded {stats["bad"]}: {reasons}' if stats['bad'] else ''))
        if stats['ok'] < 0.95 * stats['rows']:
            say('    too few rows reproduce the stored statistics; skipped'); return 1
        has = q['has_prev'] == 1.0; known = q['has_prev'].notna()
        base = pd.Series(answered(q), index=q.index) & known
        for k, (lab, mask) in enumerate((('no earlier mention', (~has) & known), ('earlier mention', has & known))):
            m = mask & base
            lp = auroc_interval(q, mask & known, 'conf_mean', SEED + 10 * mi + k)
            sc = auroc_interval(q, mask & known, 'sc_agree', SEED + 10 * mi + k)
            r = V2.subset_compare(q, mask, V2.SEED + 10 * mi + k)   # the seeds of entry 21
            say(f'    {lab:19} n={int(m.sum()):4d}  correct {int(q.loc[m, "correct"].sum()):3d}  wrong {int((~q.loc[m, "correct"].astype(bool)).sum()):3d}')
            say(f'        AUROC LP {fmt(lp)}  -> {reading(lp)}')
            say(f'        AUROC SC {fmt(sc)}  -> {reading(sc)}')
            say('        SC - LP (entry 21 seeds) ' + ('not evaluable' if r is None else SV.fmt_ci(r['sc_minus_lp'])))
            TABLE.append(dict(model=name, subset=lab, n=int(m.sum()), n_correct=int(q.loc[m, 'correct'].sum()),
                              lp_auc=np.nan if lp is None else lp[0], lp_lo=np.nan if lp is None else lp[1], lp_hi=np.nan if lp is None else lp[2], lp_reading=reading(lp),
                              sc_auc=np.nan if sc is None else sc[0], sc_lo=np.nan if sc is None else sc[1], sc_hi=np.nan if sc is None else sc[2], sc_reading=reading(sc),
                              sc_minus_lp=np.nan if r is None else r['sc_minus_lp'][0], diff_lo=np.nan if r is None else r['sc_minus_lp'][1], diff_hi=np.nan if r is None else r['sc_minus_lp'][2]))
    say('\nDONE')
    os.makedirs(SV.OUT, exist_ok=True)
    with open(os.path.join(SV.OUT, 'signal_variants_v1.3.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(SV.OUT, 'signal_variants_tables_v1.3.csv'), index=False)
    return 0


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)
    rng = np.random.default_rng(11); n = 300; y = rng.random(n) < .55
    q = pd.DataFrame(dict(got=True, sc_has=True, conf_mean=rng.random(n), sc_agree=np.where(y, .85, .25) + rng.normal(0, .05, n), correct=y), index=[f'k{i}' for i in range(n)])
    mask = pd.Series(np.ones(n, bool), index=q.index)
    iv_noise = auroc_interval(q, mask, 'conf_mean', 5)
    iv_signal = auroc_interval(q, mask, 'sc_agree', 5)
    check('noise LP: interval contains 0.5', iv_noise[1] <= 0.5 <= iv_noise[2])
    check('noise LP: reading is indistinguishable from chance', reading(iv_noise) == 'indistinguishable from chance')
    check('informative SC: interval above 0.5', iv_signal[1] > 0.5 and reading(iv_signal) == 'above chance')
    check('point estimate equals the library AUROC', abs(iv_signal[0] - pl.auroc(q['sc_agree'].to_numpy(float), y)) < 1e-12)
    check('interval brackets the point estimate', iv_signal[1] <= iv_signal[0] <= iv_signal[2])
    q2 = q.copy(); q2['conf_mean'] = np.where(y, rng.random(n) * .3, .7 + rng.random(n) * .3)
    check('reversed LP: reading is below chance', reading(auroc_interval(q2, mask, 'conf_mean', 5)) == 'below chance')
    check('same seed gives the same interval', auroc_interval(q, mask, 'sc_agree', 5) == iv_signal)
    half = pd.Series(np.arange(n) < 40, index=q.index)
    sub = auroc_interval(q, half, 'conf_mean', 5)
    check('small subset gives a wider interval than the full set (noise signal)', (sub[2] - sub[1]) > (iv_noise[2] - iv_noise[1]))
    q3 = q.copy(); q3['correct'] = False
    check('one class only: not evaluable', auroc_interval(q3, mask, 'sc_agree', 5) is None and reading(None) == 'not evaluable')
    q4 = q.copy(); q4.loc[q4.index[:50], 'got'] = False
    full = auroc_interval(q4, mask, 'sc_agree', 5)
    check('questions without an answer are left out of the subset', full is not None and abs(full[0] - pl.auroc(q4['sc_agree'].to_numpy(float)[50:], y[50:])) < 1e-12)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
