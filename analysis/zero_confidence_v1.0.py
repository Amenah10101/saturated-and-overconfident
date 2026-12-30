"""zero_confidence_v1.0.py -- do the SC vs LP results depend on dropping questions without a usable answer?

Rule fixed in PREREGISTRATION_v1.8.md, entry 22 (written before this script was run). Every number is computed here from the CSV files.
Every question of a set is kept. A question gets confidence 0 for BOTH signals when either signal is missing:
  (i) no parseable greedy answer, or (ii) a greedy answer but no valid sample (SC undefined).
Correctness is unchanged (no answer counts as wrong; a correct greedy answer with no valid sample stays correct).
Run from anywhere:   python analysis/zero_confidence_v1.0.py
Writes: results/summary/zero_confidence_v1.0.txt  and  results/summary/zero_confidence_tables_v1.0.csv
Self-test:           python analysis/zero_confidence_v1.0.py --selftest
"""
import os, sys, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('sv11', os.path.join(HERE, 'signal_variants_v1.1.py'))
SV = importlib.util.module_from_spec(_s); _s.loader.exec_module(SV)
pl = SV.pl; P1 = SV.P1; TAGS = SV.TAGS
SEED = 20261205; B = 5000
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def zero_fill(q):
    """returns lp0, sc0 (both zeroed where either signal is missing), and the counts per reason"""
    usable = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool)
    lp0 = np.where(usable, q['conf_mean'].to_numpy(float), 0.0); sc0 = np.where(usable, q['sc_agree'].to_numpy(float), 0.0)
    no_ans = int((~q['got'].to_numpy(bool)).sum())
    got_nosample = int((q['got'].to_numpy(bool) & ~usable).sum())
    return lp0, sc0, usable, no_ans, got_nosample


def evaluate(q, seed):
    lp0, sc0, usable, no_ans, got_ns = zero_fill(q)
    y = q['correct'].to_numpy(bool); n = len(q); W = pl.boot_weights(n, B, seed); allv = np.ones(n, bool)
    d = P1.paired_diff(sc0, lp0, y, allv, W)
    m_lp = P1.point_metrics(lp0, y); m_sc = P1.point_metrics(sc0, y)
    return dict(n=n, acc=float(y.mean()), no_answer=no_ans, answered_no_sample=got_ns, n_usable=int(usable.sum()),
                auc_lp=d[5], auc_sc=d[4], diff=d[0], lo=d[1], hi=d[2], ece_lp=m_lp['ece'], ece_sc=m_sc['ece'])


def main():
    say('=' * 110)
    say('ZERO-CONFIDENCE SENSITIVITY (entry 22): all questions kept; confidence 0 for both signals when either is missing.  bootstrap %d, seed %d' % (B, SEED))
    say('=' * 110)
    say(f'\n  {"set":22} {"model":9} {"n":>4} {"acc":>6} {"no ans":>6} {"ans, no sample":>14} | {"AUROC LP":>8} {"AUROC SC":>8} | {"SC - LP [95% CI]":>24} | {"ECE LP":>7} {"ECE SC":>7} | Table 1 (usable only)')
    for gi, (gname, benches) in enumerate(SV.GROUPS.items()):
        for mi, name in enumerate(TAGS):
            q, _ = SV.build_q(name, benches)
            r = evaluate(q, SEED + 100 * gi + mi)
            usable = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool)
            W = pl.boot_weights(len(q), B, SEED + 100 * gi + mi)
            base = P1.paired_diff(q['sc_agree'].to_numpy(float), q['conf_mean'].to_numpy(float), q['correct'].to_numpy(bool), usable, W)
            flip = (np.sign(r['diff']) != np.sign(base[0])) or ((r['lo'] > 0 or r['hi'] < 0) != (base[1] > 0 or base[2] < 0))
            say(f'  {gname:22} {name:9} {r["n"]:4d} {r["acc"]:6.3f} {r["no_answer"]:6d} {r["answered_no_sample"]:14d} | {r["auc_lp"]:8.3f} {r["auc_sc"]:8.3f} | '
                f'{SV.fmt_ci((r["diff"], r["lo"], r["hi"])):>24} | {r["ece_lp"]:7.3f} {r["ece_sc"]:7.3f} | n={int(usable.sum())} {SV.fmt_ci(base[:3])}  sign or significance changed: {"YES" if flip else "no"}')
            TABLE.append(dict(group=gname, model=name, **r, usable_diff=base[0], usable_lo=base[1], usable_hi=base[2], changed=bool(flip)))
    say('\nDONE')
    os.makedirs(SV.OUT, exist_ok=True)
    with open(os.path.join(SV.OUT, 'zero_confidence_v1.0.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(SV.OUT, 'zero_confidence_tables_v1.0.csv'), index=False)
    return 0


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)
    q = pd.DataFrame(dict(got=[True, True, True, False], sc_has=[True, True, False, False], conf_mean=[.9, .8, .99, np.nan], sc_agree=[1., .2, np.nan, np.nan],
                          correct=[True, False, True, False]), index=list('abcd'))
    lp0, sc0, usable, no_ans, got_ns = zero_fill(q)
    check('usable = first two questions', list(usable) == [True, True, False, False])
    check('LP of the answered question without sample is zeroed', list(lp0) == [.9, .8, 0., 0.])
    check('SC zeroed for both unusable questions', list(sc0) == [1., .2, 0., 0.])
    check('counts: one unanswered, one answered without sample', no_ans == 1 and got_ns == 1)
    check('correctness untouched: correct answer without sample stays correct', bool(q['correct'].iloc[2]))
    rng = np.random.default_rng(2); n = 300; y = rng.random(n) < .6
    q2 = pd.DataFrame(dict(got=True, sc_has=True, conf_mean=rng.random(n), sc_agree=np.where(y, .8, .2) + rng.normal(0, .05, n), correct=y), index=[f'k{i}' for i in range(n)])
    r = evaluate(q2, 1)
    check('all usable: n kept, nothing zeroed', r['n'] == n and r['no_answer'] == 0 and r['answered_no_sample'] == 0)
    check('SC beats noise LP: interval above zero', r['lo'] > 0)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
