"""signal_variants_v1.2.py -- copying test: does the SC advantage over LP survive on GSM8K answers that are NOT a repeat of an earlier mention?

Rule fixed in PREREGISTRATION_v1.8.md, entry 21 (written before this script was run). Every number is computed here.
This file reuses signal_variants_v1.1.py unchanged (span re-derivation, previous-mention detection, paired bootstrap) and adds only this test.
Run from anywhere:   python analysis/signal_variants_v1.2.py
Needs the GSM8K greedy token logs (results/<model>/logged/gsm8k-*_greedy.tokens.jsonl.gz) and the local tokenizers of the three models.
Writes: results/summary/signal_variants_v1.2.txt  and  results/summary/signal_variants_tables_v1.2.csv
Self-test (no data, no tokenizer):   python analysis/signal_variants_v1.2.py --selftest
"""
import os, sys, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('sv11', os.path.join(HERE, 'signal_variants_v1.1.py'))
SV = importlib.util.module_from_spec(_s); _s.loader.exec_module(SV)
pl = SV.pl; TAGS = SV.TAGS
SEED = 20261205; MARGIN = 0.10
BENCHES = ['gsm8k-main', 'gsm8k-heldout']
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def outcome(res):
    """entry 21: per-model outcome from the paired interval of SC - LP on the subset"""
    if res is None or not np.isfinite(res['sc_minus_lp'][0]):
        return 'not evaluable'
    lo, hi = res['sc_minus_lp'][1], res['sc_minus_lp'][2]
    if lo > 0:
        return 'gap persists'
    if hi < MARGIN:
        return 'gap closes'
    return 'inconclusive'


def overall(outs):
    n_close = sum(o == 'gap closes' for o in outs); n_pers = sum(o == 'gap persists' for o in outs)
    if n_close >= 2:
        return 'SUPPORTED (the gap closes in at least two models)'
    if n_pers >= 2:
        return 'CONTRADICTED (the gap persists in at least two models)'
    return 'INCONCLUSIVE'


def subset_compare(q, mask, seed):
    """AUROC of LP and SC and paired bootstrap of SC - LP on the questions in mask; None if a class is missing"""
    ans = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool)
    m = ans & mask.to_numpy().astype(bool)
    y = q['correct'].to_numpy(bool)
    if m.sum() == 0 or y[m].all() or (~y[m]).all():
        return None
    return SV.compare(q, [], seed, subset=pd.Series(mask.to_numpy().astype(bool) & ans, index=q.index))


def main():
    say('=' * 110)
    say('COPYING TEST (entry 21): SC vs LP on GSM8K (main + held-out) answers with and without an earlier mention.  bootstrap resamples %d, seed %d, margin %.2f' % (SV.B, SEED, MARGIN))
    say('=' * 110)
    outs = []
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
        base = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()) & known
        res = {}
        for lab, mask in (('no earlier mention', (~has) & known), ('earlier mention', has & known)):
            r = subset_compare(q, mask, SEED + 10 * mi + (0 if lab.startswith('no') else 1))
            res[lab] = r
            m = (mask & base)
            say(f'    {lab:19} n={int(m.sum()):4d}  accuracy {q.loc[m, "correct"].mean():.3f}  mean LP {q.loc[m, "conf_mean"].mean():.4f}  share LP>0.99 {(q.loc[m, "conf_mean"] > 0.99).mean():.3f}  '
                + ('AUROC not evaluable (one class only)' if r is None else
                   f'AUROC LP {r["auc_lp"]:.3f}  SC {r["auc_sc"]:.3f}  SC - LP {SV.fmt_ci(r["sc_minus_lp"])}'))
            TABLE.append(dict(model=name, subset=lab, n=int(m.sum()), acc=float(q.loc[m, 'correct'].mean()), mean_lp=float(q.loc[m, 'conf_mean'].mean()),
                              share_lp_gt_99=float((q.loc[m, 'conf_mean'] > 0.99).mean()),
                              auc_lp=np.nan if r is None else r['auc_lp'], auc_sc=np.nan if r is None else r['auc_sc'],
                              sc_minus_lp=np.nan if r is None else r['sc_minus_lp'][0], lo=np.nan if r is None else r['sc_minus_lp'][1], hi=np.nan if r is None else r['sc_minus_lp'][2]))
        oc = outcome(res['no earlier mention']); outs.append(oc)
        say(f'    outcome on the subset without an earlier mention: {oc}')
    say('\n  OVERALL (entry 21): ' + overall(outs))
    say('\nDONE')
    os.makedirs(SV.OUT, exist_ok=True)
    with open(os.path.join(SV.OUT, 'signal_variants_v1.2.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(SV.OUT, 'signal_variants_tables_v1.2.csv'), index=False)
    return 0


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)
    mk = lambda lo, hi: dict(sc_minus_lp=(0.1, lo, hi))
    check('interval above zero: gap persists', outcome(mk(0.02, 0.30)) == 'gap persists')
    check('interval spans zero, upper end below 0.10: gap closes', outcome(mk(-0.05, 0.08)) == 'gap closes')
    check('interval below zero: gap closes', outcome(mk(-0.20, -0.02)) == 'gap closes')
    check('interval spans zero, upper end 0.25: inconclusive', outcome(mk(-0.10, 0.25)) == 'inconclusive')
    check('upper end exactly 0.10 is not below the margin: inconclusive', outcome(mk(-0.10, 0.10)) == 'inconclusive')
    check('missing result: not evaluable', outcome(None) == 'not evaluable')
    check('two closes: supported', overall(['gap closes', 'gap closes', 'inconclusive']).startswith('SUPPORTED'))
    check('two persists: contradicted', overall(['gap persists', 'gap persists', 'gap closes']).startswith('CONTRADICTED'))
    check('mixed: inconclusive', overall(['gap closes', 'gap persists', 'inconclusive']) == 'INCONCLUSIVE')
    # subset_compare on synthetic data: SC separates, LP is noise, subset restricted
    rng = np.random.default_rng(3); n = 400; y = rng.random(n) < .5
    q = pd.DataFrame(dict(got=True, sc_has=True, conf_mean=rng.random(n), sc_agree=np.where(y, .8, .2) + rng.normal(0, .05, n), correct=y), index=[f'k{i}' for i in range(n)])
    mask = pd.Series(np.arange(n) < 200, index=q.index)
    r = subset_compare(q, mask, 5)
    check('subset size respected (200 questions)', r['n'] == 200)
    check('SC clearly better than noise LP on the subset: gap persists', outcome(r) == 'gap persists')
    q2 = q.copy(); q2['correct'] = False
    check('one class only in the subset: not evaluable', subset_compare(q2, mask, 5) is None)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
