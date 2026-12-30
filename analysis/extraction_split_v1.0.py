"""extraction_split_v1.0.py -- does the SC advantage on GSM8K depend on how the answer span was found (boxed answer vs last number in the text)?

Rule fixed in PREREGISTRATION_v1.9.md, entry 25 (written before this script was run). CSV files only; every number is computed here.
Run from anywhere:   python analysis/extraction_split_v1.0.py
Writes: results/summary/extraction_split_v1.0.txt  and  results/summary/extraction_split_tables_v1.0.csv
Self-test:           python analysis/extraction_split_v1.0.py --selftest
"""
import os, sys, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('sv11', os.path.join(HERE, 'signal_variants_v1.1.py'))
SV = importlib.util.module_from_spec(_s); _s.loader.exec_module(SV)
TAGS = SV.TAGS
SEED = 20261206; MIN_N = 20; MIN_CLASS = 5
BENCHES = ['gsm8k-main', 'gsm8k-heldout']; MODELS = ['Qwen', 'Llama']; METHODS = ['boxed', 'plain-last-number']
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def evaluable(y, m):
    k = int(y[m].sum()); return int(m.sum()) >= MIN_N and k >= MIN_CLASS and int(m.sum()) - k >= MIN_CLASS


def holds(res):
    """gap holds in a subset if the interval of SC - LP lies above zero"""
    return res is not None and res['sc_minus_lp'][1] > 0


def outcome(res_by_method):
    r = [res_by_method.get(m) for m in METHODS]
    if any(x is None for x in r):
        return 'not evaluable (' + ', '.join(m for m, x in zip(METHODS, r) if x is None) + ')'
    h = [holds(x) for x in r]
    if all(h):
        return 'gap holds in both subsets'
    if any(h):
        return 'gap holds in one subset only (' + METHODS[h.index(True)] + ')'
    return 'gap holds in neither'


def main():
    say('=' * 110)
    say('EXTRACTION SPLIT (entry 25): SC vs LP on GSM8K (main + held-out) by how the answer span was found.  bootstrap %d, seed %d, evaluable if n >= %d with >= %d correct and >= %d wrong' % (SV.B, SEED, MIN_N, MIN_CLASS, MIN_CLASS))
    say('=' * 110)
    for mi, name in enumerate(MODELS):
        q, _ = SV.build_q(name, BENCHES)
        meth = {}
        for b in BENCHES:
            g, _sm = SV.load_pair(name, b)
            for _, r in g.iterrows():
                meth[f'{SV.SETKEY[b]}:{r["id"]}'] = r['method']
        q['method'] = [meth[k] for k in q.index]
        base = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool)
        y = q['correct'].to_numpy(bool)
        say(f'\n  {name}: {int(base.sum())} same-prediction questions; methods among them: ' + ', '.join(f'{m} {int(((q["method"] == m).to_numpy() & base).sum())}' for m in METHODS))
        res = {}
        for ji, m in enumerate(METHODS):
            mask = (q['method'] == m).to_numpy() & base
            if not evaluable(y, mask):
                res[m] = None
                say(f'    {m:18} n={int(mask.sum()):4d}  not evaluable')
                TABLE.append(dict(model=name, method=m, n=int(mask.sum()), evaluable=False)); continue
            r = SV.compare(q, [], SEED + 10 * mi + ji, subset=pd.Series(mask, index=q.index)); res[m] = r
            say(f'    {m:18} n={r["n"]:4d}  accuracy {r["acc"]:.3f}  mean LP {q.loc[mask, "conf_mean"].mean():.4f}  share LP>0.99 {(q.loc[mask, "conf_mean"] > 0.99).mean():.3f}  '
                f'AUROC LP {r["auc_lp"]:.3f}  SC {r["auc_sc"]:.3f}  SC - LP {SV.fmt_ci(r["sc_minus_lp"])}')
            TABLE.append(dict(model=name, method=m, n=r['n'], evaluable=True, acc=r['acc'], mean_lp=float(q.loc[mask, 'conf_mean'].mean()),
                              share_lp_gt_99=float((q.loc[mask, 'conf_mean'] > 0.99).mean()), auc_lp=r['auc_lp'], auc_sc=r['auc_sc'],
                              sc_minus_lp=r['sc_minus_lp'][0], lo=r['sc_minus_lp'][1], hi=r['sc_minus_lp'][2]))
        say(f'    outcome: {outcome(res)}')
    say('\nDONE')
    os.makedirs(SV.OUT, exist_ok=True)
    with open(os.path.join(SV.OUT, 'extraction_split_v1.0.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(SV.OUT, 'extraction_split_tables_v1.0.csv'), index=False)
    return 0


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)
    mk = lambda lo: dict(sc_minus_lp=(0.1, lo, 0.3))
    check('both above zero', outcome({'boxed': mk(0.05), 'plain-last-number': mk(0.02)}) == 'gap holds in both subsets')
    check('one subset only is named', outcome({'boxed': mk(-0.05), 'plain-last-number': mk(0.02)}) == 'gap holds in one subset only (plain-last-number)')
    check('neither', outcome({'boxed': mk(-0.05), 'plain-last-number': mk(-0.02)}) == 'gap holds in neither')
    check('missing subset: not evaluable', outcome({'boxed': mk(0.05), 'plain-last-number': None}).startswith('not evaluable'))
    y = np.array([True] * 6 + [False] * 14 + [True] * 10)
    check('evaluable: 20 answers, 6 correct, 14 wrong', evaluable(y, np.arange(30) < 20))
    check('not evaluable: 19 answers', not evaluable(y, np.arange(30) < 19))
    check('not evaluable: only 4 correct', not evaluable(np.array([True] * 4 + [False] * 21), np.ones(25, bool)))
    rng = np.random.default_rng(4); n = 300; yy = rng.random(n) < .5
    q = pd.DataFrame(dict(got=True, sc_has=True, conf_mean=rng.random(n), sc_agree=np.where(yy, .8, .2) + rng.normal(0, .05, n), correct=yy), index=[f'k{i}' for i in range(n)])
    r = SV.compare(q, [], 3, subset=pd.Series(np.arange(n) < 100, index=q.index))
    check('subset restricts the bootstrap data to 100 questions', r['n'] == 100 and holds(r))
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
