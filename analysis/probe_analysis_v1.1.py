"""probe_analysis_v1.1.py -- H3: does LP rank answers better before the model has finished reasoning than after?

Reads results/<model>/logged/gsm8k-main_probe.csv and gsm8k-heldout_probe.csv (written by src/probe_forced_answer_v1.1.py) and the greedy files.
Rules: PREREGISTRATION_v1.6.md entries 18 and 19. Every number is computed here.
At each cut (0, 25, 50, 75, 100 percent of the reasoning) the forced answer is scored: correct or not, and its answer-span probability (LP).
Question-level paired bootstrap (5000 resamples, seed 20261204), same questions at every cut (questions with a parseable forced answer at all five cuts).
H3 is supported if, in at least two of the three models, AUROC at 100% is lower than AUROC at some earlier cut and the 95% interval of the difference (100% minus earlier) lies below zero.
Run:  python analysis/probe_analysis_v1.1.py      (self-test: --selftest)
Writes results/summary/probe_analysis_v1.1.txt and probe_analysis_tables_v1.1.csv
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl
s = importlib.util.spec_from_file_location('p1', os.path.join(HERE, 'phase1_analysis_v1.0.py')); P1 = importlib.util.module_from_spec(s); s.loader.exec_module(P1)
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0); B = 5000; SEED = 20261204; LOG = []; TABLE = []; BENCHES = ('gsm8k-main', 'gsm8k-heldout')


def say(t=''):
    print(t); LOG.append(t)


def load_probe(name, res=None):
    res = res or pl.RES; frames = []; n_greedy = 0
    for b in BENCHES:
        d = os.path.join(res, pl.TAGS[name], 'logged'); p = os.path.join(d, f'{b}_probe.csv')
        n_greedy += len(pd.read_csv(os.path.join(d, f'{b}_greedy.csv'))) if os.path.exists(os.path.join(d, f'{b}_greedy.csv')) else 0
        if os.path.exists(p):
            x = pd.read_csv(p, dtype={'answer_value': str, 'final_answer_value': str}); x['set'] = b; frames.append(x)
    if not frames:
        return None, n_greedy
    return pd.concat(frames, ignore_index=True), n_greedy


def wide(df):
    """one row per question: arrays over the five cuts; keep questions with a parseable forced answer with a probability at every cut"""
    df = df.assign(key=df['set'] + ':' + df['id'])
    ok = df.groupby('key').apply(lambda g: len(g) == len(FRACS) and bool(g['got'].astype(bool).all()) and bool(g['conf_mean'].notna().all()), include_groups=False)
    keep = set(ok[ok].index); d = df[df['key'].isin(keep)]
    keys = sorted(keep); idx = {k: i for i, k in enumerate(keys)}
    n = len(keys); conf = np.full((n, 5), np.nan); cor = np.zeros((n, 5), bool); same = np.zeros((n, 5), bool); T = np.zeros(n)
    for _, r in d.iterrows():
        i = idx[r['key']]; j = FRACS.index(float(r['frac']))
        conf[i, j] = r['conf_mean']; cor[i, j] = str(r['correct']) == 'True'; same[i, j] = (r['answer_value'] == r['final_answer_value']); T[i] = r['reasoning_tokens']
    return keys, conf, cor, same, T


def analyse(name, df, n_greedy, rng_seed):
    say(f'\n  {name}')
    if df is None:
        say('    no probe file found'); return None
    n_probed = df.groupby(['set', 'id']).ngroups; keys, conf, cor, same, T = wide(df); n = len(keys)
    say(f'    greedy generations in the two sets: {n_greedy}; probed (end marker found): {n_probed}; with a parseable forced answer at all five cuts (used below): {n}; median reasoning length {np.median(T):.0f} tokens')
    if n < 30:
        say('    too few questions for a bootstrap'); return None
    W = pl.boot_weights(n, B, rng_seed); valid = np.ones(n, bool)
    say(f'    {"cut":>5} {"accuracy":>9} {"AUROC LP":>9} {"mean LP":>8} {"LP>0.99":>8} {"same as final answer":>21}')
    auc = []
    for j, f in enumerate(FRACS):
        a = pl.auroc(conf[:, j], cor[:, j]); auc.append(a)
        say(f'    {int(f * 100):4d}% {cor[:, j].mean():9.3f} {a:9.3f} {conf[:, j].mean():8.3f} {(conf[:, j] > 0.99).mean():8.3f} {same[:, j].mean():21.3f}')
        TABLE.append(dict(model=name, cut=f, n=n, accuracy=cor[:, j].mean(), auroc=a, mean_lp=conf[:, j].mean(), share_lp_gt_099=(conf[:, j] > 0.99).mean(), same_as_final=same[:, j].mean()))
    lower = False
    say('    difference in AUROC, 100% minus earlier cut (negative = LP ranks better before the model finishes reasoning):')
    for j in range(4):
        # the two cuts have different correctness labels, so the paired bootstrap is done directly on the two AUROCs with the same resamples
        ca = np.nan_to_num(conf[:, 4]); cb = np.nan_to_num(conf[:, j])
        da = pl.w_auroc(pl.pair_matrix(ca), cor[:, 4], valid, W) - pl.w_auroc(pl.pair_matrix(cb), cor[:, j], valid, W)
        da = da[~np.isnan(da)]; lo, hi = pl.pct_ci(da); pt = auc[4] - auc[j]; sig = hi < 0; lower |= sig
        say(f'      100% minus {int(FRACS[j] * 100):3d}%: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]   {"lower, interval below zero" if sig else ("higher, interval above zero" if lo > 0 else "interval includes zero")}')
        TABLE.append(dict(model=name, cut=FRACS[j], n=n, diff_100_minus_cut=pt, lo=lo, hi=hi))
    return lower


def main():
    say('=' * 100); say('H3: FORCED-ANSWER PROBES   bootstrap %d resamples, seed %d   (rules: PREREGISTRATION_v1.6.md entries 18 and 19)' % (B, SEED)); say('=' * 100)
    res = {}
    for i, name in enumerate(pl.TAGS):
        df, ng = load_probe(name); res[name] = analyse(name, df, ng, SEED + i)
    ev = {k: v for k, v in res.items() if v is not None}
    say(f'\nH3 decision: AUROC at 100 percent is lower than at an earlier cut, interval below zero, in {sum(ev.values())} of {len(ev)} evaluated models.')
    if len(ev) == 3:
        say('H3 ' + ('SUPPORTED (at least two models).' if sum(ev.values()) >= 2 else 'NOT SUPPORTED.'))
    else:
        say('H3 not decided: not all three models have probe files.')
    say('\nDONE')
    out = os.path.join(pl.RES, 'summary'); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'probe_analysis_v1.1.txt'), 'w', encoding='utf-8').write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(out, 'probe_analysis_tables_v1.1.csv'), index=False)


def selftest():
    ok = True
    def chk(n, c):
        nonlocal ok; print(('PASS  ' if c else 'FAIL  ') + n); ok &= bool(c)
    rng = np.random.default_rng(3); rows = []
    for q in range(200):
        y_final = rng.random() < .6
        for f in FRACS:
            # early cuts: LP informative about correctness; last cut: saturated LP (almost always 0.99+, uninformative)
            cor = rng.random() < (.3 + .5 * f); lp = (np.clip(.7 + .25 * cor + rng.normal(0, .05), 0, 1) if f < 1 else np.clip(.995 + rng.normal(0, .002), 0, 1))
            rows.append(dict(id=f'q{q}', frac=f, reasoning_tokens=100, cut_tokens=int(100 * f), forced_tokens=3, got=True, answer_text='5', answer_value='5.0', correct=cor, conf_mean=lp,
                             conf_min=lp, conf_first=lp, span_tokens=1, final_answer_value='5.0', final_correct=y_final, set='gsm8k-main'))
    df = pd.DataFrame(rows); keys, conf, cor, same, T = wide(df)
    chk('wide: 200 questions, 5 cuts', conf.shape == (200, 5) and len(keys) == 200)
    chk('wide: a question with one unparseable cut is dropped', wide(pd.concat([df, pd.DataFrame([dict(df.iloc[0], id='qx', got=False, conf_mean=np.nan)])]))[1].shape[0] == 200)
    df2 = df.copy(); df2.loc[(df2['id'] == 'q0') & (df2['frac'] == 0.5), 'got'] = False
    chk('wide: dropping works for got == False', wide(df2)[1].shape[0] == 199)
    global B; B = 500; global LOG; LOG = []
    r = analyse('Synthetic', df, 200, 1)
    chk('synthetic saturated last cut: AUROC at 100% is lower than at the earlier cuts, interval below zero', r is True)
    chk('same-as-final share is 1 when forced and final answers are identical', same.all())
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
