"""phase1_replication_boxed_v1.0.py -- two robustness checks on the Phase 1 (GSM8K) result.

Every number is computed here from the CSV files in results/<model>/logged/. Nothing is typed in by hand.
Run from anywhere:   python analysis/phase1_replication_boxed_v1.0.py
Writes: results/summary/phase1_replication_boxed_v1.0.txt  and  results/summary/phase1_replication_boxed_tables_v1.0.csv

It reuses the loading, agreement and metric code of phase1_analysis_v1.0.py, so the definitions are identical
(numeric answer agreement; SC on the same prediction = share of valid samples that agree with the greedy answer;
 LP = answer-span mean probability of the greedy answer; question-level bootstrap, 5000 resamples).

[A] REPLICATION SEEDS. GSM8K main set (300 questions), every model. The greedy run is the same in all three rows,
    so LP is identical. Only the 5-sample set changes: seed 0 (the reported run), seed 10, seed 20.
    Question: does the SC - LP gap depend on which random samples were drawn? Seed 0 stays the reported run.
[B] DEEPSEEK PROMPT. Original prompt vs the step-by-step + \\boxed{} prompt used for Qwen and Llama,
    main and held-out, greedy and 5 samples. Question: does the DeepSeek result depend on the prompt wording?
"""
import os, sys, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl

_spec = importlib.util.spec_from_file_location('p1', os.path.join(HERE, 'phase1_analysis_v1.0.py'))
p1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(p1)

RES = pl.RES; OUT = os.path.join(RES, 'summary'); TAGS = pl.TAGS
B = 5000; SEED = 20261201
DT = dict(dtype={'model_answer': str, 'answer_value': str, 'correct_answer': str})
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def rd(name, fname):
    return pd.read_csv(os.path.join(RES, TAGS[name], 'logged', fname), **DT)


def same_pred(q, seed):
    """LP vs SC on the greedy answer, one set of questions. Returns point values and the paired bootstrap difference."""
    valid = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy()
    y = q['correct'].to_numpy(); n = len(q)
    W = pl.boot_weights(n, B, seed)
    lp = q['conf_mean'].to_numpy(); sc = q['sc_agree'].to_numpy()
    m_lp = p1.point_metrics(lp[valid], y[valid]); m_sc = p1.point_metrics(sc[valid], y[valid])
    e_lo, e_hi = p1.boot_ci_single(sc, y, valid, W, 'ece')
    diff, lo, hi, pnp, a_sc, a_lp = p1.paired_diff(sc, lp, y, valid, W)
    return dict(n=int(valid.sum()), acc=m_lp['acc'], lp_auroc=a_lp, sc_auroc=a_sc, diff=diff, lo=lo, hi=hi, share_le_zero=pnp,
                lp_ece=m_lp['ece'], sc_ece=m_sc['ece'], sc_ece_lo=e_lo, sc_ece_hi=e_hi, lp_over=m_lp['overconf'], sc_over=m_sc['overconf'],
                lp_cw=m_lp['cw_rate'], lp_cw_n=m_lp['cw_n'], sc_cw=m_sc['cw_rate'], sc_cw_n=m_sc['cw_n'])


def main():
    ok_all = True
    say('=' * 100); say('PHASE 1 ROBUSTNESS: [A] replication seeds, [B] DeepSeek prompt.   bootstrap resamples: %d, seed %d' % (B, SEED)); say('=' * 100)

    # ------------------------------------------------------------------ [A]
    say('\n[A0] INTEGRITY (replication files)')
    A = {}
    for name in TAGS:
        g = rd(name, 'gsm8k-main_greedy.csv')
        for seed, fn in ((0, 'gsm8k-main_sample.csv'), (10, 'gsm8k-main_sample_rep10.csv'), (20, 'gsm8k-main_sample_rep20.csv')):
            sm = rd(name, fn)
            res = [(w, ok) for _, w, ok in p1.checks(name, {'main': (g, sm)})]
            res.append(('seed column equals %d' % seed, bool((sm['seed'] == seed).all())))
            bad = [w for w, ok in res if not ok]
            say(f'  {name:9} seed {seed:2d}  rows {len(sm):5d}  {"PASS" if not bad else "FAIL: " + "; ".join(bad)}'); ok_all &= not bad
            A[(name, seed)] = p1.build(name, {'main': (g, sm)})
    say('  ALL CHECKS PASSED' if ok_all else '  SOME CHECKS FAILED, STOP AND LOOK')

    say('\n[A1] SC vs LP ON THE SAME PREDICTION, GSM8K main, by sample seed (greedy run and LP are identical in the three rows; same bootstrap resamples)')
    say(f'    {"model":9} {"seed":>4} {"n":>4} {"greedy acc":>10} {"sample acc":>10} {"SC maj acc":>10} {"LP AUROC":>9} {"SC AUROC":>9} {"SC - LP [95% CI]":>26} {"SC ECE":>7} {"SC over":>8} {"LP conf>.99 wrong":>18} {"SC conf>.99 wrong":>18}')
    summary = {}
    for mi, name in enumerate(TAGS):
        for seed in (0, 10, 20):
            q = A[(name, seed)]
            r = same_pred(q, SEED + mi)           # same resamples for the three seeds of one model
            summary.setdefault(name, []).append((seed, r))
            say(f'    {name:9} {seed:4d} {r["n"]:4d} {q["correct"].mean():10.3f} {q["sample_acc"].mean():10.3f} {q["sc_ok"].mean():10.3f} {r["lp_auroc"]:9.3f} {r["sc_auroc"]:9.3f} '
                f'{r["diff"]:+7.3f} [{r["lo"]:+.3f},{r["hi"]:+.3f}] {r["sc_ece"]:7.3f} {r["sc_over"]:+8.3f} {p1.fmt(r["lp_cw"]):>8} of {r["lp_cw_n"]:<4d} {p1.fmt(r["sc_cw"]):>8} of {r["sc_cw_n"]:<4d}')
            TABLE.append(dict(table='replication', model=name, seed=seed, greedy_acc=q['correct'].mean(), sample_acc=q['sample_acc'].mean(),
                              sc_majority_acc=q['sc_ok'].mean(), **r))
    say('\n[A2] DOES THE SEED CHANGE THE CONCLUSION? (preregistered H1 rule applied to each seed separately)')
    for name in TAGS:
        rs = summary[name]; ds = [r['diff'] for _, r in rs]
        excl = [r['lo'] > 0 for _, r in rs]
        say(f'    {name:9} SC - LP AUROC: seed 0 {ds[0]:+.3f}, seed 10 {ds[1]:+.3f}, seed 20 {ds[2]:+.3f}   range {min(ds):+.3f} to {max(ds):+.3f}   '
            f'interval excludes zero in {sum(excl)} of 3 seeds   SC AUROC range {min(r["sc_auroc"] for _, r in rs):.3f} to {max(r["sc_auroc"] for _, r in rs):.3f}')
        TABLE.append(dict(table='replication_summary', model=name, diff_min=min(ds), diff_max=max(ds), seeds_excluding_zero=sum(excl)))
    # how much do the per-question agreement values move between seeds
    say('\n[A3] PER-QUESTION AGREEMENT BETWEEN SAMPLE SETS (Pearson correlation of the SC-on-greedy value, questions valid in both sets)')
    for name in TAGS:
        for a, b in ((0, 10), (0, 20), (10, 20)):
            qa, qb = A[(name, a)], A[(name, b)]
            m = qa['sc_agree'].notna() & qb['sc_agree'].notna()
            c = float(np.corrcoef(qa.loc[m, 'sc_agree'], qb.loc[m, 'sc_agree'])[0, 1])
            say(f'    {name:9} seed {a:2d} vs {b:2d}   n={int(m.sum())}   r = {c:.3f}')
            TABLE.append(dict(table='replication_agreement_corr', model=name, seed_a=a, seed_b=b, n=int(m.sum()), r=c))

    # ------------------------------------------------------------------ [B]
    name = 'DeepSeek'
    say('\n[B0] INTEGRITY (DeepSeek boxed files)')
    P = {'original': {}, 'boxed': {}}
    for s in ('main', 'heldout'):
        go, so = rd(name, f'gsm8k-{s}_greedy.csv'), rd(name, f'gsm8k-{s}_sample.csv')
        gb, sb = rd(name, f'gsm8k-{s}_greedy_boxed.csv'), rd(name, f'gsm8k-{s}_sample_boxed.csv')
        for lab, g, sm in (('original', go, so), ('boxed', gb, sb)):
            res = [(w, ok) for _, w, ok in p1.checks(name, {s: (g, sm)})]
            want = lab
            res.append(('prompt column == %s' % want, bool((g['prompt'] == want).all() and (sm['prompt'] == want).all())))
            res.append(('question order identical to the original-prompt run', list(g['id']) == list(go['id'])))
            bad = [w for w, ok in res if not ok]
            say(f'  {s:8} {lab:9} greedy {len(g):4d} sample {len(sm):5d}  {"PASS" if not bad else "FAIL: " + "; ".join(bad)}'); ok_all &= not bad
            P[lab][s] = (g, sm)
    Q = {lab: p1.build(name, P[lab]) for lab in P}
    for lab in Q:
        Q[lab] = Q[lab]
    assert list(Q['boxed'].index) == list(Q['original'].index)

    say('\n[B1] ACCURACY, FORMAT AND COST BY PROMPT (greedy; a question without a parseable answer counts as wrong)')
    say(f'    {"set":8} {"prompt":9} {"n":>4} {"greedy acc":>10} {"answered":>8} {"trunc":>5} {"greedy tok":>10} | {"sample acc":>10} {"SC maj acc":>10} {"5-sample tok":>12} {"unanimous":>9}')
    sets = ('main', 'heldout', 'pooled')
    for s in sets:
        for lab in ('original', 'boxed'):
            q = Q[lab] if s == 'pooled' else Q[lab][Q[lab]['set'] == s]
            say(f'    {s:8} {lab:9} {len(q):4d} {q["correct"].mean():10.3f} {int(q["got"].sum()):8d} {int(q["truncated"].sum()):5d} {q["tokens"].mean():10.1f} | '
                f'{q["sample_acc"].mean():10.3f} {q["sc_ok"].mean():10.3f} {q["sample_tokens"].mean():12.1f} {q["unanimous"].mean():9.3f}')
            TABLE.append(dict(table='prompt_accuracy', model=name, set=s, prompt=lab, n=len(q), greedy_acc=q['correct'].mean(), answered=int(q['got'].sum()),
                              truncated=int(q['truncated'].sum()), greedy_tokens=q['tokens'].mean(), sample_acc=q['sample_acc'].mean(),
                              sc_majority_acc=q['sc_ok'].mean(), sample_tokens=q['sample_tokens'].mean(), unanimous=q['unanimous'].mean()))

    say('\n[B2] PAIRED ACCURACY DIFFERENCE, boxed - original (same questions; paired bootstrap over questions)')
    for si, s in enumerate(sets):
        qo = Q['original'] if s == 'pooled' else Q['original'][Q['original']['set'] == s]
        qb = Q['boxed'].loc[qo.index]
        W = pl.boot_weights(len(qo), B, SEED + 500 + si)
        for what, a, b in (('greedy accuracy', qb['correct'], qo['correct']), ('SC majority accuracy', qb['sc_ok'], qo['sc_ok'])):
            d = a.to_numpy().astype(float) - b.to_numpy().astype(float)
            dd = (W @ d) / len(qo); lo, hi = pl.pct_ci(dd)
            say(f'    {s:8} {what:21} {a.mean() - b.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]   boxed right and original wrong: {int(((a.astype(bool)) & ~(b.astype(bool))).sum())}; original right and boxed wrong: {int((~(a.astype(bool)) & (b.astype(bool))).sum())}')
            TABLE.append(dict(table='prompt_diff', model=name, set=s, what=what, diff=a.mean() - b.mean(), lo=lo, hi=hi))

    say('\n[B3] SC vs LP ON THE SAME PREDICTION, by prompt (H1 rule per prompt and set)')
    say(f'    {"set":8} {"prompt":9} {"n":>4} {"acc":>6} {"LP AUROC":>9} {"SC AUROC":>9} {"SC - LP [95% CI]":>26} {"LP ECE":>7} {"SC ECE":>7} {"LP over":>8} {"SC over":>8} {"LP conf>.99 wrong":>18} {"SC conf>.99 wrong":>18}')
    for si, s in enumerate(sets):
        for lab in ('original', 'boxed'):
            q = Q[lab] if s == 'pooled' else Q[lab][Q[lab]['set'] == s]
            r = same_pred(q, SEED + 700 + si)
            say(f'    {s:8} {lab:9} {r["n"]:4d} {r["acc"]:6.3f} {r["lp_auroc"]:9.3f} {r["sc_auroc"]:9.3f} {r["diff"]:+7.3f} [{r["lo"]:+.3f},{r["hi"]:+.3f}] {r["lp_ece"]:7.3f} {r["sc_ece"]:7.3f} '
                f'{r["lp_over"]:+8.3f} {r["sc_over"]:+8.3f} {p1.fmt(r["lp_cw"]):>8} of {r["lp_cw_n"]:<4d} {p1.fmt(r["sc_cw"]):>8} of {r["sc_cw_n"]:<4d}')
            TABLE.append(dict(table='prompt_same_prediction', model=name, set=s, prompt=lab, **r))

    say('\nDONE' if ok_all else '\nDONE WITH FAILED CHECKS')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'phase1_replication_boxed_v1.0.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'phase1_replication_boxed_tables_v1.0.csv'), index=False)
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
