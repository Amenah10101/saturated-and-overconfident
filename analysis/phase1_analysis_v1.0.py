"""phase1_analysis_v1.0.py -- Phase 1 analysis of the bf16 runs (results/<model>/logged/*.csv).

Every number is computed here from the CSV files. Nothing is typed in by hand.
Run from anywhere:   python analysis/phase1_analysis_v1.0.py
Writes: results/summary/phase1_analysis_v1.0.txt  and  results/summary/phase1_tables_v1.0.csv

Definitions (as in PREREGISTRATION_v1.1.md):
  * answer agreement is NUMERIC ("42" and "42.00" agree); samples without a parseable number are not counted in the denominator
  * greedy runs: one answer per question; a question without a parseable answer is wrong for accuracy and is left out of calibration
  * SC (majority):  majority answer of the 5 valid-sample set, confidence = majority count / number of valid samples (ties: first answer in sample order)
  * SC (same prediction): confidence of the GREEDY answer = share of valid samples that agree with it
  * LP signals come from the greedy run (raw logits): conf_mean (answer-span mean probability), conf_min, conf_first, conf_digits,
    exp(seq_mean_logprob) (geometric-mean token probability of the whole trace), -mean_entropy (whole trace)
  * intervals: question-level bootstrap, 5000 resamples, 95% percentile; paired comparisons use the SAME resamples for both signals
"""
import os, sys, math
from collections import Counter
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl

RES = pl.RES; OUT = os.path.join(RES, 'summary')
TAGS = pl.TAGS; SETS = pl.SETS
B = 5000; SEED = 20261124
LOG = []


def say(s=''):
    print(s); LOG.append(s)


# ------------------------------------------------------------------ loading and sanity checks
def num_equal(val, gold):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return False
    try:
        return float(val) == float(gold)
    except (TypeError, ValueError):
        return False


def load_new(name):
    tag = TAGS[name]; out = {}
    for s in SETS:
        base = os.path.join(RES, tag, 'logged', f'gsm8k-{s}')
        g = pd.read_csv(base + '_greedy.csv', dtype={'model_answer': str, 'answer_value': str, 'correct_answer': str})
        sm = pd.read_csv(base + '_sample.csv', dtype={'model_answer': str, 'answer_value': str, 'correct_answer': str})
        out[s] = (g, sm)
    return out


def checks(name, data):
    rows = []
    for s, (g, sm) in data.items():
        nq = 300 if s == 'main' else 100
        rows.append((s, 'greedy rows == questions', len(g) == nq and g['id'].nunique() == nq))
        rows.append((s, 'sample rows == 5 x questions, 5 per question', len(sm) == 5 * nq and (sm.groupby('id').size() == 5).all()))
        rows.append((s, 'same question ids in greedy and sample files', set(g['id']) == set(sm['id'])))
        rows.append((s, 'no duplicate (id, seed, sample)', not sm.duplicated(['id', 'seed', 'sample']).any() and not g.duplicated(['id']).any()))
        rec = [num_equal(a if isinstance(a, str) else None, c) for a, c in zip(g['answer_value'], g['correct_answer'])]
        rows.append((s, 'stored is_correct == recomputed (greedy)', bool((np.array(rec) == g['is_correct'].astype(bool).to_numpy()).all())))
        rec = [num_equal(a if isinstance(a, str) else None, c) for a, c in zip(sm['answer_value'], sm['correct_answer'])]
        rows.append((s, 'stored is_correct == recomputed (samples)', bool((np.array(rec) == sm['is_correct'].astype(bool).to_numpy()).all())))
        cm = g['conf_mean'].dropna()
        rows.append((s, 'conf_mean within [0, 1]', bool(((cm >= 0) & (cm <= 1)).all())))
        rows.append((s, 'seed column is a single value, mode column consistent', sm['seed'].nunique() == 1 and (sm['mode'] == 'sample').all() and (g['mode'] == 'greedy').all()))
    return rows


def build(name, data):
    """one row per question (key = set:id) with greedy signals and sample answers"""
    recs = []
    for s, (g, sm) in data.items():
        groups = {i: d.sort_values('sample') for i, d in sm.groupby('id')}
        for _, r in g.iterrows():
            ans = [a if isinstance(a, str) else None for a in groups[r['id']]['answer_value']]
            gv = r['answer_value'] if isinstance(r['answer_value'], str) else None
            valid = [a for a in ans if a is not None]
            nv = len(valid)
            agree = (sum(a == gv for a in valid) / nv) if (nv > 0 and gv is not None) else np.nan
            if nv > 0:
                top, ct = Counter(valid).most_common(1)[0]; sc_conf = ct / nv; sc_ok = num_equal(top, r['correct_answer'])
            else:
                top, sc_conf, sc_ok = None, np.nan, False
            got = bool(r['got_final_answer'])
            recs.append(dict(key=f'{s}:{r["id"]}', set=s, diff=r['difficulty'], got=got, correct=bool(r['is_correct']),
                             tokens=r['tokens_used'], truncated=bool(r['truncated']),
                             conf_mean=r['conf_mean'], conf_min=r['conf_min'], conf_first=r['conf_first'], conf_digits=r['conf_digits'],
                             geo_prob=math.exp(r['seq_mean_logprob']) if r['seq_mean_logprob'] == r['seq_mean_logprob'] else np.nan,
                             neg_entropy=-r['mean_entropy'] if r['mean_entropy'] == r['mean_entropy'] else np.nan,
                             n_valid=nv, sc_agree=agree, sc_conf=sc_conf, sc_ok=sc_ok, sc_has=nv > 0,
                             unanimous=(nv > 0 and sc_conf == 1.0),
                             sample_tokens=float(groups[r['id']]['tokens_used'].sum()),
                             sample_acc=float(groups[r['id']]['is_correct'].astype(bool).mean())))
    return pd.DataFrame(recs).set_index('key')


# ------------------------------------------------------------------ metrics
def point_metrics(conf, y, prob_like=True):
    conf = np.asarray(conf, float); y = np.asarray(y, bool)
    out = dict(n=len(y), acc=float(y.mean()), auroc=pl.auroc(conf, y))
    if prob_like:
        cw, ncw = pl.cw_rate(conf, y)
        out.update(mean_conf=float(conf.mean()), overconf=float(conf.mean() - y.mean()), ece=pl.ece(conf, y), brier=pl.brier(conf, y),
                   cw_rate=cw, cw_n=ncw, aurc=pl.aurc(conf, y))
    return out


def boot_ci_single(conf, y, valid, W, which='auroc'):
    conf = np.asarray(conf, float)
    if which == 'auroc':
        v = pl.w_auroc(pl.pair_matrix(np.nan_to_num(conf)), y, valid, W)
    else:
        v = pl.w_ece(np.nan_to_num(conf), y, valid, W)
    return pl.pct_ci(v)


def paired_diff(conf_a, conf_b, y, valid, W):
    """AUROC(a) - AUROC(b) on the same questions with the same resamples -> (point, lo, hi, share of resamples with diff <= 0)"""
    ca = np.nan_to_num(np.asarray(conf_a, float)); cb = np.nan_to_num(np.asarray(conf_b, float)); v = np.asarray(valid, bool)
    pa = pl.auroc(ca[v], np.asarray(y)[v]); pb = pl.auroc(cb[v], np.asarray(y)[v])
    da = pl.w_auroc(pl.pair_matrix(ca), y, valid, W) - pl.w_auroc(pl.pair_matrix(cb), y, valid, W)
    da = da[~np.isnan(da)]; lo, hi = pl.pct_ci(da)
    return pa - pb, lo, hi, float((da <= 0).mean()), pa, pb


LP_SIGNALS = [('conf_mean', 'LP mean (answer span)'), ('conf_min', 'LP min (answer span)'), ('conf_first', 'LP first token'),
              ('conf_digits', 'LP digits only'), ('geo_prob', 'geo-mean prob (whole trace)'), ('neg_entropy', 'minus mean entropy (whole trace)')]
PROB_LIKE = {'conf_mean', 'conf_min', 'conf_first', 'conf_digits', 'geo_prob'}

TABLE = []   # rows for the csv


def add(**kw):
    TABLE.append(kw)


def fmt(x, d=3):
    return 'nan' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def main():
    all_checks_ok = True
    D = {}; Q = {}
    say('=' * 100); say('PHASE 1 ANALYSIS (new bf16 runs)   bootstrap resamples: %d, seed %d' % (B, SEED)); say('=' * 100)
    say('\n[0] INTEGRITY CHECKS')
    for name in TAGS:
        D[name] = load_new(name)
        for s, what, ok in checks(name, D[name]):
            say(f'  {name:9} {s:8} {"PASS" if ok else "FAIL"}  {what}'); all_checks_ok &= ok
        Q[name] = build(name, D[name])
    say('  ALL CHECKS PASSED' if all_checks_ok else '  SOME CHECKS FAILED, STOP AND LOOK')

    # ---------------------------------------------------------------- 1 accuracy and cost
    say('\n[1] ACCURACY AND COST (greedy; a question without a parseable answer counts as wrong)')
    say(f'  {"model":9} {"set":8} {"n":>4} {"greedy acc":>10} {"answered":>9} {"truncated":>9} {"greedy tok":>10} | {"sample acc":>10} {"SC maj acc":>10} {"5-sample tok":>12} {"tok ratio":>9} {"unanimous":>9}')
    for name in TAGS:
        q = Q[name]
        for s in list(SETS) + ['pooled']:
            d = q if s == 'pooled' else q[q['set'] == s]
            ratio = d['sample_tokens'].mean() / d['tokens'].mean()
            say(f'  {name:9} {s:8} {len(d):4d} {d["correct"].mean():10.3f} {int(d["got"].sum()):9d} {int(d["truncated"].sum()):9d} {d["tokens"].mean():10.1f} | '
                f'{d["sample_acc"].mean():10.3f} {d["sc_ok"].mean():10.3f} {d["sample_tokens"].mean():12.1f} {ratio:9.2f} {d["unanimous"].mean():9.3f}')
            add(table='accuracy_cost', model=name, set=s, n=len(d), greedy_acc=d['correct'].mean(), answered=int(d['got'].sum()), truncated=int(d['truncated'].sum()),
                greedy_tokens=d['tokens'].mean(), sample_acc=d['sample_acc'].mean(), sc_majority_acc=d['sc_ok'].mean(), sample_tokens=d['sample_tokens'].mean(),
                token_ratio=ratio, unanimous=d['unanimous'].mean())

    # ---------------------------------------------------------------- 2 calibration: LP vs SC on the same greedy answer
    say('\n[2] CALIBRATION AND RANKING ON THE SAME PREDICTION (the greedy answer; questions with a parseable greedy answer and at least one valid sample)')
    say('    LP = answer-span mean probability of the greedy answer. SC = share of the 5 valid samples that agree with the greedy answer.')
    rng_cache = {}
    H1 = []
    for name in TAGS:
        q = Q[name]
        for s in list(SETS) + ['pooled']:
            d = q if s == 'pooled' else q[q['set'] == s]
            valid = (d['got'] & d['sc_has'] & d['conf_mean'].notna() & d['sc_agree'].notna()).to_numpy()
            y = d['correct'].to_numpy(); n = len(d)
            key = (name, s)
            W = pl.boot_weights(n, B, SEED + (list(TAGS).index(name) * 10 + (list(SETS) + ['pooled']).index(s)))
            rng_cache[key] = W
            lp = d['conf_mean'].to_numpy(); sc = d['sc_agree'].to_numpy()
            pm_lp = point_metrics(lp[valid], y[valid]); pm_sc = point_metrics(sc[valid], y[valid])
            lo1, hi1 = boot_ci_single(lp, y, valid, W); lo2, hi2 = boot_ci_single(sc, y, valid, W)
            elo1, ehi1 = boot_ci_single(lp, y, valid, W, 'ece'); elo2, ehi2 = boot_ci_single(sc, y, valid, W, 'ece')
            diff, dlo, dhi, pnp, pa, pb = paired_diff(sc, lp, y, valid, W)
            say(f'\n  {name} / {s}   n={int(valid.sum())} questions   accuracy of the greedy answer on these = {pm_lp["acc"]:.3f}')
            say(f'    {"":18} {"mean conf":>9} {"overconf":>9} {"ECE [95% CI]":>26} {"Brier":>7} {"AUROC [95% CI]":>26} {"conf>0.99: wrong":>18} {"AURC":>7}')
            for lab, pm, ci, eci in (('LP (answer span)', pm_lp, (lo1, hi1), (elo1, ehi1)), ('SC (same pred.)', pm_sc, (lo2, hi2), (elo2, ehi2))):
                say(f'    {lab:18} {pm["mean_conf"]:9.3f} {pm["overconf"]:+9.3f} {pm["ece"]:7.3f} [{eci[0]:.3f},{eci[1]:.3f}] {pm["brier"]:7.3f} '
                    f'{pm["auroc"]:7.3f} [{ci[0]:.3f},{ci[1]:.3f}] {fmt(pm["cw_rate"]):>9} of {pm["cw_n"]:<4d} {pm["aurc"]:7.3f}')
                add(table='same_prediction', model=name, set=s, signal=lab, n=int(valid.sum()), **{k: v for k, v in pm.items() if k != 'n'},
                    auroc_lo=ci[0], auroc_hi=ci[1], ece_lo=eci[0], ece_hi=eci[1])
            say(f'    H1 paired AUROC difference (SC - LP) = {diff:+.3f}  [{dlo:+.3f}, {dhi:+.3f}]   share of resamples with SC <= LP: {pnp:.4f}')
            add(table='H1_paired', model=name, set=s, n=int(valid.sum()), auroc_sc=pa, auroc_lp=pb, diff=diff, lo=dlo, hi=dhi, share_le_zero=pnp)
            if s != 'pooled':
                H1.append((name, s, diff, dlo, dhi))

    say('\n[3] H1 DECISION RULE (preregistered): "supported if the 95% interval excludes zero in most model-by-benchmark cells, with the same sign everywhere"')
    cells = len(H1); excl = sum(1 for _, _, dd, lo, hi in H1 if lo > 0 or hi < 0); pos = sum(1 for _, _, dd, lo, hi in H1 if dd > 0)
    for name, s, dd, lo, hi in H1:
        say(f'    {name:9} {s:8} diff {dd:+.3f} [{lo:+.3f}, {hi:+.3f}]  {"excludes zero" if (lo > 0 or hi < 0) else "includes zero"}')
    say(f'    cells with interval excluding zero: {excl} of {cells}; cells with positive difference: {pos} of {cells}')
    say(f'    H1 verdict by the rule: {"SUPPORTED" if (excl > cells / 2 and (pos == cells or pos == 0)) else "NOT SUPPORTED"}')

    # ---------------------------------------------------------------- 4 H4 and signal zoo (pooled, and per set)
    say('\n[4] ALL GREEDY-RUN SIGNALS AND H4 (does any full-trace or span signal beat SC on the same prediction?)')
    say('    AUROC of each signal on its own, and the paired difference SC(same prediction) - signal with the SAME resamples.')
    say('    H4 (preregistered): "supported if no full-trace signal has a positive difference with SC, interval excluding zero" i.e. no signal beats SC.')
    h4_fail = []
    for name in TAGS:
        q = Q[name]
        for s in list(SETS) + ['pooled']:
            d = q if s == 'pooled' else q[q['set'] == s]
            y = d['correct'].to_numpy(); W = rng_cache[(name, s)]
            say(f'\n  {name} / {s}')
            say(f'    {"signal":32} {"n":>4} {"AUROC":>7} {"[95% CI]":>16} {"SC - signal":>12} {"[95% CI]":>18}')
            for col, lab in LP_SIGNALS:
                valid = (d['got'] & d['sc_has'] & d[col].notna() & d['sc_agree'].notna()).to_numpy()
                c = d[col].to_numpy()
                lo, hi = boot_ci_single(c, y, valid, W)
                diff, dlo, dhi, pnp, pa, pb = paired_diff(d['sc_agree'].to_numpy(), c, y, valid, W)
                say(f'    {lab:32} {int(valid.sum()):4d} {pb:7.3f} [{lo:.3f},{hi:.3f}] {diff:+12.3f} [{dlo:+.3f},{dhi:+.3f}]')
                add(table='signals_vs_sc', model=name, set=s, signal=lab, n=int(valid.sum()), auroc=pb, auroc_lo=lo, auroc_hi=hi, auroc_sc=pa, diff_sc_minus_signal=diff, diff_lo=dlo, diff_hi=dhi)
                if s != 'pooled' and col in ('geo_prob', 'neg_entropy') and diff < 0 and dhi < 0:
                    h4_fail.append((name, s, lab))
    say(f'\n    H4 check (full-trace signals, per model and set): signals that beat SC with an interval excluding zero: {h4_fail if h4_fail else "none"}')

    # ---------------------------------------------------------------- 5 SC majority-vote ranking and calibration
    say('\n[5] SELF-CONSISTENCY AS A SIGNAL FOR ITS OWN MAJORITY ANSWER (all questions with at least one valid sample)')
    say(f'    {"model":9} {"set":8} {"n":>4} {"maj acc":>8} {"mean conf":>9} {"overconf":>9} {"ECE [95% CI]":>22} {"Brier":>6} {"AUROC [95% CI]":>22} {"conf>0.99: wrong":>17}')
    for name in TAGS:
        q = Q[name]
        for s in list(SETS) + ['pooled']:
            d = q if s == 'pooled' else q[q['set'] == s]
            W = rng_cache[(name, s)]; valid = d['sc_has'].to_numpy(); y = d['sc_ok'].to_numpy(); c = d['sc_conf'].to_numpy()
            pm = point_metrics(c[valid], y[valid]); lo, hi = boot_ci_single(c, y, valid, W); elo, ehi = boot_ci_single(c, y, valid, W, 'ece')
            say(f'    {name:9} {s:8} {int(valid.sum()):4d} {pm["acc"]:8.3f} {pm["mean_conf"]:9.3f} {pm["overconf"]:+9.3f} {pm["ece"]:6.3f} [{elo:.3f},{ehi:.3f}] {pm["brier"]:6.3f} '
                f'{pm["auroc"]:6.3f} [{lo:.3f},{hi:.3f}] {fmt(pm["cw_rate"]):>8} of {pm["cw_n"]:<4d}')
            add(table='sc_majority', model=name, set=s, n=int(valid.sum()), auroc_lo=lo, auroc_hi=hi, ece_lo=elo, ece_hi=ehi, **{k: v for k, v in pm.items() if k != 'n'})

    # ---------------------------------------------------------------- 6 LP on its own, all greedy-answered questions
    say('\n[6] LOG-PROB (answer-span mean) ON ALL QUESTIONS WITH A PARSEABLE GREEDY ANSWER (not restricted to questions with samples)')
    say(f'    {"model":9} {"set":8} {"n":>4} {"acc":>6} {"mean conf":>9} {"overconf":>9} {"ECE":>6} {"Brier":>6} {"AUROC":>6} {"conf>0.99: wrong":>17} {"AURC":>6}')
    for name in TAGS:
        q = Q[name]
        for s in list(SETS) + ['pooled']:
            d = q if s == 'pooled' else q[q['set'] == s]
            d = d[d['got'] & d['conf_mean'].notna()]
            pm = point_metrics(d['conf_mean'], d['correct'])
            say(f'    {name:9} {s:8} {pm["n"]:4d} {pm["acc"]:6.3f} {pm["mean_conf"]:9.3f} {pm["overconf"]:+9.3f} {pm["ece"]:6.3f} {pm["brier"]:6.3f} {pm["auroc"]:6.3f} {fmt(pm["cw_rate"]):>8} of {pm["cw_n"]:<4d} {pm["aurc"]:6.3f}')
            add(table='lp_all_answered', model=name, set=s, **pm)

    # ---------------------------------------------------------------- 7 DeepSeek prompt match
    say('\n[7] DEEPSEEK PROMPT CONDITION (main set, greedy): original prompt vs the step-by-step + \\boxed{} prompt used for the other two models')
    gb = pd.read_csv(os.path.join(RES, TAGS['DeepSeek'], 'logged', 'gsm8k-main_greedy_boxed.csv'), dtype={'model_answer': str, 'answer_value': str, 'correct_answer': str})
    go = D['DeepSeek']['main'][0]
    assert list(gb['id']) == list(go['id']) and (gb['prompt'] == 'boxed').all()
    say(f'    {"prompt":10} {"n":>4} {"acc":>6} {"answered":>8} {"trunc":>5} {"tokens":>7} {"LP mean conf":>12} {"LP AUROC":>9} {"conf>0.99: wrong":>17}')
    for lab, g in (('original', go), ('boxed', gb)):
        a = g[g['got_final_answer'].astype(bool)]
        pm = point_metrics(a['conf_mean'], a['is_correct'].astype(bool))
        say(f'    {lab:10} {len(g):4d} {g["is_correct"].astype(bool).mean():6.3f} {len(a):8d} {int(g["truncated"].sum()):5d} {g["tokens_used"].mean():7.1f} {pm["mean_conf"]:12.3f} {pm["auroc"]:9.3f} {fmt(pm["cw_rate"]):>8} of {pm["cw_n"]:<4d}')
        add(table='deepseek_prompt', model='DeepSeek', set='main', signal=lab, acc=g['is_correct'].astype(bool).mean(), tokens=g['tokens_used'].mean(), **{k: v for k, v in pm.items() if k != 'acc'})
    ok_o = go['is_correct'].astype(bool).to_numpy(); ok_b = gb['is_correct'].astype(bool).to_numpy()
    say(f'    boxed right and original wrong: {int((ok_b & ~ok_o).sum())}; original right and boxed wrong: {int((~ok_b & ok_o).sum())}')
    # paired bootstrap of the accuracy difference
    W = pl.boot_weights(300, B, SEED + 777)
    dacc = (W @ (ok_b.astype(float) - ok_o.astype(float))) / 300
    lo, hi = pl.pct_ci(dacc)
    say(f'    accuracy difference boxed - original = {ok_b.mean() - ok_o.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}] (paired bootstrap over questions)')
    add(table='deepseek_prompt_diff', model='DeepSeek', set='main', diff=ok_b.mean() - ok_o.mean(), lo=lo, hi=hi)

    say('\nDONE')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'phase1_analysis_v1.0.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'phase1_tables_v1.0.csv'), index=False)
    return 0 if all_checks_ok else 1


if __name__ == '__main__':
    sys.exit(main())
