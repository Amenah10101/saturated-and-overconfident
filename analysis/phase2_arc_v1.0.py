"""phase2_arc_v1.0.py -- analysis of the ARC-Challenge runs (results/<model>/logged/arc_*.csv).

Every number is computed here from the CSV files. Run:  python analysis/phase2_arc_v1.0.py
Writes results/summary/phase2_arc_v1.0.txt and phase2_arc_tables_v1.0.csv.
Models whose files are not there yet are skipped, so the script can be run on a partly finished set.

Question format: 4 options (A to D), the model may reason and gives the final letter in \\boxed{}. Correct = the letter equals the key.
The probability signals (conf_mean etc.) are over the letter token only. Agreement between samples = the same letter.
Chance level for a random letter is 0.25, so two random answers agree with probability 0.25: SC is reported as is, and the
comparison with LP is the same paired question-level bootstrap (5000 resamples) as in phase1_analysis_v1.0.py and phase2_triviaqa_v1.1.py.
This is hypothesis H6 of PREREGISTRATION_v1.2.md.
"""
import os, sys, math, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


P1 = load('p1', os.path.join(HERE, 'phase1_analysis_v1.0.py'))
BENCH = load('ba', os.path.join(os.path.dirname(HERE), 'src', 'benchmark_arc.py')).BENCHMARK
KEY = {b['id']: b['answer'] for b in BENCH}
RES = pl.RES; OUT = os.path.join(RES, 'summary'); TAGS = pl.TAGS
B = 5000; SEED = 20261126; LOG = []; TABLE = []
STR = {'dtype': {'model_answer': str, 'answer_value': str, 'correct_answer': str}}


def say(s=''):
    print(s); LOG.append(s)


def build(name):
    tag = TAGS[name]; gp = os.path.join(RES, tag, 'logged', 'arc_greedy.csv'); sp = os.path.join(RES, tag, 'logged', 'arc_sample.csv')
    if not os.path.exists(gp):
        return None, None, None
    g = pd.read_csv(gp, **STR); has_s = os.path.exists(sp)
    if has_s:
        sm = pd.read_csv(sp, **STR); groups = {i: d.sort_values('sample') for i, d in sm.groupby('id')}
    recs = []; chk = []
    for _, r in g.iterrows():
        got = bool(r['got_final_answer']); letter = r['answer_value'] if isinstance(r['answer_value'], str) else None
        ok = bool(got and letter == KEY[r['id']]); chk.append(ok == bool(r['is_correct']) and r['correct_answer'] == KEY[r['id']])
        rec = dict(id=r['id'], got=got, correct=ok, truncated=bool(r['truncated']), tokens=r['tokens_used'], method=r['method'],
                   conf_mean=r['conf_mean'], conf_min=r['conf_min'], conf_first=r['conf_first'],
                   geo_prob=math.exp(r['seq_mean_logprob']) if r['seq_mean_logprob'] == r['seq_mean_logprob'] else np.nan,
                   neg_entropy=-r['mean_entropy'] if r['mean_entropy'] == r['mean_entropy'] else np.nan)
        if has_s and r['id'] in groups:
            gs = groups[r['id']]; valid = [a for a in gs['answer_value'] if isinstance(a, str)]
            rec.update(n_valid=len(valid), sc_agree=(sum(a == letter for a in valid) / len(valid)) if (valid and letter is not None) else np.nan,
                       sc_has=len(valid) > 0, sample_acc=float(gs['is_correct'].astype(bool).mean()), sample_tokens=float(gs['tokens_used'].sum()))
        recs.append(rec)
    d = pd.DataFrame(recs).set_index('id')
    return d, all(chk), has_s


def main():
    say('=' * 100); say('PHASE 2: ARC-CHALLENGE (4 options, model may reason). bootstrap resamples %d, seed %d' % (B, SEED)); say('=' * 100)
    Q = {}; S = {}
    say('\n[0] INTEGRITY')
    for name in TAGS:
        d, ok, has_s = build(name)
        if d is None:
            say(f'  {name:9} no greedy file yet, skipped'); continue
        Q[name] = d; S[name] = has_s
        say(f'  {name:9} rows {len(d)}  unique ids: {d.index.is_unique}  all ids in the benchmark: {set(d.index) <= set(KEY)}  stored correctness == recomputed from the key: {"PASS" if ok else "FAIL"}   sample file: {"yes" if has_s else "no"}')
        if len(d) != len(KEY):
            say(f'            WARNING: {len(d)} of {len(KEY)} questions (run not finished)')
    if not Q:
        say('nothing to analyse yet'); return
    say('\n[1] ACCURACY, ANSWER FORMAT AND COST (greedy). Chance level = 0.25.')
    say(f'    {"model":9} {"n":>4} {"acc":>6} {"acc | answered":>14} {"answered":>8} {"truncated":>9} {"mean tok":>8} {"| sample acc":>12} {"5-sample tok / greedy tok":>26}   methods')
    for name, d in Q.items():
        ans = d[d.got]; sa = d['sample_acc'].mean() if S[name] and 'sample_acc' in d else np.nan
        ratio = d['sample_tokens'].mean() / d['tokens'].mean() if S[name] and 'sample_tokens' in d else np.nan
        say(f'    {name:9} {len(d):4d} {d.correct.mean():6.3f} {ans.correct.mean():14.3f} {int(d.got.sum()):8d} {int(d.truncated.sum()):9d} {d.tokens.mean():8.1f} {sa:12.3f} {ratio:26.2f}   {d.method.value_counts().to_dict()}')
        TABLE.append(dict(table='accuracy', model=name, n=len(d), acc=d.correct.mean(), answered=int(d.got.sum()), truncated=int(d.truncated.sum()), mean_tokens=d.tokens.mean(), sample_acc=sa))
    say('\n[2] LETTER-TOKEN PROBABILITY (LP mean) FROM THE GREEDY RUN, on questions with a parseable answer')
    say(f'    {"model":9} {"n":>4} {"acc":>6} {"mean conf":>9} {"overconf":>9} {"ECE":>6} {"Brier":>6} {"AUROC [95% CI]":>22} {"conf>0.99: wrong":>17} {"AURC":>6}')
    for k, (name, d) in enumerate(Q.items()):
        n = len(d); v = (d['got'] & d['conf_mean'].notna()).to_numpy(); W = pl.boot_weights(n, B, SEED + k); y = d['correct'].to_numpy()
        pm = P1.point_metrics(d.loc[v, 'conf_mean'], y[v]); lo, hi = P1.boot_ci_single(d['conf_mean'].to_numpy(), y, v, W)
        say(f'    {name:9} {pm["n"]:4d} {pm["acc"]:6.3f} {pm["mean_conf"]:9.3f} {pm["overconf"]:+9.3f} {pm["ece"]:6.3f} {pm["brier"]:6.3f} {pm["auroc"]:6.3f} [{lo:.3f},{hi:.3f}] {P1.fmt(pm["cw_rate"]):>8} of {pm["cw_n"]:<4d} {pm["aurc"]:6.3f}')
        TABLE.append(dict(table='lp', model=name, auroc_lo=lo, auroc_hi=hi, **pm))
    say('\n[3] SAME PREDICTION: LP vs SC (share of the valid samples that give the same letter as the greedy answer)  [H6]')
    for k, (name, d) in enumerate(Q.items()):
        if not S[name]:
            say(f'  {name}: no sample file yet'); continue
        n = len(d); v = (d['got'] & d['sc_has'] & d['conf_mean'].notna() & d['sc_agree'].notna()).to_numpy(); W = pl.boot_weights(n, B, SEED + 10 + k)
        y = d['correct'].to_numpy(); lp = d['conf_mean'].to_numpy(); sc = d['sc_agree'].to_numpy()
        pl_, ps_ = P1.point_metrics(lp[v], y[v]), P1.point_metrics(sc[v], y[v]); diff, dlo, dhi, pnp, pa, pb = P1.paired_diff(sc, lp, y, v, W)
        e1 = P1.boot_ci_single(lp, y, v, W, 'ece'); e2 = P1.boot_ci_single(sc, y, v, W, 'ece')
        say(f'\n  {name}   n={int(v.sum())}  accuracy of the greedy answer on these = {pl_["acc"]:.3f}')
        for lab, pm, e in (('LP', pl_, e1), ('SC (same pred.)', ps_, e2)):
            say(f'    {lab:16} mean conf {pm["mean_conf"]:.3f}  overconf {pm["overconf"]:+.3f}  ECE {pm["ece"]:.3f} [{e[0]:.3f},{e[1]:.3f}]  Brier {pm["brier"]:.3f}  AUROC {pm["auroc"]:.3f}  conf>0.99: {P1.fmt(pm["cw_rate"])} of {pm["cw_n"]}  AURC {pm["aurc"]:.3f}')
        say(f'    paired AUROC difference (SC - LP) = {diff:+.3f} [{dlo:+.3f}, {dhi:+.3f}]  share of resamples with SC <= LP: {pnp:.4f}')
        TABLE.append(dict(table='H6_paired', model=name, n=int(v.sum()), auroc_sc=pa, auroc_lp=pb, diff=diff, lo=dlo, hi=dhi))
    say('\n[4] OTHER GREEDY SIGNALS (AUROC; paired difference to LP mean, same resamples) and, where samples exist, SC minus signal')
    for k, (name, d) in enumerate(Q.items()):
        n = len(d); W = pl.boot_weights(n, B, SEED + 20 + k); y = d['correct'].to_numpy()
        say(f'\n  {name}')
        say(f'    {"signal":32} {"n":>4} {"AUROC [95% CI]":>22} {"signal - LP mean":>18} {"[95% CI]":>18}' + (f' {"SC - signal":>12} {"[95% CI]":>18}' if S[name] else ''))
        for col, lab in P1.LP_SIGNALS:
            if col == 'conf_digits':
                continue
            v = (d['got'] & d[col].notna() & d['conf_mean'].notna()).to_numpy(); c = d[col].to_numpy(); lo, hi = P1.boot_ci_single(c, y, v, W)
            dd, dlo, dhi, _, pa, pb = P1.paired_diff(c, d['conf_mean'].to_numpy(), y, v, W)
            s = f'    {lab:32} {int(v.sum()):4d} {pa:6.3f} [{lo:.3f},{hi:.3f}] {dd:+18.3f} [{dlo:+.3f},{dhi:+.3f}]'
            if S[name]:
                v2 = v & d['sc_agree'].notna().to_numpy(); d2, l2, h2, _, _, _ = P1.paired_diff(d['sc_agree'].to_numpy(), c, y, v2, W); s += f' {d2:+12.3f} [{l2:+.3f},{h2:+.3f}]'
            say(s); TABLE.append(dict(table='signals', model=name, signal=lab, n=int(v.sum()), auroc=pa, auroc_lo=lo, auroc_hi=hi, diff_vs_lp=dd))
    say('\nDONE')
    with open(os.path.join(OUT, 'phase2_arc_v1.0.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'phase2_arc_tables_v1.0.csv'), index=False)


if __name__ == '__main__':
    main()
