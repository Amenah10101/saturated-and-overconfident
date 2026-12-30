"""phase2_triviaqa_v1.1.py -- analysis of the TriviaQA runs (results/<model>/logged/triviaqa_*.csv).

Every number is computed here from the CSV and token files. Run:  python analysis/phase2_triviaqa_v1.1.py
Writes results/summary/phase2_triviaqa_v1.1.txt and phase2_triviaqa_tables_v1.1.csv

Grading (both are reported, strict is the primary result):
  strict   : the normalised final answer equals the normalised text of one accepted alias (standard TriviaQA exact match)
  lenient  : an accepted alias (at least 3 characters after normalisation) occurs as a whole-word phrase inside the normalised final
             answer text; for an over-long last line the whole line is used. This rule was added AFTER seeing that Llama answers in
             sentences, so it is a labelled sensitivity analysis, not the preregistered rule.
Agreement between samples: equality of the normalised answers (strict). Samples without an answer are not counted in the denominator.
Everything else (signals, bootstrap with 5000 paired resamples, same-prediction comparison) is as in phase1_analysis_v1.0.py.
"""
import os, sys, gzip, json, math, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


P1 = load('p1', os.path.join(HERE, 'phase1_analysis_v1.0.py'))
QA = load('qa', os.path.join(os.path.dirname(HERE), 'src', 'run_logged_qa_v1.1.py'))
BENCH = load('bq', os.path.join(os.path.dirname(HERE), 'src', 'benchmark_triviaqa.py')).BENCHMARK
ALIASES = {b['id']: b['answer'] for b in BENCH}
RES = pl.RES; OUT = os.path.join(RES, 'summary'); TAGS = pl.TAGS
B = 5000; SEED = 20261125; LOG = []; TABLE = []
FAMILY = {'DeepSeek': 'deepseek', 'Qwen': 'other', 'Llama': 'other'}


def say(s=''):
    print(s); LOG.append(s)


def lenient_ok(text, aliases):
    n = QA.normalize(text)
    if n is None:
        return False
    padded = ' ' + n + ' '
    return any(len(a) >= 3 and (' ' + a + ' ') in padded for a in {QA.normalize(x) for x in aliases} if a)


def final_text(text, truncated, family):
    sp, m = QA.find_span(text, truncated, family)
    if sp is not None:
        return text[sp[0]:sp[1]]
    if truncated:
        return None
    body = text.split('</think>')[-1] if family == 'deepseek' and '</think>' in text else text
    lines = [l for l in body.split('\n') if l.strip()]
    return lines[-1].strip() if lines else None


def tokens_text(tag, mode):
    p = os.path.join(RES, tag, 'logged', f'triviaqa_{mode}.tokens.jsonl.gz'); out = {}
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line); out[(r['id'], int(r['sample']))] = r['text']
    return out


def num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def build(name):
    tag = TAGS[name]; fam = FAMILY[name]
    g = pd.read_csv(os.path.join(RES, tag, 'logged', 'triviaqa_greedy.csv'), dtype={'model_answer': str, 'answer_value': str, 'correct_answer': str})
    gt = tokens_text(tag, 'greedy')
    sp = os.path.join(RES, tag, 'logged', 'triviaqa_sample.csv'); has_s = os.path.exists(sp)
    if has_s:
        sm = pd.read_csv(sp, dtype={'model_answer': str, 'answer_value': str, 'correct_answer': str}); groups = {i: d.sort_values('sample') for i, d in sm.groupby('id')}
    recs = []; chk = []
    for _, r in g.iterrows():
        al = ALIASES[r['id']]; got = bool(r['got_final_answer'])
        strict = got and QA.is_correct(r['model_answer'], al)
        chk.append(strict == bool(r['is_correct']))
        ft = final_text(gt[(r['id'], 0)], bool(r['truncated']), fam)
        lenient = bool(ft is not None and lenient_ok(ft, al))
        rec = dict(id=r['id'], got=got, strict=bool(strict), lenient=lenient or bool(strict), truncated=bool(r['truncated']), tokens=r['tokens_used'],
                   conf_mean=r['conf_mean'], conf_min=r['conf_min'], conf_first=r['conf_first'],
                   geo_prob=math.exp(r['seq_mean_logprob']) if r['seq_mean_logprob'] == r['seq_mean_logprob'] else np.nan,
                   neg_entropy=-r['mean_entropy'] if r['mean_entropy'] == r['mean_entropy'] else np.nan, method=r['method'],
                   ans_chars=len(r['model_answer']) if isinstance(r['model_answer'], str) else np.nan)
        if has_s:
            ans = [a if isinstance(a, str) else None for a in groups[r['id']]['answer_value']]; valid = [a for a in ans if a is not None]
            gv = r['answer_value'] if isinstance(r['answer_value'], str) else None
            rec.update(n_valid=len(valid), sc_agree=(sum(a == gv for a in valid) / len(valid)) if (valid and gv is not None) else np.nan,
                       sc_has=len(valid) > 0, sample_acc=float(groups[r['id']]['is_correct'].astype(bool).mean()),
                       sample_tokens=float(groups[r['id']]['tokens_used'].sum()))
        recs.append(rec)
    return pd.DataFrame(recs).set_index('id'), all(chk), has_s


def main():
    say('=' * 100); say('PHASE 2: TRIVIAQA (500 questions, no context). bootstrap resamples %d, seed %d' % (B, SEED)); say('=' * 100)
    Q = {}; S = {}
    say('\n[0] INTEGRITY')
    for name in TAGS:
        d, ok, has_s = build(name); Q[name] = d; S[name] = has_s
        say(f'  {name:9} rows {len(d)}  stored strict correctness == recomputed from aliases: {"PASS" if ok else "FAIL"}   sample file: {"yes" if has_s else "NO (not run yet)"}')
        assert len(d) == 500 and d.index.is_unique
    say('\n[1] ACCURACY, ANSWER FORMAT AND COST (greedy)')
    say(f'    {"model":9} {"strict acc":>10} {"lenient acc":>11} {"answered":>8} {"truncated":>9} {"too long":>8} {"mean tok":>8} {"median ans chars":>16} {"| sample acc":>12} {"5-sample tok / greedy tok":>26}')
    for name in TAGS:
        d = Q[name]; tl = int((d['method'] == 'last-line-too-long').sum())
        sa = d['sample_acc'].mean() if S[name] else np.nan; ratio = d['sample_tokens'].mean() / d['tokens'].mean() if S[name] else np.nan
        say(f'    {name:9} {d.strict.mean():10.3f} {d.lenient.mean():11.3f} {int(d.got.sum()):8d} {int(d.truncated.sum()):9d} {tl:8d} {d.tokens.mean():8.1f} {d.ans_chars.median():16.1f} {sa:12.3f} {ratio:26.2f}')
        TABLE.append(dict(table='accuracy', model=name, strict_acc=d.strict.mean(), lenient_acc=d.lenient.mean(), answered=int(d.got.sum()), truncated=int(d.truncated.sum()), too_long=tl, mean_tokens=d.tokens.mean(), sample_acc=sa))
    say('\n[2] ANSWER-TOKEN PROBABILITY (LP mean) FROM THE GREEDY RUN, on questions with a parseable answer')
    say(f'    {"model":9} {"grading":8} {"n":>4} {"acc":>6} {"mean conf":>9} {"overconf":>9} {"ECE":>6} {"Brier":>6} {"AUROC [95% CI]":>22} {"conf>0.99: wrong":>17} {"AURC":>6}')
    for name in TAGS:
        d = Q[name]; v = d['got'] & d['conf_mean'].notna(); W = pl.boot_weights(500, B, SEED + list(TAGS).index(name))
        for gr in ('strict', 'lenient'):
            y = d[gr].to_numpy(); pm = P1.point_metrics(d.loc[v, 'conf_mean'], y[v.to_numpy()]); lo, hi = P1.boot_ci_single(d['conf_mean'].to_numpy(), y, v.to_numpy(), W)
            say(f'    {name:9} {gr:8} {pm["n"]:4d} {pm["acc"]:6.3f} {pm["mean_conf"]:9.3f} {pm["overconf"]:+9.3f} {pm["ece"]:6.3f} {pm["brier"]:6.3f} {pm["auroc"]:6.3f} [{lo:.3f},{hi:.3f}] {P1.fmt(pm["cw_rate"]):>8} of {pm["cw_n"]:<4d} {pm["aurc"]:6.3f}')
            TABLE.append(dict(table='lp', model=name, grading=gr, auroc_lo=lo, auroc_hi=hi, **pm))
    say('\n[3] SAME PREDICTION: LP vs SC (share of the 5 valid samples that agree with the greedy answer; agreement is strict normalised-text equality)')
    say('    Models without a sample file are skipped.')
    for name in TAGS:
        if not S[name]:
            continue
        d = Q[name]; v = (d['got'] & d['sc_has'] & d['conf_mean'].notna() & d['sc_agree'].notna()).to_numpy(); W = pl.boot_weights(500, B, SEED + 10 + list(TAGS).index(name))
        for gr in ('strict', 'lenient'):
            y = d[gr].to_numpy(); lp = d['conf_mean'].to_numpy(); sc = d['sc_agree'].to_numpy()
            pl_, ps_ = P1.point_metrics(lp[v], y[v]), P1.point_metrics(sc[v], y[v]); diff, dlo, dhi, pnp, pa, pb = P1.paired_diff(sc, lp, y, v, W)
            elo1, ehi1 = P1.boot_ci_single(lp, y, v, W, 'ece'); elo2, ehi2 = P1.boot_ci_single(sc, y, v, W, 'ece')
            say(f'\n  {name} / {gr}   n={int(v.sum())}  accuracy of the greedy answer on these = {pl_["acc"]:.3f}')
            for lab, pm, e in (('LP', pl_, (elo1, ehi1)), ('SC (same pred.)', ps_, (elo2, ehi2))):
                say(f'    {lab:16} mean conf {pm["mean_conf"]:.3f}  overconf {pm["overconf"]:+.3f}  ECE {pm["ece"]:.3f} [{e[0]:.3f},{e[1]:.3f}]  Brier {pm["brier"]:.3f}  AUROC {pm["auroc"]:.3f}  conf>0.99: {P1.fmt(pm["cw_rate"])} of {pm["cw_n"]}  AURC {pm["aurc"]:.3f}')
            say(f'    paired AUROC difference (SC - LP) = {diff:+.3f} [{dlo:+.3f}, {dhi:+.3f}]  share of resamples with SC <= LP: {pnp:.4f}')
            TABLE.append(dict(table='H1_paired', model=name, grading=gr, n=int(v.sum()), auroc_sc=pa, auroc_lp=pb, diff=diff, lo=dlo, hi=dhi))
    say('\n[4] OTHER GREEDY SIGNALS (AUROC on their own; paired difference to LP mean, same resamples) and, where samples exist, SC minus signal')
    for name in TAGS:
        d = Q[name]; W = pl.boot_weights(500, B, SEED + 20 + list(TAGS).index(name)); y = d['strict'].to_numpy()
        say(f'\n  {name} / strict')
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
    say('\n[5] LLAMA AND THE SENTENCE-ANSWER ISSUE')
    for name in TAGS:
        d = Q[name]; m = d['method'].value_counts().to_dict(); say(f'    {name:9} answer extraction methods (greedy): {m}')
    say('\nDONE')
    with open(os.path.join(OUT, 'phase2_triviaqa_v1.1.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'phase2_triviaqa_tables_v1.1.csv'), index=False)


if __name__ == '__main__':
    main()
