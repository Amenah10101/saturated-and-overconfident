"""phase1_extras_v1.1.py -- offline additions to Phase 1 / Phase 2 (no new generation). Every number is computed here from the CSV files.

  [A] single-pass baselines: trace length (fewer tokens = more confident), and a cross-validated logistic combination of
      answer-token probability and trace length; compared with LP mean and with SC (same prediction), paired bootstrap.
  [B] recalibration: Platt scaling (5-fold, out of fold) versus isotonic regression (5-fold, out of fold), for LP and SC (same prediction).
  [C] H5, adaptive sampling (rule fixed in PREREGISTRATION_v1.1.md section 7): draw samples one at a time, stop after 2 if both agree,
      after 3 if 2 of 3 agree, else at 5. Confidence = share of drawn valid samples that agree with the majority; cost = tokens of the samples drawn.
      Compared with fixed k = 1..5 on AURC at matched expected tokens (fixed-k curve interpolated linearly at the adaptive cost).
      A question with no valid answer among the drawn samples gets confidence 0 and counts as wrong.
Run:  python analysis/phase1_extras_v1.1.py     Writes results/summary/phase1_extras_v1.1.txt and phase1_extras_tables_v1.1.csv
Needs analysis/phase1_analysis_v1.0.py, analysis/phase2_triviaqa_v1.1.py, src/run_logged_qa_v1.1.py, src/benchmark_triviaqa.py.
"""
import os, sys, math, random, importlib.util
from collections import Counter
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


P1 = load('p1', os.path.join(HERE, 'phase1_analysis_v1.0.py'))
P2 = load('p2', os.path.join(HERE, 'phase2_triviaqa_v1.1.py'))
QA = P2.QA; ALIASES = P2.ALIASES
RES = pl.RES; OUT = os.path.join(RES, 'summary'); TAGS = pl.TAGS
B = 5000; BH5 = 2000; SEED = 20261126; LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def fmt(x, d=3):
    return 'nan' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


# ------------------------------------------------------------------ fast exact AURC (random tie-breaking in expectation)
def aurc_fast(conf, err):
    conf = np.asarray(conf, float); err = np.asarray(err, float); n = len(conf)
    o = np.argsort(-conf, kind='stable'); c = conf[o]; e = err[o]
    cs = np.concatenate([[0.0], np.cumsum(e)])
    starts = np.concatenate([[0], np.nonzero(c[1:] != c[:-1])[0] + 1]); ends = np.concatenate([starts[1:], [n]])
    total = 0.0
    for s, t in zip(starts, ends):
        k = np.arange(s + 1, t + 1); gm = (cs[t] - cs[s]) / (t - s)
        total += ((cs[s] + (k - s) * gm) / k).sum()
    return total / n


def oof_scores(X, y, k=5, seed=0, kind='logit'):
    """out-of-fold predicted probability of being correct. kind: logit (logistic regression on columns of X) or iso (isotonic on X[:,0])"""
    n = len(y); idx = list(range(n)); random.Random(seed).shuffle(idx); out = np.zeros(n); y = np.asarray(y, int)
    for f in range(k):
        te = np.array(sorted(idx[f::k])); tr = np.array(sorted(set(idx) - set(te)))
        if kind == 'iso':
            out[te] = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(X[tr, 0], y[tr]).predict(X[te, 0])
        else:
            mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-12
            out[te] = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
    return out


def logit(p, clip=1e-4):
    p = np.clip(np.asarray(p, float), clip, 1 - clip); return np.log(p / (1 - p))


# ------------------------------------------------------------------ data frames
def datasets():
    """list of (label, model, frame with columns got, correct, conf_mean, tokens, sc_agree (nan if no samples), set)"""
    out = []
    for name in TAGS:
        q = P1.build(name, P1.load_new(name))
        q = q.assign(correct_s=q['correct'])
        for s in ('main', 'heldout', 'pooled'):
            out.append((f'GSM8K {s}', name, q if s == 'pooled' else q[q['set'] == s], 'correct'))
    for name in TAGS:
        d, ok, has_s = P2.build(name); d = d.assign(correct_s=d['strict'])
        out.append(('TriviaQA strict', name, d, 'strict'))
    return out


# ------------------------------------------------------------------ [A] baselines and combination
def section_A(D):
    say('\n[A] SINGLE-PASS BASELINES (greedy run). AUROC on questions with a parseable answer; combo = logistic regression on [logit(LP mean), log tokens], out of fold.')
    say(f'    {"data":18} {"model":9} {"n":>4} {"LP mean":>8} {"-length":>8} {"combo":>7} {"SC same":>8} | {"length - LP":>20} {"combo - LP":>20} {"combo - SC":>20}')
    for label, name, d, ycol in D:
        has_sc = 'sc_agree' in d.columns
        v = (d['got'] & d['conf_mean'].notna() & (d['sc_agree'].notna() if has_sc else True)).to_numpy(); n = len(d)
        y = d[ycol].to_numpy(); lp = d['conf_mean'].to_numpy(); tok = d['tokens'].to_numpy().astype(float)
        X = np.column_stack([logit(np.nan_to_num(lp, nan=0.5)), np.log(tok)])
        combo = np.full(n, np.nan); combo[v] = oof_scores(X[v], y[v], kind='logit')
        W = pl.boot_weights(n, B, SEED + len(label) * 7 + list(TAGS).index(name))
        pa = {}
        pa['lp'] = pl.auroc(lp[v], y[v]); pa['len'] = pl.auroc(-tok[v], y[v]); pa['combo'] = pl.auroc(combo[v], y[v])
        d1 = P1.paired_diff(-tok, lp, y, v, W); d2 = P1.paired_diff(combo, lp, y, v, W)
        sc_txt = f'{"":>8}'; d3txt = f'{"":>20}'
        if has_sc:
            sc = d['sc_agree'].to_numpy(); pa['sc'] = pl.auroc(sc[v], y[v]); d3 = P1.paired_diff(combo, sc, y, v, W)
            sc_txt = f'{pa["sc"]:8.3f}'; d3txt = f'{d3[0]:+.3f} [{d3[1]:+.3f},{d3[2]:+.3f}]'
            TABLE.append(dict(table='A_combo_vs_sc', data=label, model=name, diff=d3[0], lo=d3[1], hi=d3[2]))
        say(f'    {label:18} {name:9} {int(v.sum()):4d} {pa["lp"]:8.3f} {pa["len"]:8.3f} {pa["combo"]:7.3f} {sc_txt} | {d1[0]:+.3f} [{d1[1]:+.3f},{d1[2]:+.3f}] {d2[0]:+.3f} [{d2[1]:+.3f},{d2[2]:+.3f}] {d3txt:>20}')
        TABLE.append(dict(table='A_baselines', data=label, model=name, n=int(v.sum()), auroc_lp=pa['lp'], auroc_neg_length=pa['len'], auroc_combo=pa['combo'], auroc_sc=pa.get('sc', np.nan),
                          len_minus_lp=d1[0], len_lo=d1[1], len_hi=d1[2], combo_minus_lp=d2[0], combo_lo=d2[1], combo_hi=d2[2]))


# ------------------------------------------------------------------ [B] recalibration
def section_B(D):
    say('\n[B] RECALIBRATION OUT OF FOLD (5 folds, same folds for every method): ECE (10 equal-width bins) and Brier, on questions with a parseable answer (and, for SC, a valid sample).')
    say(f'    {"data":18} {"model":9} {"signal":6} {"raw ECE":>8} {"Platt ECE":>10} {"isotonic ECE":>13} | {"raw Brier":>9} {"Platt":>7} {"isotonic":>9}')
    for label, name, d, ycol in D:
        if label.endswith('main') or label.endswith('heldout'):
            continue                                            # pooled GSM8K and TriviaQA only (the sets are small)
        has_sc = 'sc_agree' in d.columns
        v = (d['got'] & d['conf_mean'].notna() & (d['sc_agree'].notna() if has_sc else True)).to_numpy(); y = d[ycol].to_numpy()[v]
        for sig in (['conf_mean'] + (['sc_agree'] if has_sc else [])):
            c = d[sig].to_numpy()[v].astype(float); X = np.column_stack([c])
            pl_p = oof_scores(np.column_stack([logit(c)]), y, kind='logit'); pl_i = oof_scores(X, y, kind='iso')
            r = [pl.ece(c, y), pl.ece(pl_p, y), pl.ece(pl_i, y), pl.brier(c, y), pl.brier(pl_p, y), pl.brier(pl_i, y)]
            say(f'    {label:18} {name:9} {"LP" if sig == "conf_mean" else "SC":6} {r[0]:8.3f} {r[1]:10.3f} {r[2]:13.3f} | {r[3]:9.3f} {r[4]:7.3f} {r[5]:9.3f}')
            TABLE.append(dict(table='B_recal', data=label, model=name, signal=sig, ece_raw=r[0], ece_platt=r[1], ece_iso=r[2], brier_raw=r[3], brier_platt=r[4], brier_iso=r[5]))


# ------------------------------------------------------------------ [C] adaptive sampling (H5)
def sample_lists(name, bench):
    """per question: list of 5 tuples (answer_value or None, tokens_used, gold-check function result)"""
    tag = TAGS[name]; out = {}
    if bench == 'gsm8k':
        for s in ('main', 'heldout'):
            sm = pd.read_csv(os.path.join(RES, tag, 'logged', f'gsm8k-{s}_sample.csv'), dtype={'answer_value': str, 'correct_answer': str})
            for i, g in sm.groupby('id'):
                g = g.sort_values('sample'); gold = float(g['correct_answer'].iloc[0])
                out[f'{s}:{i}'] = ([a if isinstance(a, str) else None for a in g['answer_value']], g['tokens_used'].to_numpy().astype(float),
                                   (lambda a, gold=gold: a is not None and float(a) == gold), s)
    else:
        sm = pd.read_csv(os.path.join(RES, tag, 'logged', 'triviaqa_sample.csv'), dtype={'answer_value': str})
        for i, g in sm.groupby('id'):
            g = g.sort_values('sample'); al = {QA.normalize(a) for a in ALIASES[i]}
            out[i] = ([a if isinstance(a, str) else None for a in g['answer_value']], g['tokens_used'].to_numpy().astype(float), (lambda a, al=al: a is not None and a in al), 'trivia')
    return out


def policy_row(answers, tokens, ok_fn, k):
    v = [a for a in answers[:k] if a is not None]
    if not v:
        return 0.0, False, float(tokens[:k].sum())
    top, ct = Counter(v).most_common(1)[0]
    return ct / len(v), bool(ok_fn(top)), float(tokens[:k].sum())


def adaptive_row(answers, tokens, ok_fn):
    for j in range(2, 6):
        v = [a for a in answers[:j] if a is not None]
        if j == 2 and len(v) == 2 and v[0] == v[1]:
            break
        if j == 3 and v and Counter(v).most_common(1)[0][1] >= 2:
            break
    conf, ok, cost = policy_row(answers, tokens, ok_fn, j)
    return conf, ok, cost, j


def interp_at(costs, vals, x):
    return float(np.interp(x, costs, vals))


def section_C():
    say('\n[C] H5: ADAPTIVE SAMPLING VS FIXED k (majority answer of the first k samples; samples inside one batch are treated as drawn one after another)')
    say('    adaptive rule: stop after 2 samples if both agree; after 3 samples if 2 of 3 agree; otherwise 5.   Decision rule (preregistered): supported if the adaptive AURC is not worse than')
    say('    the fixed-k curve at the same expected tokens by more than 0.01, at equal or lower expected tokens (the interval of the difference is reported).')
    rng = np.random.default_rng(SEED)
    for bench, names in (('gsm8k', list(TAGS)), ('trivia', ['DeepSeek', 'Qwen', 'Llama'])):
        for name in names:
            L = sample_lists(name, bench); keys = sorted(L)
            for part in (['main', 'heldout', 'pooled'] if bench == 'gsm8k' else ['trivia']):
                ks = [k for k in keys if part == 'pooled' or L[k][3] == part]; n = len(ks)
                fixed = {k: np.array([policy_row(L[q][0], L[q][1], L[q][2], k) for q in ks]) for k in (1, 2, 3, 4, 5)}
                ad = np.array([adaptive_row(L[q][0], L[q][1], L[q][2]) for q in ks])
                def stats(arr, idx=None):
                    a = arr if idx is None else arr[idx]
                    return aurc_fast(a[:, 0], 1 - a[:, 1]), a[:, 2].mean(), a[:, 1].mean()
                fc = [stats(fixed[k]) for k in (1, 2, 3, 4, 5)]; ac = stats(ad)
                curve_aurc = lambda cost, fcs: interp_at([f[1] for f in fcs], [f[0] for f in fcs], cost)
                diff = ac[0] - curve_aurc(ac[1], fc)
                idxs = rng.integers(0, n, size=(BH5, n)); ds = []
                for ix in idxs:
                    fcs = [stats(fixed[k], ix) for k in (1, 2, 3, 4, 5)]; a = stats(ad, ix)
                    c1 = [f[1] for f in fcs]
                    if not (a[1] >= min(c1) and a[1] <= max(c1)) or any(np.diff(c1) <= 0):
                        continue
                    ds.append(a[0] - curve_aurc(a[1], fcs))
                lo, hi = pl.pct_ci(ds)
                say(f'\n  {"GSM8K " + part if bench == "gsm8k" else "TriviaQA strict"} / {name}   n={n}   mean samples drawn by the adaptive rule: {ad[:, 3].mean():.2f}')
                say(f'    {"policy":12} {"mean tokens":>11} {"accuracy":>8} {"AURC":>7}')
                for k, f in zip((1, 2, 3, 4, 5), fc):
                    say(f'    fixed k={k:<4d} {f[1]:11.1f} {f[2]:8.3f} {f[0]:7.3f}')
                say(f'    {"adaptive":12} {ac[1]:11.1f} {ac[2]:8.3f} {ac[0]:7.3f}')
                say(f'    adaptive AURC minus fixed-curve AURC at the same tokens = {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]  (cost saving against fixed k=5: {100 * (1 - ac[1] / fc[4][1]):.1f}%)   '
                    f'H5 {"SUPPORTED" if (diff <= 0.01 and hi <= 0.01) else ("NOT CLEARLY SUPPORTED (interval upper end above 0.01)" if diff <= 0.01 else "NOT SUPPORTED")}')
                TABLE.append(dict(table='C_H5', data=('GSM8K ' + part) if bench == 'gsm8k' else 'TriviaQA strict', model=name, n=n, adaptive_samples=ad[:, 3].mean(), adaptive_tokens=ac[1],
                                  adaptive_acc=ac[2], adaptive_aurc=ac[0], fixed5_tokens=fc[4][1], fixed5_aurc=fc[4][0], diff=diff, lo=lo, hi=hi))


def selftest():
    rs = np.random.default_rng(0); ok = True
    for _ in range(5):
        c = np.round(rs.random(60), 1); e = (rs.random(60) < 0.4).astype(float)
        a, b = aurc_fast(c, e), pl.aurc(c, 1 - e)
        ok &= abs(a - b) < 1e-9
    print('aurc_fast equals paperlib.aurc on tie-heavy random data:', 'PASS' if ok else 'FAIL')
    print('adaptive stops at 2 on agreement:', adaptive_row(['1', '1', '2', '3', '4'], np.ones(5), lambda a: a == '1')[3] == 2)
    print('adaptive stops at 3 on 2 of 3:', adaptive_row(['1', '2', '1', '3', '4'], np.ones(5), lambda a: a == '1')[3] == 3)
    print('adaptive goes to 5 without agreement:', adaptive_row(['1', '2', '3', '4', '5'], np.ones(5), lambda a: a == '1')[3] == 5)
    print('fixed k=1 has confidence 1:', policy_row(['7', '8'], np.ones(2), lambda a: a == '7', 1)[0] == 1.0)
    return 0 if ok else 1


def main():
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    say('=' * 100); say('PHASE 1 EXTRAS (offline)   bootstrap %d (A), %d (C), seed %d' % (B, BH5, SEED)); say('=' * 100)
    D = datasets(); section_A(D); section_B(D); section_C(); say('\nDONE')
    with open(os.path.join(OUT, 'phase1_extras_v1.1.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'phase1_extras_tables_v1.1.csv'), index=False)


if __name__ == '__main__':
    main()
