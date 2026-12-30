"""signal_variants_v1.1.py (v1.0 plus one fix: TriviaQA token logs are decoded with skip_special_tokens=True, as that runner did) -- is the weakness of answer-span probability an artifact of how the signal is defined?  (H7, H8)

Rules are fixed in PREREGISTRATION_v1.4.md, entries 12 to 14. Every number is computed here from the files in results/<model>/logged/.
Run from anywhere:   python analysis/signal_variants_v1.1.py
Needs (part B only) the local Hugging Face tokenizers of the three models; part A needs only the CSV files.
Writes: results/summary/signal_variants_v1.1.txt  and  results/summary/signal_variants_tables_v1.1.csv
Self-test (no data, no tokenizer):   python analysis/signal_variants_v1.1.py --selftest

[A] ENSEMBLING CONTROL (H8). For the greedy answer, three signals built from the same five samples SC uses:
      aggregate LP        mean answer-span probability over the valid samples, whatever each sample answered
      agreeing-sample LP  mean answer-span probability of the samples that agree with the greedy answer (0 when none agrees)
      agreement x LP      sum of the answer-span probabilities of the agreeing samples / number of valid samples
    Question: does averaging probabilities over the same samples give what SC gives?
[B] SPAN DEFINITION (H7). For the greedy answer, from the saved token logs:
      LP mean (baseline), geometric mean over the span, joint probability (product) over the span,
      previous-mention LP (probability at the closest earlier occurrence of the same answer token ids in the generated text).
    Each answer span is re-derived with the runner's own extraction function and checked against the span statistics stored in the CSV.
"""
import os, sys, gzip, json, math, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), 'src'); sys.path.insert(0, HERE)
import paperlib as pl


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


P1 = load('p1', os.path.join(HERE, 'phase1_analysis_v1.0.py'))
RL = load('rl_sv', os.path.join(SRC, 'run_logged_v1.1.py'))
QA = load('qa_sv', os.path.join(SRC, 'run_logged_qa_v1.1.py'))
RES = pl.RES; OUT = os.path.join(RES, 'summary'); TAGS = pl.TAGS
MODEL_KEY = {'DeepSeek': 'deepseek', 'Qwen': 'qwen', 'Llama': 'llama'}
SETKEY = {'gsm8k-main': 'main', 'gsm8k-heldout': 'heldout', 'triviaqa': 'triviaqa', 'arc': 'arc'}
GROUPS = {'GSM8K (main+held-out)': ['gsm8k-main', 'gsm8k-heldout'], 'TriviaQA (strict)': ['triviaqa'], 'ARC-Challenge': ['arc']}
B = 5000; SEED = 20261204; TOL = 5e-6
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def read(path):
    return pd.read_csv(path, dtype={'model_answer': str, 'answer_value': str, 'correct_answer': str})


def load_pair(name, b):
    d = os.path.join(RES, TAGS[name], 'logged')
    return read(os.path.join(d, f'{b}_greedy.csv')), read(os.path.join(d, f'{b}_sample.csv'))


# ------------------------------------------------------------------ [A] signals built from the five samples
def sample_variants(g, sm, key):
    """aggregate LP, agreeing-sample LP, agreement x LP for the greedy answer of each question; returns dict key -> (agg, agr, prod), and a count of valid samples with no probability"""
    grp = {i: d for i, d in sm.groupby('id')}; out = {}; bad = 0
    for _, r in g.iterrows():
        d = grp[r['id']]; ans = [a if isinstance(a, str) else None for a in d['answer_value']]
        cm = d['conf_mean'].to_numpy(float); gv = r['answer_value'] if isinstance(r['answer_value'], str) else None
        val = [k for k, a in enumerate(ans) if a is not None]
        bad += sum(1 for k in val if not np.isfinite(cm[k]))
        val = [k for k in val if np.isfinite(cm[k])]
        k0 = f'{key}:{r["id"]}'
        if not val or gv is None:
            out[k0] = (np.nan, np.nan, np.nan); continue
        ag = [k for k in val if ans[k] == gv]
        out[k0] = (float(np.mean(cm[val])), float(np.mean(cm[ag])) if ag else 0.0, float(sum(cm[k] for k in ag) / len(val)))
    return out, bad


def build_q(name, benches):
    data = {SETKEY[b]: load_pair(name, b) for b in benches}
    q = P1.build(name, data); agg, bad = {}, 0
    for b in benches:
        o, bd = sample_variants(*data[SETKEY[b]], SETKEY[b]); agg.update(o); bad += bd
    q['agg_lp'] = [agg[k][0] for k in q.index]; q['lp_agree'] = [agg[k][1] for k in q.index]; q['agree_lp'] = [agg[k][2] for k in q.index]
    return q, bad


def compare(q, variants, seed, subset=None):
    """AUROC of LP, SC and each variant on one valid set (same questions for every signal), and paired bootstrap differences:
    variant - LP and SC - variant. subset: optional boolean Series restricting the questions."""
    valid = (q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()).to_numpy().astype(bool).copy()
    for v in variants:
        valid &= q[v].notna().to_numpy()
    if subset is not None:
        valid &= subset.to_numpy()
    y = q['correct'].to_numpy(bool); n = len(q); W = pl.boot_weights(n, B, seed)
    lp, sc = q['conf_mean'].to_numpy(float), q['sc_agree'].to_numpy(float)
    res = dict(n=int(valid.sum()), acc=float(y[valid].mean()) if valid.any() else float('nan'),
               auc_lp=pl.auroc(lp[valid], y[valid]), auc_sc=pl.auroc(sc[valid], y[valid]), v={})
    d0 = P1.paired_diff(sc, lp, y, valid, W); res['sc_minus_lp'] = d0[:3]
    for v in variants:
        x = q[v].to_numpy(float)
        a = P1.paired_diff(x, lp, y, valid, W); c = P1.paired_diff(sc, x, y, valid, W)
        res['v'][v] = dict(auc=pl.auroc(x[valid], y[valid]), v_minus_lp=a[:3], sc_minus_v=c[:3])
    return res


def fmt_ci(t):
    return f'{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]'


def closes_gap(r, v):
    a, c = r['v'][v]['v_minus_lp'], r['v'][v]['sc_minus_v']
    return a[1] > 0 and c[1] <= 0     # interval of (variant - LP) above zero, interval of (SC - variant) includes zero or lies below it


# ------------------------------------------------------------------ [B] span variants from the token logs
def tok_file(path):
    out = {}
    if not os.path.exists(path):
        return None
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                j = json.loads(line); out[j['id']] = j
    return out


def get_decoder(model_key):
    try:
        from transformers import AutoTokenizer
    except Exception as e:
        return None, f'transformers not importable ({e})'
    cfg = RL.MODELS[model_key]
    try:
        tk = AutoTokenizer.from_pretrained(cfg['id'], local_files_only=True)
    except Exception:
        try:
            tk = AutoTokenizer.from_pretrained(cfg['id'])
        except Exception as e:
            return None, f'tokenizer {cfg["id"]} not available ({type(e).__name__})'
    caches = {True: {}, False: {}}

    def make(skip):
        # the GSM8K runner decodes with skip_special_tokens=False, the TriviaQA runner with True (end-of-reply marker becomes ''); use the same as the runner
        def dec(t):
            c = caches[skip]
            if t not in c:
                c[t] = tk.decode([t], skip_special_tokens=skip)
            return c[t]
        return dec
    return make, None


def analyze_row(tr, row, dec, find_span, family):
    """re-derive the answer span of one greedy generation and compute the span variants.
    tr: token-log row (tokens, logp, text); row: CSV row dict (truncated, conf_mean, conf_first, conf_min, span_tokens).
    Returns (dict of variants, None) or (None, reason)."""
    ids, logp = tr['tokens'], tr['logp']
    pieces = [dec(t) for t in ids]; text = ''.join(pieces)
    if text != tr['text']:
        return None, 'decoded text differs from the stored text'
    offs = []; pos = 0
    for p in pieces:
        offs.append((pos, pos + len(p))); pos += len(p)
    span, _ = find_span(text, bool(row['truncated']), family)
    if span is None:
        return None, 'no span'
    idxs = [i for i, (s, e) in enumerate(offs) if s < span[1] and e > span[0]]
    if not idxs:
        return None, 'no span'
    lp = [logp[i] for i in idxs]; pr = [math.exp(x) for x in lp]; L = len(idxs)
    if (L != int(row['span_tokens']) or abs(sum(pr) / L - float(row['conf_mean'])) > TOL or abs(pr[0] - float(row['conf_first'])) > TOL
            or abs(min(pr) - float(row['conf_min'])) > TOL):
        return None, 'span statistics differ from the stored ones'
    span_ids = ids[idxs[0]:idxs[-1] + 1]; prev = None
    for j in range(idxs[0] - L, -1, -1):
        if ids[j:j + L] == span_ids:
            prev = j; break
    return dict(geom_span=math.exp(sum(lp) / L), joint_span=math.exp(sum(lp)),
                prev_lp=(sum(math.exp(logp[k]) for k in range(prev, prev + L)) / L) if prev is not None else np.nan,
                has_prev=prev is not None), None


def token_variants(name, benches, q):
    mk = MODEL_KEY[name]; make, why = get_decoder(mk)
    if make is None:
        return None, why
    fam = RL.MODELS[mk]['family']; cols = {c: {} for c in ('geom_span', 'joint_span', 'prev_lp', 'has_prev')}
    stats = dict(rows=0, ok=0, bad=0); reasons = {}
    for b in benches:
        d = os.path.join(RES, TAGS[name], 'logged'); T = tok_file(os.path.join(d, f'{b}_greedy.tokens.jsonl.gz'))
        if T is None:
            return None, f'token file for {b} not found'
        g = read(os.path.join(d, f'{b}_greedy.csv')); ff = RL.find_span if b.startswith('gsm8k') else QA.find_span
        for _, r in g.iterrows():
            if not bool(r['got_final_answer']):
                continue
            stats['rows'] += 1
            res, why_not = analyze_row(T[r['id']], r, make(not b.startswith('gsm8k')), ff, fam)
            if res is None:
                stats['bad'] += 1; reasons[why_not] = reasons.get(why_not, 0) + 1; continue
            stats['ok'] += 1; k = f'{SETKEY[b]}:{r["id"]}'
            for c in cols:
                cols[c][k] = res[c]
    for c in cols:
        q[c] = [cols[c].get(k, np.nan) for k in q.index]
    q['has_prev'] = q['has_prev'].astype(float)
    return (stats, reasons), None


# ------------------------------------------------------------------ main
def main():
    say('=' * 110)
    say('SIGNAL VARIANTS: ensembling control (H8) and span definition (H7).  Rules: PREREGISTRATION_v1.4.md entries 12 to 14.  bootstrap resamples %d, seed %d' % (B, SEED))
    say('=' * 110)
    h8_cells = []
    say('\n[A] ENSEMBLING CONTROL (H8): SC vs signals built from the same five samples, on the greedy answer (same questions for every signal)')
    say('    aggregate LP = mean answer-span probability over valid samples; agreeing LP = same over the samples that agree with the greedy answer (0 if none);')
    say('    agreement x LP = sum of agreeing probabilities / number of valid samples.  Intervals: question-level bootstrap.')
    for gi, (gname, benches) in enumerate(GROUPS.items()):
        say(f'\n  {gname}')
        say(f'    {"model":9} {"n":>4} {"acc":>6} | {"LP":>6} {"SC":>6} {"aggLP":>6} {"agrLP":>6} {"agr*LP":>6} | {"SC - LP":>24} | {"best variant":>12} {"SC - best":>24}  SC beats best?')
        for mi, name in enumerate(TAGS):
            q, bad = build_q(name, benches); V = ['agg_lp', 'lp_agree', 'agree_lp']
            r = compare(q, V, SEED + 100 * gi + mi)
            best = max(V, key=lambda v: r['v'][v]['auc']); sb = r['v'][best]['sc_minus_v']; wins = sb[1] > 0
            h8_cells.append((gname, name, wins))
            say(f'    {name:9} {r["n"]:4d} {r["acc"]:6.3f} | {r["auc_lp"]:6.3f} {r["auc_sc"]:6.3f} {r["v"]["agg_lp"]["auc"]:6.3f} {r["v"]["lp_agree"]["auc"]:6.3f} {r["v"]["agree_lp"]["auc"]:6.3f} | '
                f'{fmt_ci(r["sc_minus_lp"]):>24} | {best:>12} {fmt_ci(sb):>24}  {"yes" if wins else "no"}' + (f'   (valid samples without a probability: {bad})' if bad else ''))
            TABLE.append(dict(part='A', group=gname, model=name, n=r['n'], acc=r['acc'], auc_lp=r['auc_lp'], auc_sc=r['auc_sc'],
                              **{f'auc_{v}': r['v'][v]['auc'] for v in V}, sc_minus_lp=r['sc_minus_lp'][0], sc_minus_lp_lo=r['sc_minus_lp'][1], sc_minus_lp_hi=r['sc_minus_lp'][2],
                              best_variant=best, sc_minus_best=sb[0], sc_minus_best_lo=sb[1], sc_minus_best_hi=sb[2]))
    nw = sum(w for *_, w in h8_cells)
    say(f'\n  H8 decision (entry 13): SC minus the best variant has an interval above zero in {nw} of {len(h8_cells)} cells. '
        + ('SUPPORTED (most cells).' if nw > len(h8_cells) / 2 else 'NOT SUPPORTED.'))

    say('\n[B] SPAN DEFINITION (H7): greedy answers, variants from the saved token logs')
    say('    geometric mean and joint probability over the answer span; previous-mention LP = mean probability of the closest earlier occurrence of the same answer token ids.')
    h7 = {}
    for gi, (gname, benches) in enumerate(list(GROUPS.items())[:2]):
        say(f'\n  {gname}')
        for mi, name in enumerate(TAGS):
            q, _ = build_q(name, benches)
            out, why = token_variants(name, benches, q)
            if out is None:
                say(f'    {name:9} part B skipped: {why}'); continue
            stats, reasons = out
            say(f'    {name:9} span re-derivation: {stats["ok"]} of {stats["rows"]} answered questions reproduce the stored span statistics'
                + (f'; excluded {stats["bad"]}: ' + '; '.join(f'{k} ({v})' for k, v in reasons.items()) if stats['bad'] else ''))
            if stats['ok'] == 0 or stats['ok'] < 0.95 * stats['rows']:
                say('      too few rows reproduce the stored statistics; the tokenizer or the logs do not match the runs, part B skipped for this cell'); continue
            V = ['geom_span', 'joint_span']; r = compare(q, V, SEED + 1000 + 100 * gi + mi)
            say(f'      n={r["n"]}  acc={r["acc"]:.3f}   AUROC  LP {r["auc_lp"]:.3f}   geometric {r["v"]["geom_span"]["auc"]:.3f}   joint {r["v"]["joint_span"]["auc"]:.3f}   SC {r["auc_sc"]:.3f}   (SC - LP {fmt_ci(r["sc_minus_lp"])})')
            for v in V:
                say(f'        {v:11} - LP {fmt_ci(r["v"][v]["v_minus_lp"]):>24}   SC - {v:11} {fmt_ci(r["v"][v]["sc_minus_v"]):>24}   closes the gap: {"yes" if closes_gap(r, v) else "no"}')
                h7.setdefault((gname, v), {})[name] = closes_gap(r, v)
                TABLE.append(dict(part='B', group=gname, model=name, variant=v, n=r['n'], auc_lp=r['auc_lp'], auc_variant=r['v'][v]['auc'], auc_sc=r['auc_sc'],
                                  v_minus_lp=r['v'][v]['v_minus_lp'][0], v_minus_lp_lo=r['v'][v]['v_minus_lp'][1], v_minus_lp_hi=r['v'][v]['v_minus_lp'][2],
                                  sc_minus_v=r['v'][v]['sc_minus_v'][0], sc_minus_v_lo=r['v'][v]['sc_minus_v'][1], sc_minus_v_hi=r['v'][v]['sc_minus_v'][2], closes_gap=closes_gap(r, v)))
            # previous-mention (copying) on the questions that have one
            has = q['has_prev'] == 1.0
            ans = q['got'] & q['conf_mean'].notna()
            say(f'      previous mention: {int((has & ans).sum())} of {int(ans.sum())} answered questions have one')
            for lab, m in (('with previous mention', has & ans), ('without', (~has) & ans)):
                if m.sum() > 0:
                    say(f'        {lab:22} n={int(m.sum()):4d}  accuracy {q.loc[m, "correct"].mean():.3f}  mean LP {q.loc[m, "conf_mean"].mean():.4f}  share LP>0.99 {(q.loc[m, "conf_mean"] > 0.99).mean():.3f}')
            if (has & ans).sum() >= 30:
                rp = compare(q, ['prev_lp'], SEED + 2000 + 100 * gi + mi, subset=has)
                say(f'        on the {rp["n"]} questions with a previous mention: AUROC LP {rp["auc_lp"]:.3f}   previous-mention LP {rp["v"]["prev_lp"]["auc"]:.3f}   SC {rp["auc_sc"]:.3f}   '
                    f'(prev - LP {fmt_ci(rp["v"]["prev_lp"]["v_minus_lp"])};  SC - prev {fmt_ci(rp["v"]["prev_lp"]["sc_minus_v"])};  closes the gap: {"yes" if closes_gap(rp, "prev_lp") else "no"})')
                TABLE.append(dict(part='B', group=gname, model=name, variant='prev_lp (subset with a previous mention)', n=rp['n'], auc_lp=rp['auc_lp'], auc_variant=rp['v']['prev_lp']['auc'], auc_sc=rp['auc_sc'],
                                  v_minus_lp=rp['v']['prev_lp']['v_minus_lp'][0], v_minus_lp_lo=rp['v']['prev_lp']['v_minus_lp'][1], v_minus_lp_hi=rp['v']['prev_lp']['v_minus_lp'][2],
                                  sc_minus_v=rp['v']['prev_lp']['sc_minus_v'][0], sc_minus_v_lo=rp['v']['prev_lp']['sc_minus_v'][1], sc_minus_v_hi=rp['v']['prev_lp']['sc_minus_v'][2], closes_gap=closes_gap(rp, 'prev_lp')))
                h7.setdefault((gname, 'prev_lp'), {})[name] = closes_gap(rp, 'prev_lp')
    g0 = list(GROUPS)[0]
    say('\n  H7 decision (entry 12), GSM8K pooled: a variant closes the gap in how many of the three models?')
    for v in ('geom_span', 'joint_span', 'prev_lp'):
        d = h7.get((g0, v), {})
        say(f'    {v:11} {sum(d.values())} of {len(d)} models evaluated' if d else f'    {v:11} not evaluated (part B skipped)')
    ev = [sum(h7.get((g0, v), {}).values()) for v in ('geom_span', 'joint_span', 'prev_lp') if h7.get((g0, v))]
    if ev:
        say('  H7 (the weakness of LP is an artifact of the span definition): ' + ('SUPPORTED (at least one variant closes the gap in at least two models).' if max(ev) >= 2
            else 'NOT SUPPORTED: no variant closes the gap in two or more models; the weakness of LP is not an artifact of the span definition.'))
    else:
        say('  H7 not evaluated (part B skipped everywhere).')
    say('\nDONE')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'signal_variants_v1.1.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'signal_variants_tables_v1.1.csv'), index=False)
    return 0


# ------------------------------------------------------------------ self-test
def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)
    vocab = {1: 'The ', 2: 'cost ', 3: 'is ', 4: '$', 5: '4', 6: '2', 7: ' So ', 8: '\\boxed{', 9: '}', 11: '1', 12: '7'}
    dec = lambda t: vocab[t]
    probs = [.9, .9, .9, .9, .5, .6, .9, .9, .99, .98, .9]
    lg = lambda ps: [round(math.log(p), 6) for p in ps]
    row = dict(truncated=False, conf_mean=.985, conf_first=.99, conf_min=.98, span_tokens=2)
    ids = [1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 9]; text = ''.join(vocab[t] for t in ids)
    res, why = analyze_row(dict(tokens=ids, logp=lg(probs), text=text), row, dec, RL.find_span, 'other')
    check('copy case: span found and checked against the stored statistics', res is not None)
    check('geometric mean over the span', abs(res['geom_span'] - math.sqrt(.99 * .98)) < 1e-5)
    check('joint probability over the span', abs(res['joint_span'] - .99 * .98) < 1e-5)
    check('previous mention found, its probability is the mean of 0.5 and 0.6', res['has_prev'] and abs(res['prev_lp'] - .55) < 1e-5)
    ids2 = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 9]; text2 = ''.join(vocab[t] for t in ids2)
    res2, _ = analyze_row(dict(tokens=ids2, logp=lg(probs), text=text2), row, dec, RL.find_span, 'other')
    check('answer 17 never mentioned before: no previous mention, nan', res2 is not None and (not res2['has_prev']) and math.isnan(res2['prev_lp']))
    r3, why3 = analyze_row(dict(tokens=ids, logp=lg(probs), text=text + 'x'), row, dec, RL.find_span, 'other')
    check('stored text differs from the decoded text: refused', r3 is None and 'text' in why3)
    bad_row = dict(row, conf_mean=.5)
    r4, why4 = analyze_row(dict(tokens=ids, logp=lg(probs), text=text), bad_row, dec, RL.find_span, 'other')
    check('stored span statistics differ: refused', r4 is None and 'statistics' in why4)
    r5, why5 = analyze_row(dict(tokens=ids[:7], logp=lg(probs[:7]), text=''.join(vocab[t] for t in ids[:7])), dict(row, truncated=True), dec, RL.find_span, 'other')
    check('no boxed answer and truncated: no span', r5 is None and why5 == 'no span')
    # sample-based variants
    g = pd.DataFrame([dict(id='q1', answer_value='1.0')])
    sm = pd.DataFrame(dict(id=['q1'] * 5, answer_value=['1.0', '1.0', '2.0', '1.0', None], conf_mean=[.9, .8, .7, .6, np.nan]))
    out, bad = sample_variants(g, sm, 's')
    a, b, c = out['s:q1']
    check('aggregate LP = mean of the four valid samples', abs(a - .75) < 1e-12)
    check('agreeing-sample LP = mean over the three agreeing samples', abs(b - (.9 + .8 + .6) / 3) < 1e-12)
    check('agreement x LP = agreeing probabilities / number of valid samples', abs(c - (.9 + .8 + .6) / 4) < 1e-12)
    sm2 = pd.DataFrame(dict(id=['q1'] * 5, answer_value=['2.0'] * 5, conf_mean=[.5] * 5))
    out2, _ = sample_variants(g, sm2, 's')
    check('no sample agrees: agreeing-sample LP and agreement x LP are 0', out2['s:q1'][1] == 0.0 and out2['s:q1'][2] == 0.0)
    # comparison machinery on synthetic data: a variant that separates perfectly has AUROC 1 and beats LP
    rng = np.random.default_rng(1); n = 300; y = rng.random(n) < .5
    q = pd.DataFrame(dict(got=True, sc_has=True, conf_mean=rng.random(n), sc_agree=np.where(y, .8, .2) + rng.normal(0, .05, n), correct=y,
                          perfect=np.where(y, 1.0, 0.0)), index=[f'k{i}' for i in range(n)])
    r = compare(q, ['perfect'], 7)
    check('perfect variant has AUROC 1.000', abs(r['v']['perfect']['auc'] - 1.0) < 1e-12)
    check('perfect variant beats a random LP: interval above zero', r['v']['perfect']['v_minus_lp'][1] > 0)
    check('closes_gap logic: SC cannot beat the perfect variant, so the gap counts as closed', closes_gap(r, 'perfect'))
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
