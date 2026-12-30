"""rerun4096_v1.0.py -- what happens to the greedy generations that hit the 2048-token cap when they get 4096 tokens?

Every number is computed here from the files in results/<model>/logged/. Nothing is typed in by hand.
Run from anywhere:   python analysis/rerun4096_v1.0.py
Writes: results/summary/rerun4096_v1.0.txt  and  results/summary/rerun4096_tables_v1.0.csv

Inputs per model and question set (GSM8K main, GSM8K held-out, TriviaQA, ARC-Challenge):
  <set>_greedy.csv                      the original greedy run (2048-token cap)           -- never modified
  <set>_greedy_rerun4096.csv (+ .tokens.jsonl.gz)   the rerun of the truncated questions with a 4096-token cap
Sets without a rerun file are listed as "not provided" and skipped.

Status of the result (PREREGISTRATION_v1.3.md, entry 9): the 2048-token results stay the primary numbers.
This script produces the labelled sensitivity analysis. It does not decide which run is reported.

[0] integrity       the rerun covers exactly the truncated questions, settings are as planned, correctness is recomputed
[1] outcome         how many of the truncated questions now finish, and how many of those are correct
[2] reproduction    does the rerun repeat the original generation for its first 2048 tokens? (greedy decoding on a GPU is
                    not always bit-identical; a rerun that departs from the original is not a continuation of it)
[3] sensitivity     greedy accuracy with the rerun results substituted for the truncated rows (and, separately, only where the
                    rerun reproduced the original)
[4] repetition      for rerun rows that still have no answer: how repetitive is the text between token 2048 and 4096?
"""
import os, sys, csv, gzip, json, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), 'src'); sys.path.insert(0, HERE)
import paperlib as pl


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


P1 = load('p1', os.path.join(HERE, 'phase1_analysis_v1.0.py'))
QA = load('qa', os.path.join(SRC, 'run_logged_qa_v1.1.py'))
ALIASES = {b['id']: b['answer'] for b in load('bq', os.path.join(SRC, 'benchmark_triviaqa.py')).BENCHMARK}
RES = pl.RES; OUT = os.path.join(RES, 'summary'); TAGS = pl.TAGS
SETS = ('gsm8k-main', 'gsm8k-heldout', 'triviaqa', 'arc')
LOG = []; TABLE = []
CAP_OLD, CAP_NEW, WIN, REP_CUT = 2048, 4096, 10, 0.2
PROMPT_OK = None


def say(s=''):
    print(s); LOG.append(s)


def rd(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def tok_file(path):
    out = {}
    if not os.path.exists(path):
        return None
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                j = json.loads(line); out[j['id']] = j
    return out


def recompute_correct(bench, row):
    if row['got_final_answer'] != 'True':
        return False
    if bench.startswith('gsm8k'):
        v = row['answer_value']
        return v != '' and bool(P1.num_equal(float(v), float(row['correct_answer'])))
    if bench == 'triviaqa':
        return bool(QA.is_correct(row['model_answer'], ALIASES[row['id']]))
    return row['answer_value'] != '' and row['answer_value'] == row['correct_answer']


def distinct_ratio(toks, n=WIN):
    g = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return len(set(g)) / len(g) if g else float('nan')


def main():
    say('=' * 100)
    say('GREEDY GENERATIONS THAT HIT THE 2048-TOKEN CAP, RERUN WITH A 4096-TOKEN CAP (sensitivity analysis; 2048 results stay primary)')
    say('=' * 100)
    ok_all = True
    found = []
    say('\n[0] INTEGRITY')
    for name, tag in TAGS.items():
        for b in SETS:
            d = os.path.join(RES, tag, 'logged')
            op, rp = os.path.join(d, f'{b}_greedy.csv'), os.path.join(d, f'{b}_greedy_rerun4096.csv')
            if not os.path.exists(op):
                say(f'  {name:9} {b:14} original greedy file missing'); ok_all = False; continue
            orig = rd(op); trunc = [r for r in orig if r['truncated'] == 'True']
            if not trunc:
                say(f'  {name:9} {b:14} no truncated greedy generation, nothing to rerun'); continue
            if not os.path.exists(rp):
                say(f'  {name:9} {b:14} rerun file not provided ({len(trunc)} truncated questions)'); continue
            new = rd(rp); checks = []
            ids_o = [r['id'] for r in trunc]; ids_n = [r['id'] for r in new]
            checks.append(('rerun covers exactly the truncated questions, once each', sorted(ids_o) == sorted(ids_n) and len(set(ids_n)) == len(ids_n)))
            checks.append(('mode greedy, seed 0, sample 0', all(r['mode'] == 'greedy' and r['seed'] == '0' and r['sample'] == '0' for r in new)))
            checks.append(('max_new_tokens 4096 in every row', all(r['max_new_tokens'] == str(CAP_NEW) for r in new)))
            po = {r['id']: r['prompt'] for r in orig}
            checks.append(('same prompt as the original run', all(r['prompt'] == po[r['id']] for r in new)))
            checks.append(('original rows really were capped at 2048', all(r['max_new_tokens'] == str(CAP_OLD) for r in trunc)))
            checks.append(('stored correctness == recomputed from the answer key', all((r['is_correct'] == 'True') == recompute_correct(b, r) for r in new)))
            checks.append(('tokens_used == 4096 exactly when truncated', all((r['tokens_used'] == str(CAP_NEW)) == (r['truncated'] == 'True') for r in new)))
            bad = [w for w, ok in checks if not ok]; ok_all &= not bad
            say(f'  {name:9} {b:14} {len(new):3d} rows  {"PASS" if not bad else "FAIL: " + "; ".join(bad)}')
            found.append((name, tag, b, orig, trunc, new, d))
    say('  ALL CHECKS PASSED' if ok_all else '  SOME CHECKS FAILED, STOP AND LOOK')
    if not found:
        say('\nNo rerun files found.'); finish(); return 1

    say('\n[1] OUTCOME (rerun rows only)')
    say(f'    {"model":9} {"set":14} {"rerun":>5} {"finished":>8} {"no answer at 4096":>17} {"correct of finished":>20} {"median tokens of finished":>26}')
    R = {}
    for name, tag, b, orig, trunc, new, d in found:
        fin = [r for r in new if r['got_final_answer'] == 'True']; cor = [r for r in fin if r['is_correct'] == 'True']
        med = float(np.median([int(r['tokens_used']) for r in fin])) if fin else float('nan')
        say(f'    {name:9} {b:14} {len(new):5d} {len(fin):8d} {len(new) - len(fin):17d} {len(cor):>14d} of {len(fin):<3d} {med:26.0f}')
        TABLE.append(dict(table='outcome', model=name, set=b, rerun=len(new), finished=len(fin), no_answer=len(new) - len(fin), correct_of_finished=len(cor), median_tokens_finished=med))

    say('\n[2] REPRODUCTION: does the rerun repeat the original generation for its first 2048 tokens?')
    say('    Direct comparison of token ids when the original token file is available; otherwise the mean log-probability and mean entropy of the')
    say('    first 2048 rerun tokens are compared with the values stored for the original run (identical generations give identical values).')
    say(f'    {"model":9} {"set":14} {"method":14} {"identical":>9} {"different":>9}   details')
    for name, tag, b, orig, trunc, new, d in found:
        T = tok_file(os.path.join(d, f'{b}_greedy_rerun4096.tokens.jsonl.gz'))
        if T is None:
            say(f'    {name:9} {b:14} rerun token file not provided, reproduction not checked'); R[(name, b)] = None; continue
        O = tok_file(os.path.join(d, f'{b}_greedy.tokens.jsonl.gz')); om = {r['id']: r for r in orig}
        same = {}; det = []
        for r in new:
            i = r['id']; t = T[i]
            if O is not None and i in O:
                a, c = O[i]['tokens'], t['tokens']; n = min(len(a), len(c))
                dpos = next((j for j in range(n) if a[j] != c[j]), None)
                same[i] = dpos is None
                if dpos is not None:
                    det.append(f'{i}: first different token at position {dpos} (token probability {np.exp(O[i]["logp"][dpos]):.4f} original, {np.exp(t["logp"][dpos]):.4f} rerun)')
            else:
                lp = t['logp'][:CAP_OLD]; en = t['entropy'][:CAP_OLD]
                dl = abs(sum(lp) / len(lp) - float(om[i]['seq_mean_logprob'])); de = abs(sum(en) / len(en) - float(om[i]['mean_entropy']))
                same[i] = dl <= 1e-3 and de <= 1e-3
                if not same[i]:
                    det.append(f'{i}: mean log-prob differs by {dl:.4f}, mean entropy by {de:.4f}')
        R[(name, b)] = same
        ns = sum(same.values()); meth = 'token ids' if (O is not None and all(r['id'] in O for r in new)) else 'logprob+entropy'
        say(f'    {name:9} {b:14} {meth:14} {ns:9d} {len(same) - ns:9d}   ' + ('; '.join(det[:3]) + (' ...' if len(det) > 3 else '') if det else 'all rerun generations repeat the original'))
        TABLE.append(dict(table='reproduction', model=name, set=b, method=meth, identical=ns, different=len(same) - ns))

    say('\n[3] SENSITIVITY: greedy accuracy with the rerun results substituted for the truncated rows (a missing answer counts as wrong)')
    say(f'    {"model":9} {"set":14} {"n":>4} {"original":>9} {"substituted":>12} {"change":>7} {"questions now right":>20} {"only reproduced reruns":>23}')
    for name, tag, b, orig, trunc, new, d in found:
        n = len(orig); base = sum(r['is_correct'] == 'True' for r in orig)
        newm = {r['id']: r for r in new}; same = R.get((name, b))
        gain = sum(1 for r in trunc if newm[r['id']]['is_correct'] == 'True' and r['is_correct'] != 'True')
        lost = sum(1 for r in trunc if newm[r['id']]['is_correct'] != 'True' and r['is_correct'] == 'True')
        sub = base + gain - lost
        if same is None:
            rep_txt = 'n/a'; rep = float('nan')
        else:
            g2 = sum(1 for r in trunc if same[r['id']] and newm[r['id']]['is_correct'] == 'True' and r['is_correct'] != 'True')
            rep = (base + g2) / n; rep_txt = f'{rep:.3f}'
        say(f'    {name:9} {b:14} {n:4d} {base / n:9.3f} {sub / n:12.3f} {(sub - base) / n:+7.3f} {gain:>20d} {rep_txt:>23}' + (f'   (right before, wrong now: {lost})' if lost else ''))
        TABLE.append(dict(table='sensitivity', model=name, set=b, n=n, acc_original=base / n, acc_substituted=sub / n, now_right=gain, right_before_wrong_now=lost, acc_reproduced_only=rep))

    say(f'\n[4] REPETITION in the rerun rows that still have no answer: share of distinct {WIN}-token windows between token {CAP_OLD} and {CAP_NEW} (1.0 = no repeats)')
    say(f'    {"model":9} {"set":14} {"rows":>5} {"median distinct share":>22} {"rows below %.1f" % REP_CUT:>15}   (the first 2048 tokens of the same rows, median)')
    for name, tag, b, orig, trunc, new, d in found:
        T = tok_file(os.path.join(d, f'{b}_greedy_rerun4096.tokens.jsonl.gz'))
        if T is None:
            continue
        rows = [r for r in new if r['got_final_answer'] != 'True']
        if not rows:
            say(f'    {name:9} {b:14} {0:5d}'); continue
        late = [distinct_ratio(T[r['id']]['tokens'][CAP_OLD:CAP_NEW]) for r in rows]; early = [distinct_ratio(T[r['id']]['tokens'][:CAP_OLD]) for r in rows]
        say(f'    {name:9} {b:14} {len(rows):5d} {np.median(late):22.3f} {sum(x < REP_CUT for x in late):>9d} of {len(rows):<3d}   ({np.median(early):.3f})')
        TABLE.append(dict(table='repetition', model=name, set=b, rows=len(rows), median_distinct_late=float(np.median(late)), below_cut=sum(x < REP_CUT for x in late), median_distinct_early=float(np.median(early))))
    finish()
    return 0 if ok_all else 1


def finish():
    say('\nDONE')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'rerun4096_v1.0.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'rerun4096_tables_v1.0.csv'), index=False)


if __name__ == '__main__':
    sys.exit(main())
