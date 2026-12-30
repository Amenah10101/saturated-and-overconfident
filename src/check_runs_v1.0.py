"""
check_runs_v1.0.py -- lists every run file the study needs and says whether it is complete.

Run from the repo's src/ folder (or anywhere):   py check_runs_v1.0.py
For every model and every planned run it counts the rows in the CSV, compares with the expected number
(questions x samples), and checks that no (question, seed, sample) appears twice. Nothing is changed.
Status: DONE (complete), PARTIAL (started, resume it by running the same command again), MISSING (file not there), BAD (duplicates or extra rows).
"""
import os, csv, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), 'results')
MODELS = {'deepseek': 'deepseek-r1-1.5b', 'qwen': 'qwen2.5-1.5b-instruct', 'llama': 'llama3.2-1b'}


def size(fname):
    p = os.path.join(HERE, fname)
    if not os.path.exists(p):
        return None
    s = importlib.util.spec_from_file_location('b', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return len(m.BENCHMARK)


N = {'gsm8k-main': size('benchmark_gsm8k.py'), 'gsm8k-heldout': size('benchmark_gsm8k_heldout.py'), 'triviaqa': size('benchmark_triviaqa.py'), 'arc': size('benchmark_arc.py')}


def plan(model):
    runs = []   # (file name, benchmark key, samples per question)
    for b in ('gsm8k-main', 'gsm8k-heldout'):
        runs += [(f'{b}_greedy.csv', b, 1), (f'{b}_sample.csv', b, 5)]
    runs += [('gsm8k-main_sample_rep10.csv', 'gsm8k-main', 5), ('gsm8k-main_sample_rep20.csv', 'gsm8k-main', 5)]
    runs += [('triviaqa_greedy.csv', 'triviaqa', 1), ('triviaqa_sample.csv', 'triviaqa', 5), ('arc_greedy.csv', 'arc', 1), ('arc_sample.csv', 'arc', 5)]
    if model == 'deepseek':
        for b in ('gsm8k-main', 'gsm8k-heldout'):
            runs += [(f'{b}_greedy_boxed.csv', b, 1), (f'{b}_sample_boxed.csv', b, 5)]
    return runs


def main():
    todo = []
    print(f'{"model":9} {"file":34} {"rows":>6} {"expected":>8}  status')
    for model, tag in MODELS.items():
        for fname, b, per in plan(model):
            path = os.path.join(RES, tag, 'logged', fname); exp = N[b] * per if N[b] else None
            if not os.path.exists(path):
                status, rows = 'MISSING', 0
            else:
                with open(path, newline='', encoding='utf-8') as f:
                    rs = list(csv.DictReader(f))
                rows = len(rs); keys = {(r['id'], r['seed'], r['sample']) for r in rs}
                status = 'BAD' if len(keys) != rows or (exp and rows > exp) else ('DONE' if exp and rows == exp else 'PARTIAL')
                if rows == 0:
                    status = 'MISSING'
            if exp is None:
                status = 'NEEDS benchmark file'
            print(f'{model:9} {fname:34} {rows:6d} {str(exp):>8}  {status}')
            if status != 'DONE':
                todo.append((model, fname, status))
    print(f'\n{len(todo)} files not finished.' if todo else '\nEverything is finished.')


if __name__ == '__main__':
    main()
