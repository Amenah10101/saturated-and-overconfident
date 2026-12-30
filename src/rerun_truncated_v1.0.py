"""
rerun_truncated_v1.0.py -- rerun, with a 4096-token limit, the GREEDY generations that hit the 2048-token cap.

What it does
  For one model and one benchmark it reads the original greedy file (results/<model>/logged/<benchmark>_greedy.csv),
  collects the questions whose row has truncated == True, and runs only those questions again in greedy mode with
  max_new_tokens = 4096. It reuses the original runners (run_logged_v1.1.py, run_logged_qa_v1.1.py, run_logged_arc_v1.0.py),
  so the prompt, the answer extraction and every logged signal are exactly the ones of the original run.
  Output (new files, the originals are never touched):
      results/<model>/logged/<benchmark>_greedy_rerun4096.csv   (+ .tokens.jsonl.gz)
  The run is resumable: start it again after a stop and it continues.

How the result is used (fixed in advance, see PREREGISTRATION_v1.3.md)
  The 2048-token results stay the primary numbers. The 4096 results are a labelled sensitivity analysis.
  Only greedy generations are rerun: sampled generations cannot be reproduced one by one.

Usage (run from src/)
    py rerun_truncated_v1.0.py --selftest
    py rerun_truncated_v1.0.py --status
    py rerun_truncated_v1.0.py deepseek triviaqa          benchmarks: gsm8k-main, gsm8k-heldout, triviaqa, arc
"""
import os, sys, csv, argparse, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHES = ('gsm8k-main', 'gsm8k-heldout', 'triviaqa', 'arc')
MODELS = ('qwen', 'llama', 'deepseek')
NEW_LIMIT = 4096
TAG = 'rerun4096'


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def runners():
    rl = _load('rl_rt', 'run_logged_v1.1.py')
    qa = _load('qa_rt', 'run_logged_qa_v1.1.py')
    arc = _load('arc_rt', 'run_logged_arc_v1.0.py')
    return rl, qa, arc


def logged_dir(rl, model):
    return os.path.join(rl.RESULTS, rl.MODELS[model]['tag'], 'logged')


def orig_csv(rl, model, bench):
    return os.path.join(logged_dir(rl, model), f'{bench}_greedy.csv')


def rerun_csv(rl, model, bench):
    return os.path.join(logged_dir(rl, model), f'{bench}_greedy_{TAG}.csv')


def truncated_ids(path):
    """ids (in file order) of the greedy rows that hit the cap; checks the cap really was 2048"""
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    ids = []
    for r in rows:
        if r['truncated'] == 'True':
            if int(r['max_new_tokens']) != 2048:
                sys.exit(f'{path}: row {r["id"]} has max_new_tokens {r["max_new_tokens"]}, expected 2048. Stop and look.')
            ids.append(r['id'])
    return ids, len(rows)


def count_rows(path):
    if not os.path.exists(path):
        return None
    with open(path, newline='', encoding='utf-8') as f:
        return sum(1 for _ in csv.DictReader(f))


def status():
    rl, _, _ = runners()
    print(f'{"model":9} {"benchmark":14} {"truncated in original":>22} {"rerun rows":>11}  status')
    pending = 0; total = 0
    for m in MODELS:
        for b in BENCHES:
            p = orig_csv(rl, m, b)
            if not os.path.exists(p):
                print(f'{m:9} {b:14} {"original file missing":>22}'); pending += 1; continue
            ids, n = truncated_ids(p); got = count_rows(rerun_csv(rl, m, b)); total += len(ids)
            if not ids:
                st = 'nothing to rerun'
            elif got is None:
                st = 'MISSING'; pending += 1
            elif got == len(ids):
                st = 'DONE'
            else:
                st = 'PARTIAL' if got < len(ids) else 'BAD (more rows than expected)'; pending += 1
            print(f'{m:9} {b:14} {len(ids):>12d} of {n:<5d} {("-" if got is None else got):>11}  {st}')
    print(f'\ntruncated greedy generations in all original files: {total}')
    print('Everything is finished.' if pending == 0 else f'{pending} entries not finished.')


def run_one(model, bench, rl=None, qa=None, arc=None):
    if rl is None:
        rl, qa, arc = runners()
    ids, n = truncated_ids(orig_csv(rl, model, bench))
    if not ids:
        print(f'{model} {bench}: no truncated greedy generation in {n} rows, nothing to rerun.')
        return 0
    print(f'{model} {bench}: rerunning {len(ids)} of {n} questions with max_new_tokens {NEW_LIMIT}: {", ".join(ids)}')
    keep = set(ids)
    args = argparse.Namespace(model=model, benchmark=bench, mode='greedy', seeds='0', n=5, top_k=0, limit=0, prompt='original',
                              temperature=0.7, top_p=1.0, max_new_tokens=NEW_LIMIT, tag=TAG)
    if bench.startswith('gsm8k'):
        full = rl.load_benchmark
        rl.load_benchmark = lambda name: [b for b in full(name) if b['id'] in keep]
        mod = rl
    elif bench == 'triviaqa':
        full = qa.load_benchmark
        qa.load_benchmark = lambda: [b for b in full() if b['id'] in keep]
        mod = qa
    else:
        full = arc.load_benchmark
        arc.load_benchmark = lambda: [b for b in full() if b['id'] in keep]
        mod = arc
    sub = mod.load_benchmark(bench) if mod is rl else mod.load_benchmark()
    if {b['id'] for b in sub} != keep:
        sys.exit('The benchmark file does not contain every truncated question id. Stop and look.')
    mod.run(args)
    return len(ids)


def selftest():
    import tempfile, shutil
    ok = True
    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and cond
    rl, qa, arc = runners()
    tmp = tempfile.mkdtemp()
    old_results = rl.RESULTS
    try:
        rl.RESULTS = tmp
        # fake original greedy files built on real benchmark ids: 2 of the first 5 questions truncated, rest not
        cols = ['id', 'difficulty', 'mode', 'seed', 'sample', 'prompt', 'max_new_tokens', 'tokens_used', 'truncated']
        sources = {'gsm8k-main': rl.load_benchmark('gsm8k-main'), 'gsm8k-heldout': rl.load_benchmark('gsm8k-heldout'),
                   'triviaqa': qa.load_benchmark(), 'arc': arc.load_benchmark()}
        for bench, items in sources.items():
            d = logged_dir(rl, 'qwen'); os.makedirs(d, exist_ok=True)
            with open(orig_csv(rl, 'qwen', bench), 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
                for i, it in enumerate(items[:5]):
                    w.writerow(dict(id=it['id'], difficulty='x', mode='greedy', seed=0, sample=0, prompt='original', max_new_tokens=2048,
                                    tokens_used=2048 if i in (1, 3) else 300, truncated=i in (1, 3)))
            want = [items[1]['id'], items[3]['id']]
            check(f'{bench}: truncated ids read from the original file', truncated_ids(orig_csv(rl, 'qwen', bench))[0] == want)
            captured = {}
            target = rl if bench.startswith('gsm8k') else (qa if bench == 'triviaqa' else arc)
            real_run = target.run
            def fake_run(args, target=target, bench=bench, captured=captured):
                b = target.load_benchmark(bench) if target is rl else target.load_benchmark()
                captured['args'] = args; captured['ids'] = [x['id'] for x in b]
            target.run = fake_run
            full_loader = target.load_benchmark
            run_one('qwen', bench, rl, qa, arc)
            target.run = real_run; target.load_benchmark = full_loader
            a = captured['args']
            check(f'{bench}: only the truncated questions are passed to the runner, in benchmark order', captured['ids'] == want)
            check(f'{bench}: greedy, max_new_tokens {NEW_LIMIT}, tag {TAG}, seed 0, original prompt',
                  a.mode == 'greedy' and a.max_new_tokens == NEW_LIMIT and a.tag == TAG and a.seeds == '0' and a.prompt == 'original')
        # nothing truncated -> no run
        d = logged_dir(rl, 'llama'); os.makedirs(d, exist_ok=True)
        with open(orig_csv(rl, 'llama', 'arc'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            w.writerow(dict(id='arc_1', difficulty='na', mode='greedy', seed=0, sample=0, prompt='arc-boxed', max_new_tokens=2048, tokens_used=200, truncated=False))
        check('nothing truncated: returns 0 and starts no run', run_one('llama', 'arc', rl, qa, arc) == 0)
        # output names
        check('output file name', os.path.basename(rerun_csv(rl, 'qwen', 'gsm8k-main')) == 'gsm8k-main_greedy_rerun4096.csv')
        # the runners' own out_names must produce exactly that name for the tag
        c1, _ = rl.out_names(rl.MODELS['qwen'], 'gsm8k-main', 'greedy', 'original', TAG)
        c2, _ = qa.out_names(rl.MODELS['qwen'], 'greedy', TAG)
        c3, _ = arc.out_names(rl.MODELS['qwen'], 'greedy', TAG)
        # (qa and arc import their own copy of run_logged_v1.1, whose RESULTS is not the temporary folder, so compare the last three path parts)
        tail = lambda p: os.path.normpath(p).split(os.sep)[-3:]
        check('runner output names equal the names this script expects (model folder, logged, file name)',
              tail(c1) == tail(rerun_csv(rl, 'qwen', 'gsm8k-main')) and tail(c2) == tail(rerun_csv(rl, 'qwen', 'triviaqa')) and tail(c3) == tail(rerun_csv(rl, 'qwen', 'arc')))
        # a cap other than 2048 in the original is refused
        bad = orig_csv(rl, 'qwen', 'arc')
        with open(bad, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            w.writerow(dict(id='arc_1', difficulty='na', mode='greedy', seed=0, sample=0, prompt='arc-boxed', max_new_tokens=1024, tokens_used=1024, truncated=True))
        try:
            truncated_ids(bad); refused = False
        except SystemExit:
            refused = True
        check('a truncated row whose cap was not 2048 is refused', refused)
    finally:
        rl.RESULTS = old_results; shutil.rmtree(tmp, ignore_errors=True)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    if '--status' in sys.argv:
        status(); sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=MODELS); ap.add_argument('benchmark', choices=BENCHES)
    a = ap.parse_args()
    run_one(a.model, a.benchmark)
