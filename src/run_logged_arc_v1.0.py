"""
run_logged_arc_v1.0.py -- Phase 2 runner for ARC-Challenge (4-option multiple choice science questions).

It reuses run_logged_v1.1.py (same generation code, same per-token statistics, same decoding flags) and changes only:
  * the prompt: the question, the four options, and an instruction to think if needed and give the final answer as \\boxed{letter}
  * the answer: the letter inside the last \\boxed{...}; if there is no boxed answer, the last phrase of the form "answer is B" / "Answer: B"
  * correctness and agreement: the letter equals the correct letter; two answers agree if they are the same letter.
    The probability signals (conf_mean etc.) are taken over the letter token only (the span is the letter itself).
    The column answer_value holds the letter. A reply with no readable letter counts as no answer.

Usage (run from src/, next to run_logged_v1.1.py and benchmark_arc.py):
    py run_logged_arc_v1.0.py --selftest
    py run_logged_arc_v1.0.py qwen arc greedy --limit 5
    py run_logged_arc_v1.0.py qwen arc greedy
    py run_logged_arc_v1.0.py qwen arc sample --seeds 0 --top_p 0.9 --top_k 40
Output goes to ../results/<model-tag>/logged/arc_<mode>[_<tag>].csv (+ .tokens.jsonl.gz). Resumable.
"""
import os, re, sys, csv, gzip, json, math, argparse, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('rl', os.path.join(HERE, 'run_logged_v1.1.py'))
rl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rl)

LETTERS = 'ABCD'
PROMPT = ("{question}\n\n{options}\n\nChoose the correct option. Think step by step if you need to, then write the final answer "
          "as the letter of the option inside \\boxed{{}}, for example \\boxed{{B}}.")


def build_prompt(item):
    options = '\n'.join(f'{LETTERS[i]}. {t}' for i, t in enumerate(item['choices']))
    return PROMPT.format(question=item['question'], options=options)


BOXED_LETTER = re.compile(r'^(\s*(?:\\text\{|\\textbf\{|\\mathrm\{)?\s*\(?\s*)([A-D])(?![A-Za-z0-9])(?!\s+[a-z])')
PHRASE = re.compile(r'(?i:answer|option|choice)\s*(?:is|:)?\s*[:*\s]*\(?\s*([A-D])(?![A-Za-z0-9])(?!\s+[a-z])')


def find_span(text, truncated, family):
    """span (start, end) of the single answer letter, and the method.
    1. the last \\boxed{...} (nested braces allowed, backslash may be missing): its content must start with a letter A-D
       (forms like B, (B), B. text, \\text{B} are accepted); if it does not, there is no answer ('boxed-not-a-letter').
    2. else (only if the reply was not cut off): the last phrase like 'answer is B' / 'Answer: B' after </think> (DeepSeek) or in the whole reply."""
    last = None
    for m in re.finditer(r'\\?boxed\{', text):
        depth = 1; i = m.end()
        while i < len(text) and depth:
            depth += (text[i] == '{') - (text[i] == '}'); i += 1
        if depth == 0:
            last = (m.end(), i - 1)
    if last is not None:
        mm = BOXED_LETTER.match(text[last[0]:last[1]])
        if mm:
            s = last[0] + mm.end(1)
            return (s, s + 1), 'boxed'
        return None, 'boxed-not-a-letter'
    if truncated:
        return None, 'truncated-no-answer'
    start = 0
    if family == 'deepseek':
        k = text.find('</think>')
        if k != -1:
            start = k + len('</think>')
    ms = list(PHRASE.finditer(text, start))
    if ms:
        return (ms[-1].start(1), ms[-1].end(1)), 'answer-phrase'
    return None, 'no-letter'


rl.find_span = find_span      # signals_from_tokens looks this name up in its own module


def is_correct(letter, answer):
    return letter is not None and letter == answer


def load_benchmark():
    path = os.path.join(HERE, 'benchmark_arc.py')
    if not os.path.exists(path):
        sys.exit('benchmark_arc.py not found in src/. Run build_arc_v1.0.py first.')
    spec = importlib.util.spec_from_file_location('bma', path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.BENCHMARK


def out_names(cfg, mode, tag):
    d = os.path.join(rl.RESULTS, cfg['tag'], 'logged'); os.makedirs(d, exist_ok=True)
    base = f'arc_{mode}' + (f'_{tag}' if tag else '')
    return os.path.join(d, base + '.csv'), os.path.join(d, base + '.tokens.jsonl.gz')


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = rl.MODELS[args.model]; bench = load_benchmark()
    if args.limit:
        bench = bench[:args.limit]
    seeds = [0] if args.mode == 'greedy' else [int(x) for x in args.seeds.split(',')]
    csv_path, tok_path = out_names(cfg, args.mode, args.tag)
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline='', encoding='utf-8') as f:
            done = {(r['id'], r['seed']) for r in csv.DictReader(f)}
        print(f'Resuming: {len(done)} generations already saved in {csv_path}')
    else:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=rl.FIELDS).writeheader()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('WARNING: no GPU found, this will be very slow.')
    print(f"Loading {cfg['id']} in bf16 on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg['id'])
    model = AutoModelForCausalLM.from_pretrained(cfg['id'], dtype=torch.bfloat16).to(device).eval()
    for i, item in enumerate(bench):
        enc = tokenizer.apply_chat_template([{'role': 'user', 'content': build_prompt(item)}], add_generation_prompt=True,
                                            return_tensors='pt', return_dict=True)
        ids = enc['input_ids'].to(device)
        for seed in seeds:
            if (item['id'], str(seed)) in done:
                continue
            results = rl.generate_with_stats(model, ids, args.max_new_tokens, args.mode, seed, args.temperature, args.top_p, args.top_k, args.n)
            rows = []; tok_lines = []
            for k, (gen, logp, ent) in enumerate(results):
                pieces = [tokenizer.decode([t], skip_special_tokens=True) for t in gen]
                s = rl.signals_from_tokens(pieces, [math.exp(x) for x in logp], logp, ent, len(gen) >= args.max_new_tokens, cfg['family'])
                letter = s['answer_text'] if s['got'] else None
                correct = is_correct(letter, item['answer'])
                rows.append({'id': item['id'], 'difficulty': item['difficulty'], 'mode': args.mode, 'seed': seed, 'sample': k, 'prompt': 'arc-boxed',
                             'max_new_tokens': args.max_new_tokens, 'tokens_used': s['tokens_used'], 'truncated': s['truncated'], 'got_final_answer': s['got'],
                             'method': s['method'], 'model_answer': letter, 'answer_value': letter, 'correct_answer': item['answer'], 'is_correct': correct,
                             'conf_mean': s['conf_mean'], 'conf_min': s['conf_min'], 'conf_first': s['conf_first'], 'conf_digits': s['conf_digits'],
                             'span_tokens': s['span_tokens'], 'seq_mean_logprob': s['seq_mean_logprob'], 'mean_entropy': s['mean_entropy'],
                             'entropy_first_answer': s['entropy_first_answer'], 'entropy_span_mean': s['entropy_span_mean']})
                tok_lines.append(json.dumps({'id': item['id'], 'seed': seed, 'sample': k, 'tokens': gen, 'logp': [round(x, 6) for x in logp],
                                             'entropy': [round(x, 6) for x in ent], 'text': s['text']}))
                print(f"[{i + 1:3}/{len(bench)}] {item['id']:8} seed={seed} sample={k} tokens={s['tokens_used']:5} got={s['got']!s:5} "
                      f"ans={letter!s:4} right={item['answer']} correct={correct!s:5} conf={s['conf_mean']}")
            with gzip.open(tok_path, 'at', encoding='utf-8') as g:
                g.write('\n'.join(tok_lines) + '\n')
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=rl.FIELDS)
                for r in rows:
                    w.writerow(r)
    print(f'Finished {csv_path}')


def selftest():
    ok = True
    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and cond
    def got(text, trunc=False, fam='other'):
        sp, m = find_span(text, trunc, fam); return (text[sp[0]:sp[1]] if sp else None), m
    for raw, want in (('so \\boxed{B}', 'B'), ('\\boxed{(C)}', 'C'), ('\\boxed{D. Mitochondria}', 'D'), ('\\boxed{\\text{A}}', 'A'),
                      ('\\boxed{ B }', 'B'), ('boxed{A}', 'A'), ('\\boxed{\\textbf{C}}', 'C'), ('first \\boxed{A} then \\boxed{D}', 'D')):
        check(f'boxed form {raw!r} -> {want}', got(raw) == (want, 'boxed'))
    check('boxed with a word is not a letter', got('\\boxed{Paris}') == (None, 'boxed-not-a-letter'))
    check('boxed starting with an article A is not mistaken for a letter', got('\\boxed{A bird}') == (None, 'boxed-not-a-letter'))
    check('boxed content with a lowercase letter is rejected', got('\\boxed{b}') == (None, 'boxed-not-a-letter'))
    check('phrase: The answer is C.', got('Thinking.\nThe answer is C.') == ('C', 'answer-phrase'))
    check('phrase: Answer: **B**', got('Answer: **B**') == ('B', 'answer-phrase'))
    check('phrase: last phrase wins', got('answer is A ... on reflection the answer is D') == ('D', 'answer-phrase'))
    check('phrase: "answer is a ..." (lowercase) not taken', got('the answer is a bird') == (None, 'no-letter'))
    check('phrase: "answer is A bird" not taken', got('the answer is A bird') == (None, 'no-letter'))
    check('deepseek: phrase inside the thinking is ignored', got('<think>answer is A</think>\nI am not sure', False, 'deepseek') == (None, 'no-letter'))
    check('deepseek: phrase after </think> used', got('<think>x</think>\nAnswer: B', False, 'deepseek') == ('B', 'answer-phrase'))
    check('truncated without boxed gives no answer', got('answer is B', True) == (None, 'truncated-no-answer'))
    check('truncated but boxed present still counts', got('\\boxed{B}', True) == ('B', 'boxed'))
    check('is_correct', is_correct('B', 'B') and not is_correct('A', 'B') and not is_correct(None, 'B'))
    item = {'question': 'Which is hot?', 'choices': ['ice', 'fire', 'snow', 'fog']}; p = build_prompt(item)
    check('prompt lists the four options and the boxed instruction', 'A. ice' in p and 'D. fog' in p and '\\boxed{' in p and p.startswith('Which is hot?'))
    pieces = ['The ', 'answer ', 'is ', '\\boxed{', 'B', '}']; probs = [.9, .9, .9, .9, .62, .99]
    s = rl.signals_from_tokens(pieces, probs, [math.log(p) for p in probs], [1] * 6, False, 'other')
    check('signals use the letter token only', s['answer_text'] == 'B' and s['span_tokens'] == 1 and abs(s['conf_mean'] - .62) < 1e-9)
    pieces = ['\\boxed{', 'B', '.', ' fire', '}']; probs = [.9, .5, .9, .9, .9]
    s = rl.signals_from_tokens(pieces, probs, [math.log(p) for p in probs], [1] * 5, False, 'other')
    check('with "B. fire" the span is still only the letter', s['answer_text'] == 'B' and s['span_tokens'] == 1 and abs(s['conf_mean'] - .5) < 1e-9)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=list(rl.MODELS)); ap.add_argument('benchmark', choices=['arc']); ap.add_argument('mode', choices=['greedy', 'sample'])
    ap.add_argument('--seeds', default='0'); ap.add_argument('--n', type=int, default=5); ap.add_argument('--top_k', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--temperature', type=float, default=0.7); ap.add_argument('--top_p', type=float, default=1.0)
    ap.add_argument('--max_new_tokens', type=int, default=2048); ap.add_argument('--tag', default='')
    run(ap.parse_args())
