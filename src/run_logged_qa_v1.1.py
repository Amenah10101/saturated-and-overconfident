"""
run_logged_qa_v1.1.py -- Phase 2 runner for short-answer factual questions (TriviaQA, no context passage).

It reuses run_logged_v1.1.py (same generation code, same per-token statistics, same decoding flags) and changes only three things:
  * the prompt: every model gets the same instruction and must write the final answer as \\boxed{short answer}
  * the answer: the content of the last \\boxed{...}; if there is none, the last non-empty line of the text after </think> (DeepSeek) or of the whole reply
  * correctness and agreement: SQuAD/TriviaQA normalisation (lower case, no punctuation, no articles a/an/the, single spaces).
    An answer is correct if its normalised text equals the normalised text of any accepted alias. Two answers agree if their normalised texts are equal.
    The column answer_value holds the normalised text.

Usage (run from src/, next to run_logged_v1.1.py and benchmark_triviaqa.py):
    py run_logged_qa_v1.1.py --selftest
    py run_logged_qa_v1.1.py qwen triviaqa greedy --limit 5
    py run_logged_qa_v1.1.py qwen triviaqa greedy
    py run_logged_qa_v1.1.py qwen triviaqa sample --seeds 0 --top_p 0.9 --top_k 40
Options are those of run_logged_v1.1.py. Output goes to ../results/<model-tag>/logged/triviaqa_<mode>[_<tag>].csv (+ .tokens.jsonl.gz).
"""
import os, re, sys, csv, gzip, json, math, string, argparse, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('rl', os.path.join(HERE, 'run_logged_v1.1.py'))
rl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rl)

PROMPT = ("{question}\n\nAnswer the question. Think briefly if you need to, then write the final answer "
          "as a short phrase inside \\boxed{{}}, for example \\boxed{{Paris}}.")
MAX_ANSWER_CHARS = 100


def build_prompt(question):
    return PROMPT.format(question=question)


def normalize(s):
    if s is None:
        return None
    s = s.lower()
    s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ' '.join(s.split())
    return s or None


def is_correct(answer, aliases):
    n = normalize(answer)
    return n is not None and n in {normalize(a) for a in aliases}


BOXED_PREFIX = re.compile(r'^\s*(?:\\?boxed\s*[{>:]?\s*|answer\s*(?:is)?\s*:\s*)', re.I)


def _tidy(text, s, e):
    """shrink the span (s, e): drop a leading boxed/answer prefix, a trailing closing brace, full stop and spaces"""
    seg = text[s:e]
    while True:
        m = BOXED_PREFIX.match(seg)
        if not m or m.end() == 0:
            break
        s += m.end(); seg = text[s:e]
    seg = text[s:e]; stripped = seg.rstrip(' \t}.')
    e -= len(seg) - len(stripped); seg = text[s:e]; s += len(seg) - len(seg.lstrip())
    return (s, e) if e > s else None


def find_span(text, truncated, family):
    """span of the final answer: last \\boxed{...} (nested braces allowed; the backslash may be missing), else the last non-empty line, tidied"""
    last = None
    for m in re.finditer(r'\\?boxed\{', text):
        depth = 1; i = m.end()
        while i < len(text) and depth:
            depth += (text[i] == '{') - (text[i] == '}'); i += 1
        if depth == 0:
            last = (m.end(), i - 1)
    if last and text[last[0]:last[1]].strip():
        return last, 'boxed'
    if truncated:
        return None, 'truncated-no-answer'
    body_start = 0
    if family == 'deepseek':
        k = text.find('</think>')
        if k != -1:
            body_start = k + len('</think>')
    lines = [(m.start(), m.end()) for m in re.finditer(r'[^\n]+', text[body_start:]) if m.group().strip()]
    if not lines:
        return None, 'no-answer-line'
    s, e = lines[-1]; sp = _tidy(text, s + body_start, e + body_start)
    if sp is None:
        return None, 'no-answer-line'
    if sp[1] - sp[0] > MAX_ANSWER_CHARS:
        return None, 'last-line-too-long'
    return sp, 'last-line'


rl.find_span = find_span      # signals_from_tokens looks this name up in its own module


def load_benchmark():
    path = os.path.join(HERE, 'benchmark_triviaqa.py')
    if not os.path.exists(path):
        sys.exit('benchmark_triviaqa.py not found in src/. Run build_triviaqa_v1.0.py first.')
    spec = importlib.util.spec_from_file_location('bmq', path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.BENCHMARK


def out_names(cfg, mode, tag):
    d = os.path.join(rl.RESULTS, cfg['tag'], 'logged'); os.makedirs(d, exist_ok=True)
    base = f'triviaqa_{mode}' + (f'_{tag}' if tag else '')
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
        enc = tokenizer.apply_chat_template([{'role': 'user', 'content': build_prompt(item['question'])}], add_generation_prompt=True,
                                            return_tensors='pt', return_dict=True)
        ids = enc['input_ids'].to(device)
        for seed in seeds:
            if (item['id'], str(seed)) in done:
                continue
            results = rl.generate_with_stats(model, ids, args.max_new_tokens, args.mode, seed, args.temperature, args.top_p, args.top_k, args.n)
            rows = []; tok_lines = []
            for k, (gen, logp, ent) in enumerate(results):
                pieces = [tokenizer.decode([t], skip_special_tokens=True) for t in gen]   # end-of-reply marker becomes '' (it stays in the per-token lists)
                s = rl.signals_from_tokens(pieces, [math.exp(x) for x in logp], logp, ent, len(gen) >= args.max_new_tokens, cfg['family'])
                correct = is_correct(s['answer_text'], item['answer']) if s['got'] else False
                rows.append({'id': item['id'], 'difficulty': item['difficulty'], 'mode': args.mode, 'seed': seed, 'sample': k, 'prompt': 'qa-boxed',
                             'max_new_tokens': args.max_new_tokens, 'tokens_used': s['tokens_used'], 'truncated': s['truncated'], 'got_final_answer': s['got'],
                             'method': s['method'], 'model_answer': s['answer_text'], 'answer_value': normalize(s['answer_text']) if s['got'] else None,
                             'correct_answer': item['answer'][0], 'is_correct': correct, 'conf_mean': s['conf_mean'], 'conf_min': s['conf_min'],
                             'conf_first': s['conf_first'], 'conf_digits': s['conf_digits'], 'span_tokens': s['span_tokens'],
                             'seq_mean_logprob': s['seq_mean_logprob'], 'mean_entropy': s['mean_entropy'],
                             'entropy_first_answer': s['entropy_first_answer'], 'entropy_span_mean': s['entropy_span_mean']})
                tok_lines.append(json.dumps({'id': item['id'], 'seed': seed, 'sample': k, 'tokens': gen, 'logp': [round(x, 6) for x in logp],
                                             'entropy': [round(x, 6) for x in ent], 'text': s['text']}))
                print(f"[{i + 1:3}/{len(bench)}] {item['id']:10} seed={seed} sample={k} tokens={s['tokens_used']:5} got={s['got']!s:5} "
                      f"ans={str(s['answer_text'])[:30]:30} correct={correct!s:5} conf={s['conf_mean']}")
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
    check("normalize: 'The Eiffel Tower!' == 'eiffel tower'", normalize('The Eiffel Tower!') == normalize('eiffel tower') == 'eiffel tower')
    check("normalize: articles and punctuation only -> None", normalize('the.') is None)
    check("is_correct matches any alias", is_correct('Mount Everest', ['Everest', 'Mount Everest']) and not is_correct('K2', ['Everest']))
    check("is_correct: empty answer is wrong", not is_correct('', ['x']) and not is_correct(None, ['x']))
    t = 'It is Paris. \\boxed{Paris}'; sp, m = find_span(t, False, 'other'); check('boxed span', m == 'boxed' and t[sp[0]:sp[1]] == 'Paris')
    t = '\\boxed{\\text{Mt. Fuji}} done'; sp, m = find_span(t, False, 'other'); check('nested braces in boxed', t[sp[0]:sp[1]] == '\\text{Mt. Fuji}')
    t = 'first \\boxed{A} then \\boxed{B}'; sp, m = find_span(t, False, 'other'); check('last boxed wins', t[sp[0]:sp[1]] == 'B')
    t = 'thinking...\n</think>\n\nThe answer is Paris  \n'; sp, m = find_span(t, False, 'deepseek'); check('deepseek: last line after </think>', m == 'last-line' and t[sp[0]:sp[1]] == 'The answer is Paris')
    sp, m = find_span('very long', True, 'other'); check('truncated without boxed gives no answer', sp is None and m == 'truncated-no-answer')
    sp, m = find_span('x ' * 200, False, 'other'); check('a very long last line is not taken as an answer', sp is None)
    for raw, want in (('\\boxed Sesame Street', 'Sesame Street'), ('boxed{lie detector}', 'lie detector'), ('\\boxed\tWilliam III', 'William III'),
                      ('\\boxed>Lavoisier', 'Lavoisier'), ('Answer: Paris.', 'Paris'), ('baseball', 'baseball')):
        sp, m = find_span(raw, False, 'other'); check(f'tolerant extraction of {raw!r} -> {want!r}', sp is not None and raw[sp[0]:sp[1]] == want)
    check("'Lavoisier' matches the alias 'LAVOISIER' after cleaning", is_correct('Lavoisier', ['LAVOISIER']))
    check("'lie detector' matches the alias 'Lie detector'", is_correct('lie detector', ['Lie detector']))
    pieces = ['The ', 'answer ', 'is ', '\\boxed{', 'Pa', 'ris', '}']; probs = [.9, .9, .9, .9, .8, .6, .99]
    s = rl.signals_from_tokens(pieces, probs, [math.log(p) for p in probs], [1] * 7, False, 'other')
    check('signals_from_tokens uses the QA span rule', s['answer_text'] == 'Paris' and s['method'] == 'boxed' and abs(s['conf_min'] - 0.6) < 1e-9)
    check('prompt contains the question and the boxed instruction', build_prompt('Who?').startswith('Who?') and '\\boxed{' in build_prompt('Who?'))
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=list(rl.MODELS)); ap.add_argument('benchmark', choices=['triviaqa']); ap.add_argument('mode', choices=['greedy', 'sample'])
    ap.add_argument('--seeds', default='0'); ap.add_argument('--n', type=int, default=5); ap.add_argument('--top_k', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--temperature', type=float, default=0.7); ap.add_argument('--top_p', type=float, default=1.0)
    ap.add_argument('--max_new_tokens', type=int, default=2048); ap.add_argument('--tag', default='')
    run(ap.parse_args())
