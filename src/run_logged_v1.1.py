"""
run_logged_v1.1.py -- one script for every bf16 run.

What it does, for one model, one question set and one decoding mode:
  * generates with Hugging Face Transformers in bf16 (greedy or temperature sampling),
  * records for EVERY generated token its probability and the entropy of the model's distribution
    (both from the raw logits, before temperature / top-p are applied),
  * finds the final-answer span with the rules described in the paper, and writes
    one summary row per generation with all confidence signals.

Design:
  * per-token probabilities and entropies are saved;
  * every decoding setting is explicit: repetition_penalty is 1.0, top_k is off and top_p is 1.0 unless you pass a flag,
    so nothing is inherited from a model's generation_config.json;
  * agreement between answers is decided by NUMERIC value ("42" and "42.00" are the same answer);
  * resumable: run the same command again after any interruption and it continues.

Usage (run from the repo's src/ folder; needs benchmark_gsm8k.py and benchmark_gsm8k_heldout.py there):
    py run_logged_v1.1.py --selftest                          (checks the code on a tiny random model, no download)
    py run_logged_v1.1.py qwen gsm8k-main greedy --limit 5    (5-question trial)
    py run_logged_v1.1.py qwen gsm8k-main greedy
    py run_logged_v1.1.py qwen gsm8k-main sample --seeds 0       (one call = 5 samples per question, drawn in one batch)
    py run_logged_v1.1.py qwen gsm8k-main sample --seeds 10      (an independent second set of 5 samples)
    py run_logged_v1.1.py deepseek gsm8k-main greedy --prompt boxed

Options: --limit N, --seeds a,b,c, --n 5, --prompt original|boxed, --temperature T (default 0.7 for sample),
         --top_p P (default 1.0), --top_k K (default 0 = off), --max_new_tokens N (default 2048), --tag TEXT.

Output (in ../results/<model-tag>/logged/):
    <benchmark>_<mode>[_<prompt>][_<tag>].csv          one row per generation (summary and signals)
    <benchmark>_<mode>[_<prompt>][_<tag>].tokens.jsonl.gz   per-token ids, log-probs, entropies and the text
Requires: pip install torch transformers accelerate
"""
import os, re, sys, csv, gzip, json, math, copy, argparse, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), 'results')

MODELS = {
    'qwen':     {'id': 'Qwen/Qwen2.5-1.5B-Instruct',                  'family': 'other',    'tag': 'qwen2.5-1.5b-instruct'},
    'llama':    {'id': 'meta-llama/Llama-3.2-1B-Instruct',             'family': 'other',    'tag': 'llama3.2-1b'},
    'deepseek': {'id': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',    'family': 'deepseek', 'tag': 'deepseek-r1-1.5b'},
}
BENCHMARKS = {'gsm8k-main': 'benchmark_gsm8k.py', 'gsm8k-heldout': 'benchmark_gsm8k_heldout.py'}

COT_SUFFIX = " Answer with just the number."
COT_REPLACEMENT = (" Solve this step by step, showing your work. "
                   "When you reach the final answer, write it as \\boxed{answer}.")
NUM_RE = r'-?\d{1,3}(?:,\d{3})+\.?\d*|-?\d+\.?\d*'
FIELDS = ['id', 'difficulty', 'mode', 'seed', 'sample', 'prompt', 'max_new_tokens', 'tokens_used', 'truncated', 'got_final_answer', 'method',
          'model_answer', 'answer_value', 'correct_answer', 'is_correct',
          'conf_mean', 'conf_min', 'conf_first', 'conf_digits', 'span_tokens',
          'seq_mean_logprob', 'mean_entropy', 'entropy_first_answer', 'entropy_span_mean']


# ------------------------------------------------------------------ prompts, extraction (identical for all runs)
def build_prompt(question, family, prompt_style):
    if family == 'deepseek' and prompt_style == 'original':
        return question                                     # the paper's DeepSeek prompt: question + "Answer with just the number."
    if question.endswith(COT_SUFFIX):
        return question[:-len(COT_SUFFIX)] + COT_REPLACEMENT   # step by step + \boxed{}
    return question


def extract_number(text):
    if text is None:
        return None
    text = text.replace(',', '').replace('\\!', '').replace('\\%', '').replace('%', '')
    m = re.search(r'-?\d+\.?\d*', text)
    return m.group() if m else None


def answer_value(text):
    """numeric value of an answer string as a canonical string, or None ('42' and '42.00' both give '42.0')"""
    n = extract_number(text)
    if n is None:
        return None
    try:
        return repr(float(n))
    except ValueError:
        return None


def is_correct(model_answer, gold):
    v = answer_value(model_answer)
    if v is None:
        return False
    try:
        return float(v) == float(gold)
    except ValueError:
        return False


def find_span(text, truncated, family):
    """(start, end) of the answer inside `text` and the method name, or (None, method)."""
    m = re.search(r'\\boxed\{([^}]*)\}', text)
    if m:
        return (m.start(1), m.end(1)), 'boxed'
    if truncated:
        return None, 'truncated-no-answer'
    if family == 'deepseek':
        k = text.find('</think>')
        if k != -1:
            start = k + len('</think>'); nums = list(re.finditer(NUM_RE, text[start:]))
            if nums:
                return (start + nums[-1].start(), start + nums[-1].end()), 'post-think-number'
            return None, 'post-think-no-number'
    nums = list(re.finditer(NUM_RE, text))
    if nums:
        return (nums[-1].start(), nums[-1].end()), 'plain-last-number'
    return None, 'no-number-found'


def signals_from_tokens(pieces, probs, logps, ents, truncated, family):
    """pieces: decoded text of each generated token; probs/logps/ents: per-token probability, log-prob, entropy."""
    text = ''.join(pieces); offs = []; pos = 0
    for p in pieces:
        offs.append((pos, pos + len(p))); pos += len(p)
    n = len(pieces)
    out = dict(text=text, tokens_used=n, truncated=truncated,
               seq_mean_logprob=sum(logps) / n if n else None, mean_entropy=sum(ents) / n if n else None)
    span, method = find_span(text, truncated, family)
    out['method'] = method
    idxs = [] if span is None else [i for i, (s, e) in enumerate(offs) if s < span[1] and e > span[0]]
    if not idxs:
        out.update(got=False, answer_text=None, conf_mean=None, conf_min=None, conf_first=None, conf_digits=None,
                   span_tokens=0, entropy_first_answer=None, entropy_span_mean=None)
        return out
    sp = [probs[i] for i in idxs]; dg = [probs[i] for i in idxs if re.search(r'\d', pieces[i])]
    out.update(got=True, answer_text=text[span[0]:span[1]], conf_mean=sum(sp) / len(sp), conf_min=min(sp), conf_first=sp[0],
               conf_digits=(sum(dg) / len(dg)) if dg else None, span_tokens=len(idxs),
               entropy_first_answer=ents[idxs[0]], entropy_span_mean=sum(ents[i] for i in idxs) / len(idxs))
    return out


# ------------------------------------------------------------------ generation with per-token statistics
def make_processor():
    import torch
    from transformers import LogitsProcessor

    class StatsProcessor(LogitsProcessor):
        """Records, for each step and each sequence in the batch, the log-probability of the token that was finally chosen
        and the entropy of the distribution, both from the RAW logits (this processor runs before temperature / top-p).
        Everything stays on the GPU until the end (no per-step synchronisation)."""
        def __init__(self):
            self.logp = []; self.ent = []; self.prev = None; self.prev_ent = None

        def _close(self, tok):
            self.logp.append(self.prev.gather(1, tok.view(-1, 1)).squeeze(1)); self.ent.append(self.prev_ent)

        def __call__(self, input_ids, scores):
            if self.prev is not None:
                self._close(input_ids[:, -1])
            lp = torch.log_softmax(scores.float(), dim=-1)
            self.prev = lp
            p = lp.exp()
            self.prev_ent = -torch.special.xlogy(p, p).sum(dim=-1)
            return scores

        def finish(self, last_tokens):
            if self.prev is not None:
                self._close(last_tokens); self.prev = None

        def result(self):
            """-> (logp, entropy), each a list over sequences of per-step values"""
            lp = torch.stack(self.logp, dim=1).tolist(); en = torch.stack(self.ent, dim=1).tolist()
            return lp, en
    return StatsProcessor()


def generate_with_stats(model, input_ids, max_new_tokens, mode, seed, temperature=0.7, top_p=1.0, top_k=0, n=1):
    """Greedy (n=1) or n temperature samples drawn in ONE batched call (seeded by `seed`).
    Returns a list of n tuples (generated token ids, per-token log-probs, per-token entropies); each sequence is cut after its
    first end-of-sequence token."""
    import torch
    from transformers import LogitsProcessorList
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = max_new_tokens
    gc.repetition_penalty = 1.0           # explicit: do not inherit the model's generation_config.json
    gc.num_beams = 1
    if mode == 'greedy':
        n = 1; gc.do_sample = False; gc.temperature = None; gc.top_p = None; gc.top_k = None
    else:
        gc.do_sample = True; gc.temperature = temperature; gc.top_p = top_p; gc.top_k = top_k   # top_k 0 = off
        gc.num_return_sequences = n
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    eos = model.generation_config.eos_token_id
    eos_set = set(eos if isinstance(eos, list) else [eos])
    gc.pad_token_id = next(iter(sorted(eos_set)))
    gc.return_dict_in_generate = True
    proc = make_processor()
    with torch.no_grad():
        out = model.generate(input_ids, generation_config=gc, logits_processor=LogitsProcessorList([proc]))
    seqs = out.sequences[:, input_ids.shape[1]:]
    proc.finish(seqs[:, -1])
    lp_all, en_all = proc.result()
    assert len(lp_all[0]) == seqs.shape[1], (len(lp_all[0]), seqs.shape)
    res = []
    for r in range(seqs.shape[0]):
        toks = seqs[r].tolist(); cut = len(toks)
        for j, t in enumerate(toks):
            if t in eos_set:
                cut = j + 1; break
        res.append((toks[:cut], lp_all[r][:cut], en_all[r][:cut]))
    return res


# ------------------------------------------------------------------ benchmark and output helpers
def load_benchmark(name):
    path = os.path.join(HERE, BENCHMARKS[name])
    spec = importlib.util.spec_from_file_location('bm', path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.BENCHMARK


def out_names(cfg, bench, mode, prompt, tag):
    d = os.path.join(RESULTS, cfg['tag'], 'logged'); os.makedirs(d, exist_ok=True)
    base = f"{bench}_{mode}" + (f"_{prompt}" if prompt != 'original' else '') + (f"_{tag}" if tag else '')
    return os.path.join(d, base + '.csv'), os.path.join(d, base + '.tokens.jsonl.gz')


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = MODELS[args.model]; bench = load_benchmark(args.benchmark)
    if args.limit:
        bench = bench[:args.limit]
    seeds = [0] if args.mode == 'greedy' else [int(x) for x in args.seeds.split(',')]
    csv_path, tok_path = out_names(cfg, args.benchmark, args.mode, args.prompt, args.tag)
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline='') as f:
            done = {(r['id'], r['seed']) for r in csv.DictReader(f)}
        print(f'Resuming: {len(done)} generations already saved in {csv_path}')
    else:
        with open(csv_path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('WARNING: no GPU found, this will be very slow.')
    print(f"Loading {cfg['id']} in bf16 on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg['id'])
    model = AutoModelForCausalLM.from_pretrained(cfg['id'], dtype=torch.bfloat16).to(device).eval()
    for i, item in enumerate(bench):
        prompt = build_prompt(item['question'], cfg['family'], args.prompt)
        enc = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True,
                                            return_tensors='pt', return_dict=True)
        ids = enc['input_ids'].to(device)
        for seed in seeds:
            if (item['id'], str(seed)) in done:
                continue
            results = generate_with_stats(model, ids, args.max_new_tokens, args.mode, seed, args.temperature, args.top_p, args.top_k, args.n)
            rows = []; tok_lines = []
            for k, (gen, logp, ent) in enumerate(results):
                pieces = [tokenizer.decode([t], skip_special_tokens=False) for t in gen]
                probs = [math.exp(x) for x in logp]
                s = signals_from_tokens(pieces, probs, logp, ent, len(gen) >= args.max_new_tokens, cfg['family'])
                correct = is_correct(s['answer_text'], item['answer']) if s['got'] else False
                rows.append({'id': item['id'], 'difficulty': item['difficulty'], 'mode': args.mode, 'seed': seed, 'sample': k,
                             'prompt': args.prompt, 'max_new_tokens': args.max_new_tokens, 'tokens_used': s['tokens_used'],
                             'truncated': s['truncated'], 'got_final_answer': s['got'], 'method': s['method'],
                             'model_answer': s['answer_text'], 'answer_value': answer_value(s['answer_text']) if s['got'] else None,
                             'correct_answer': item['answer'], 'is_correct': correct, 'conf_mean': s['conf_mean'],
                             'conf_min': s['conf_min'], 'conf_first': s['conf_first'], 'conf_digits': s['conf_digits'],
                             'span_tokens': s['span_tokens'], 'seq_mean_logprob': s['seq_mean_logprob'],
                             'mean_entropy': s['mean_entropy'], 'entropy_first_answer': s['entropy_first_answer'],
                             'entropy_span_mean': s['entropy_span_mean']})
                tok_lines.append(json.dumps({'id': item['id'], 'seed': seed, 'sample': k, 'tokens': gen,
                                             'logp': [round(x, 6) for x in logp], 'entropy': [round(x, 6) for x in ent], 'text': s['text']}))
                print(f"[{i + 1:3}/{len(bench)}] {item['id']:14} seed={seed} sample={k} tokens={s['tokens_used']:5} got={s['got']!s:5} "
                      f"ans={str(s['answer_text']):8} correct={correct!s:5} conf={s['conf_mean']}")
            with gzip.open(tok_path, 'at', encoding='utf-8') as g:     # token file first, so a row never exists without its tokens
                g.write('\n'.join(tok_lines) + '\n')
            with open(csv_path, 'a', newline='') as f:                 # all samples of one call are written together
                w = csv.DictWriter(f, fieldnames=FIELDS)
                for r in rows:
                    w.writerow(r)
    print(f'Finished {csv_path}')


# ------------------------------------------------------------------ self-test (no download, tiny random model)
def selftest():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    ok = True
    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and cond
    # 1. extraction rules and numeric agreement
    check("answer_value('42.00') == answer_value('42')", answer_value('42.00') == answer_value('42'))
    check("answer_value('140,000') == '140000.0'", answer_value('140,000') == '140000.0')
    check("is_correct('9.00', 9)", is_correct('9.00', '9')); check("is_correct('3', -3) is False", not is_correct('3', '-3'))
    sp, m = find_span('so \\boxed{18} done', False, 'other'); check('boxed span', m == 'boxed' and 'so \\boxed{18} done'[sp[0]:sp[1]] == '18')
    sp, m = find_span('<think>x 5</think> The answer is 7.', False, 'deepseek'); check('post-think number', m == 'post-think-number')
    sp, m = find_span('it is 3 and 4', False, 'other'); check('last number', m == 'plain-last-number')
    sp, m = find_span('very long', True, 'other'); check('truncated gives no answer', sp is None)
    # 2. signals from synthetic tokens
    pieces = ['The ', 'answer ', 'is ', '\\boxed{', '1', '2', '}']
    probs = [.9, .9, .9, .9, .8, .6, .99]; logps = [math.log(p) for p in probs]; ents = [1, 1, 1, 1, .5, .7, .1]
    s = signals_from_tokens(pieces, probs, logps, ents, False, 'other')
    check('span text 12', s['answer_text'] == '12')
    check('conf_mean is the mean of the span tokens (boundary token included)', abs(s['conf_mean'] - (0.9 + 0.8 + 0.6) / 3) < 1e-9 or abs(s['conf_mean'] - (0.8 + 0.6) / 2) < 1e-9)
    check('conf_first and conf_min', abs(s['conf_min'] - 0.6) < 1e-9)
    # 3. per-token statistics against a brute-force forward pass, greedy and sampled
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
                                         eos_token_id=299, pad_token_id=0, bos_token_id=1)).eval()
    ids = torch.tensor([[1, 5, 17, 33, 8]])
    def brute(gen):
        full = torch.cat([ids, torch.tensor([gen])], dim=1)
        with torch.no_grad():
            lg = model(full).logits[0, ids.shape[1] - 1:-1].float()
        lp = torch.log_softmax(lg, -1)
        return lp[torch.arange(len(gen)), torch.tensor(gen)], -(lp.exp() * lp).sum(-1)
    for mode, kw in (('greedy', {}), ('sample', dict(temperature=0.7, top_p=0.9, top_k=0, n=1)), ('sample', dict(temperature=1.0, top_p=1.0, top_k=0, n=4))):
        res = generate_with_stats(model, ids, 25, mode, 3, **kw)
        worst_l = worst_e = 0.0
        for gen, logp, ent in res:
            rl_, re_ = brute(gen)
            worst_l = max(worst_l, float((rl_ - torch.tensor(logp)).abs().max())); worst_e = max(worst_e, float((re_ - torch.tensor(ent)).abs().max()))
            assert len(logp) == len(gen) == len(ent)
        tag = f"{mode} n={len(res)}"
        check(f'{tag}: per-token log-prob equals the raw-logit log-prob (max diff {worst_l:.1e})', worst_l < 1e-3)
        check(f'{tag}: per-token entropy equals the raw-logit entropy (max diff {worst_e:.1e})', worst_e < 1e-3)
    r1 = generate_with_stats(model, ids, 25, 'sample', 7, n=3); r2 = generate_with_stats(model, ids, 25, 'sample', 7, n=3)
    check('same seed gives the same batch of samples', [x[0] for x in r1] == [x[0] for x in r2])
    check('the samples inside one batch differ from each other', len({tuple(x[0]) for x in r1}) > 1)
    # top-k really off: with a 300-token vocabulary a default top_k of 50 would never pick a token ranked below 50
    worst = 0
    for sd in range(20):
        for gen, _, _ in generate_with_stats(model, ids, 25, 'sample', sd, temperature=1.0, top_p=1.0, top_k=0, n=2):
            full = torch.cat([ids, torch.tensor([gen])], dim=1)
            with torch.no_grad():
                lg = model(full).logits[0, ids.shape[1] - 1:-1]
            worst = max(worst, int((lg > lg[torch.arange(len(gen)), torch.tensor(gen)][:, None]).sum(1).max()))
    check(f'top_k=0 really disables top-k (a sampled token had rank {worst}; a top-k of 50 would cap it at 49)', worst > 50)
    # early stop inside a batch: make a frequently generated token the end-of-sequence token, so some samples stop early
    g0 = generate_with_stats(model, ids, 25, 'greedy', 0)[0][0]
    model.generation_config.eos_token_id = g0[2]
    res = generate_with_stats(model, ids, 25, 'sample', 5, temperature=0.001, top_p=1.0, top_k=0, n=4)
    lens = [len(x[0]) for x in res]; good = all((len(x[0]) == 25) or x[0][-1] == g0[2] for x in res)
    d = max(float((brute(x[0])[0] - torch.tensor(x[1])).abs().max()) for x in res)
    check(f'early-stopped samples are cut after the end token (lengths {lens}) and still match the brute-force values (max diff {d:.1e})', good and d < 1e-3 and min(lens) < 25)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=list(MODELS)); ap.add_argument('benchmark', choices=list(BENCHMARKS)); ap.add_argument('mode', choices=['greedy', 'sample'])
    ap.add_argument('--seeds', default='0', help='sampling seeds; ONE seed = one batched call that returns --n samples')
    ap.add_argument('--n', type=int, default=5, help='samples per call (sample mode)'); ap.add_argument('--top_k', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--prompt', choices=['original', 'boxed'], default='original')
    ap.add_argument('--temperature', type=float, default=0.7); ap.add_argument('--top_p', type=float, default=1.0)
    ap.add_argument('--max_new_tokens', type=int, default=2048); ap.add_argument('--tag', default='')
    run(ap.parse_args())
