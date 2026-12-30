"""probe_forced_answer_v1.1.py -- H3: what does the model already "know" before it has finished reasoning?

For each greedy generation (GSM8K main and held-out), the saved reasoning is cut at 0, 25, 50, 75 and 100 percent of its length. After each cut the
model is forced to answer: a fixed suffix is appended and the model continues greedily for at most 24 tokens until the closing brace of \\boxed{...}.
We record the forced answer, whether it is correct, and the answer-span probability (LP) of that forced answer, exactly as the runner defines them.
Rules: PREREGISTRATION_v1.6.md entries 18 and 19. The analysis is analysis/probe_analysis_v1.1.py.

Reasoning length: tokens before the first '</think>' (DeepSeek) or before the first '\\boxed{' (Qwen, Llama) in the saved greedy text.
Forced suffix:  DeepSeek  "</think>\\n\\nThe final answer is \\boxed{"      Qwen, Llama  "\\n\\nThe final answer is \\boxed{"
Greedy generations that never reach that marker (truncated without \\boxed, or no answer at all) are not probed; their number is printed and saved in the output.
Needs the saved greedy token file (results/<model>/logged/<benchmark>_greedy.tokens.jsonl.gz). Output (new files, nothing is overwritten):
    results/<model>/logged/<benchmark>_probe.csv     resumable, one row per question and cut

Usage (run from src/):
    py probe_forced_answer_v1.1.py --selftest
    py probe_forced_answer_v1.1.py qwen gsm8k-main --limit 5     (timing check)
    py probe_forced_answer_v1.1.py qwen gsm8k-main
Benchmarks: gsm8k-main, gsm8k-heldout.   Models: qwen, llama, deepseek.
"""
import os, sys, csv, gzip, json, math, argparse, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)
MAX_FORCED = 24
SUFFIX = {'deepseek': '</think>\n\nThe final answer is \\boxed{', 'other': '\n\nThe final answer is \\boxed{'}
FIELDS = ['id', 'frac', 'reasoning_tokens', 'cut_tokens', 'forced_tokens', 'got', 'answer_text', 'answer_value', 'correct', 'conf_mean', 'conf_min', 'conf_first',
          'span_tokens', 'final_answer_value', 'final_correct']


def load_runner():
    s = importlib.util.spec_from_file_location('rl_probe', os.path.join(HERE, 'run_logged_v1.1.py')); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


RL = load_runner()


def reasoning_tokens(pieces, family, truncated=False):
    """number of tokens before the marker that ends the reasoning, or None. The token that contains the first character of the marker is not counted.
    DeepSeek: the first '</think>'. Other models: the first '\\boxed{'; if the reply has none, the start of the line that holds the answer found by the
    runner's own extraction rule (last number), or the start of the answer itself when it is on the first line. A truncated reply without \\boxed has none."""
    text = ''.join(pieces)
    if family == 'deepseek':
        k = text.find('</think>')
    else:
        k = text.find('\\boxed{')
        if k == -1:
            span, _ = RL.find_span(text, truncated, family)
            if span is not None:
                nl = text.rfind('\n', 0, span[0]); k = nl + 1 if nl != -1 else span[0]
    if k == -1:
        return None
    pos = 0
    for i, p in enumerate(pieces):
        if pos + len(p) > k:
            return i
        pos += len(p)
    return None


def cut_points(T):
    """token counts for the five cuts, for a reasoning of T tokens (0 means no reasoning at all, T means all of it)"""
    return [int(round(f * T)) for f in FRACS]


def parse_forced(gen, logp, dec):
    """gen/logp: tokens generated after '\\boxed{'. The answer is the text before the first '}'. Returns dict (got False when there is none).
    The span statistics use the tokens that overlap the answer text, as in the runner."""
    pieces = [dec(t) for t in gen]; text = ''.join(pieces); p = text.find('}')
    out = dict(got=False, answer_text=None, answer_value=None, correct=None, conf_mean=None, conf_min=None, conf_first=None, span_tokens=0, forced_tokens=len(gen))
    if p <= 0:
        return out
    idxs = []; pos = 0
    for i, pc in enumerate(pieces):
        if len(pc) > 0 and pos < p and pos + len(pc) > 0:
            idxs.append(i)
        pos += len(pc)
    pr = [math.exp(logp[i]) for i in idxs]
    out.update(got=True, answer_text=text[:p], answer_value=RL.answer_value(text[:p]), conf_mean=sum(pr) / len(pr), conf_min=min(pr), conf_first=pr[0], span_tokens=len(idxs))
    return out


def forced_answer(model, ids, dec, device):
    import torch
    t = torch.tensor([ids], device=device)
    gen, logp, _ = RL.generate_with_stats(model, t, MAX_FORCED, 'greedy', 0)[0]
    return parse_forced(gen, logp, dec)


def tok_file(path):
    out = {}
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                j = json.loads(line); out[j['id']] = j
    return out


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = RL.MODELS[args.model]; fam = cfg['family']; bench = RL.load_benchmark(args.benchmark)
    if args.limit:
        bench = bench[:args.limit]
    d = os.path.join(RL.RESULTS, cfg['tag'], 'logged')
    T = tok_file(os.path.join(d, f'{args.benchmark}_greedy.tokens.jsonl.gz'))
    with open(os.path.join(d, f'{args.benchmark}_greedy.csv'), newline='', encoding='utf-8') as f:
        G = {r['id']: r for r in csv.DictReader(f)}
    out_path = os.path.join(d, f'{args.benchmark}_probe.csv'); done = set()
    if os.path.exists(out_path):
        with open(out_path, newline='', encoding='utf-8') as f:
            done = {r['id'] for r in csv.DictReader(f)}
        print(f'Resuming: {len(done)} questions already probed in {out_path}')
    else:
        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('WARNING: no GPU found, this will be very slow.')
    print(f"Loading {cfg['id']} in bf16 on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg['id'])
    model = AutoModelForCausalLM.from_pretrained(cfg['id'], dtype=torch.bfloat16).to(device).eval()
    cache = {}
    def dec(t):                                              # same decoding as the runner that wrote the token file
        if t not in cache:
            cache[t] = tokenizer.decode([t], skip_special_tokens=False)
        return cache[t]
    suffix_ids = tokenizer.encode(SUFFIX[fam], add_special_tokens=False)
    skipped = []
    for i, item in enumerate(bench):
        if item['id'] in done:
            continue
        tr = T[item['id']]; g = G[item['id']]
        pieces = [dec(t) for t in tr['tokens']]
        if ''.join(pieces) != tr['text']:
            sys.exit(f"{item['id']}: decoded text differs from the stored text. Stop and look.")
        Tn = reasoning_tokens(pieces, fam, g['truncated'] == 'True')
        if Tn is None:
            skipped.append(item['id']); print(f"[{i + 1:3}/{len(bench)}] {item['id']:14} no reasoning end marker in the greedy text, not probed"); continue
        enc = tokenizer.apply_chat_template([{'role': 'user', 'content': RL.build_prompt(item['question'], fam, 'original')}], add_generation_prompt=True,
                                            return_tensors='pt', return_dict=True)
        prompt_ids = enc['input_ids'][0].tolist(); rows = []
        for frac, c in zip(FRACS, cut_points(Tn)):
            r = forced_answer(model, prompt_ids + tr['tokens'][:c] + suffix_ids, dec, device)
            ok = bool(RL.is_correct(r['answer_text'], item['answer'])) if r['got'] else False
            rows.append(dict(id=item['id'], frac=frac, reasoning_tokens=Tn, cut_tokens=c, forced_tokens=r['forced_tokens'], got=r['got'], answer_text=r['answer_text'],
                             answer_value=r['answer_value'], correct=ok, conf_mean=r['conf_mean'], conf_min=r['conf_min'], conf_first=r['conf_first'], span_tokens=r['span_tokens'],
                             final_answer_value=g['answer_value'], final_correct=g['is_correct']))
        with open(out_path, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            for r in rows:
                w.writerow(r)
        print(f"[{i + 1:3}/{len(bench)}] {item['id']:14} reasoning={Tn:5} tokens  forced answers: " + ' '.join(f"{r['answer_value']}" for r in rows) + f"  (gold {item['answer']})")
    print(f'Finished {out_path}. Not probed (no end marker): {len(skipped)}' + (': ' + ', '.join(skipped) if skipped else ''))


def selftest():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    ok = True
    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)
    # reasoning end and cuts
    pl_ = ['First ', '3+4 ', 'is 7.\n', 'So ', 'the ', 'answer ', 'is ', '7']
    check('other family, no boxed: reasoning ends at the start of the answer line (T = 3)', reasoning_tokens(pl_, 'other') == 3)
    check('other family, no boxed, truncated: no end', reasoning_tokens(pl_, 'other', True) is None)
    check('other family, boxed still wins when present', reasoning_tokens(['a ', '\\boxed{', '5', '}'], 'other', True) == 1)
    check('answer on the first line: reasoning ends at the answer itself', reasoning_tokens(['It ', 'is ', '12'], 'other') == 2)
    pcs = ['Step ', 'one ', '. ', '</th', 'ink>', '\n', 'x']
    check('deepseek: end marker inside a token: that token is not counted (T = 3)', reasoning_tokens(pcs, 'deepseek') == 3)
    check('deepseek: no marker gives None', reasoning_tokens(['a ', 'b '], 'deepseek') is None)
    check('other family: boxed marker', reasoning_tokens(['so ', 'we ', 'get ', '\\boxed{', '4', '}'], 'other') == 3)
    check('cuts for T = 8', cut_points(8) == [0, 2, 4, 6, 8]); check('cuts for T = 0', cut_points(0) == [0, 0, 0, 0, 0]); check('cuts for T = 10 (2.5 rounds to 2, 7.5 to 8)', cut_points(10) == [0, 2, 5, 8, 10])
    vocab = {10: '1', 11: '2', 12: '4', 13: '.', 20: '}', 21: ' ', 22: '', 23: 'x'}
    dec = lambda t: vocab[t]
    r = parse_forced([12, 11, 20, 23], [math.log(.9), math.log(.6), math.log(.99), math.log(.5)], dec)
    check('forced answer 42 read before the first closing brace', r['got'] and r['answer_text'] == '42' and r['answer_value'] == '42.0')
    check('span probability = mean of the two answer tokens (0.9, 0.6), min 0.6, first 0.9', abs(r['conf_mean'] - .75) < 1e-9 and abs(r['conf_min'] - .6) < 1e-9 and abs(r['conf_first'] - .9) < 1e-9 and r['span_tokens'] == 2)
    r = parse_forced([20, 12], [math.log(.9)] * 2, dec); check('closing brace first: no answer', not r['got'])
    r = parse_forced([12, 11, 23], [math.log(.9)] * 3, dec); check('no closing brace: no answer', not r['got'])
    r = parse_forced([12, 22, 13, 10, 20], [math.log(.9)] * 5, dec); check('empty-text token is ignored in the span; answer 4.1', r['got'] and r['answer_text'] == '4.1' and r['span_tokens'] == 3)
    # forced generation on a tiny random model: the tokens it reports are the greedy ones and the probabilities are the raw-logit ones
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                                         max_position_embeddings=256, eos_token_id=299, pad_token_id=0, bos_token_id=1)).eval()
    ids = [1, 5, 17, 33, 8, 40, 41]
    gen, logp, _ = RL.generate_with_stats(model, torch.tensor([ids]), MAX_FORCED, 'greedy', 0)[0]
    full = torch.tensor([ids + gen])
    with torch.no_grad():
        lg = torch.log_softmax(model(full).logits[0, len(ids) - 1:-1].float(), -1)
    check('greedy tokens are the arg-max at every step', all(int(lg[j].argmax()) == gen[j] for j in range(len(gen))))
    check('at most 24 forced tokens', len(gen) <= MAX_FORCED)
    # a model whose greedy continuation contains the brace token: build the decoder so that the second generated token reads as '}'
    toy = {t: 'a' for t in range(300)}; toy[gen[0]] = '7'; toy[gen[1]] = '}'
    if gen[0] != gen[1]:
        r = forced_answer(model, ids, lambda t: toy[t], 'cpu')
        check('end to end: forced answer 7 and its probability equals the raw first-token probability', r['got'] and r['answer_value'] == '7.0' and abs(r['conf_mean'] - math.exp(float(lg[0, gen[0]]))) < 1e-3)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    ap = argparse.ArgumentParser(); ap.add_argument('model', choices=list(RL.MODELS)); ap.add_argument('benchmark', choices=['gsm8k-main', 'gsm8k-heldout']); ap.add_argument('--limit', type=int, default=0)
    run(ap.parse_args())
