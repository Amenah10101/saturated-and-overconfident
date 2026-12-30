"""
masking_test_v1.1.py -- does hiding earlier mentions of the answer restore the ranking quality of answer-token probability?
(plan entries 31 and 32 in PREREGISTRATION_v1.12.md; the "near" control is plan entry 33, added after the v1.0 results)

For every answered GSM8K question the saved greedy tokens are passed through the model again (nothing is regenerated),
once per condition, and the probability of the SAME answer tokens is read off:
    orig    the reasoning as generated
    ans     every earlier mention of the answer replaced by "_" tokens (same length)
    other   control: the same number of digit tokens, taken from OTHER numbers, replaced by "_"
    rand    control: the same number of tokens at random reasoning positions replaced by "_"
    near    control: like "other", but taking the other numbers closest to the answer first
The question in the prompt is never changed.

Put this file in the repo's src/ folder, next to run_logged_v1.1.py (it reuses that script's prompt and extraction code).
    py masking_test_v1.1.py --selftest        tiny random model, no download
    py masking_test_v1.1.py qwen --limit 5    short trial
    py masking_test_v1.1.py qwen              full run (resumable)
    py masking_test_v1.1.py llama
    py masking_test_v1.1.py deepseek
    py masking_test_v1.1.py analyze           tables and the outcome of entry 31 (no GPU needed)

Output: ../results/<model>/logged/gsm8k_masking_v1.1.csv  and  ../results/summary/masking_test_v1.1.txt
"""
import os, re, sys, csv, gzip, json, math, random, tempfile, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261225
BOOT = 5000
CONDS = ['orig', 'ans', 'other', 'rand', 'near']
SETS = [('main', 'gsm8k-main'), ('heldout', 'gsm8k-heldout')]
FIELDS = ['key', 'set', 'id', 'correct', 'sc', 'n_valid', 'lp_stored', 'lp_orig', 'lp_ans', 'lp_other', 'lp_rand',
          'n_mentions', 'n_tok_ans', 'n_tok_other', 'n_tok_rand', 'answer_start_token',
          'lp_near', 'n_tok_near', 'dist_ans', 'dist_other', 'dist_rand', 'dist_near']


def load_runner():
    path = os.path.join(HERE, 'run_logged_v1.1.py')
    if not os.path.exists(path):
        sys.exit(f'Cannot find {path}. Put this script in the same src/ folder as run_logged_v1.1.py.')
    spec = importlib.util.spec_from_file_location('runner', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


R = load_runner()


# ------------------------------------------------------------------ finding and masking mentions
def number_mentions(text, end):
    """All numbers in text[:end] as (start, stop, value). A '-' used as subtraction is not part of the number."""
    out = []
    for m in re.finditer(R.NUM_RE, text[:end]):
        s, e = m.start(), m.end()
        if text[s] == '-':
            before = text[:s].rstrip()
            if before and (before[-1].isdigit() or before[-1] in ')}]'):
                s += 1
        if text[e - 1] == '.':
            e -= 1
        v = R.answer_value(text[s:e])
        if v is not None:
            out.append((s, e, float(v)))
    return out


def digit_tokens(pieces, offs, s, e, limit):
    """indices (< limit) of the tokens that hold a digit lying inside text[s:e]"""
    idx = []
    for i in range(limit):
        a, b = offs[i]
        if a >= e:
            break
        if b > s and re.search(r'\d', pieces[i][max(0, s - a):e - a]):
            idx.append(i)
    return idx


def choose_positions(pieces, text, span_start, value, limit, key):
    """-> (number of answer mentions, {condition: sorted token positions to mask})"""
    offs = []; pos = 0
    for p in pieces:
        offs.append((pos, pos + len(p))); pos += len(p)
    ans = set(); others = []; n_mentions = 0
    for s, e, v in number_mentions(text, span_start):
        toks = digit_tokens(pieces, offs, s, e, limit)
        if not toks:
            continue
        if abs(v - value) < 1e-9:
            ans.update(toks); n_mentions += 1
        else:
            others.append(toks)
    near = []                                        # nearest to the answer first; uses no random numbers
    for toks in reversed(others):                    # others is in text order
        for t in reversed(toks):
            if len(near) < len(ans) and t not in ans and t not in near:
                near.append(t)
    rng = random.Random(f'{SEED}:{key}')
    rng.shuffle(others)
    other = []
    for toks in others:
        for t in toks:
            if len(other) < len(ans) and t not in ans and t not in other:
                other.append(t)
    free = [i for i in range(limit) if i not in ans]
    rand = rng.sample(free, min(len(ans), len(free)))
    return n_mentions, {'orig': [], 'ans': sorted(ans), 'other': sorted(other), 'rand': sorted(rand), 'near': sorted(near)}


def apply_mask(gen, positions, filler):
    out = list(gen)
    for i in positions:
        out[i] = filler
    return out


def span_probability(model, prompt_ids, gen, idxs, device):
    """mean probability of the answer tokens gen[idxs] given everything before them (one forward pass, no cache)"""
    import torch
    seq = list(prompt_ids) + list(gen[:idxs[-1] + 1])
    first = len(prompt_ids) + idxs[0]
    keep = len(seq) - first + 1                      # logits at positions first-1 .. end are enough
    with torch.no_grad():
        logits = model(torch.tensor([seq], device=device), use_cache=False, logits_to_keep=keep).logits[0].float()
    assert logits.shape[0] == keep, 'this transformers version ignores logits_to_keep; please upgrade transformers'
    lp = torch.log_softmax(logits, dim=-1)
    probs = [math.exp(lp[i - idxs[0], gen[i]].item()) for i in idxs]
    return sum(probs) / len(probs)


# ------------------------------------------------------------------ data
def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def read_tokens(path):
    out = {}
    with gzip.open(path, 'rt', encoding='utf-8') as g:
        for line in g:
            if line.strip():
                d = json.loads(line)
                out[(d['id'], str(d['seed']), str(d['sample']))] = d
    return out


def agreement(samples, greedy_value):
    """(share of valid samples whose answer equals the greedy answer, number of valid samples)"""
    valid = [r for r in samples if r['got_final_answer'] == 'True']
    if not valid:
        return None, 0
    return sum(R.answer_value(r['model_answer']) == greedy_value for r in valid) / len(valid), len(valid)


def out_csv(results, tag):
    return os.path.join(results, tag, 'logged', 'gsm8k_masking_v1.1.csv')


def run_model(cfg, model, tokenizer, filler, results, benches, device, limit=0):
    logged = os.path.join(results, cfg['tag'], 'logged')
    path = out_csv(results, cfg['tag'])
    done = {r['key'] for r in read_csv(path)} if os.path.exists(path) else set()
    if done:
        print(f'Resuming: {len(done)} questions already saved in {path}')
    else:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    problems = {'no_answer_or_no_sample': 0, 'text_mismatch': 0, 'span_mismatch': 0}
    processed = 0
    for set_name, bench_name in SETS:
        greedy = read_csv(os.path.join(logged, f'{bench_name}_greedy.csv'))
        tokens = read_tokens(os.path.join(logged, f'{bench_name}_greedy.tokens.jsonl.gz'))
        samples = {}
        for r in read_csv(os.path.join(logged, f'{bench_name}_sample.csv')):
            if r['seed'] == '0':
                samples.setdefault(r['id'], []).append(r)
        questions = {q['id']: q['question'] for q in benches[bench_name]}
        for row in greedy:
            key = f"{set_name}:{row['id']}"
            if limit and processed >= limit:
                return problems
            if row['got_final_answer'] != 'True':
                problems['no_answer_or_no_sample'] += 1; continue
            value = R.answer_value(row['model_answer'])
            sc, n_valid = agreement(samples.get(row['id'], []), value)
            if sc is None or value is None:
                problems['no_answer_or_no_sample'] += 1; continue
            processed += 1
            if key in done:
                continue
            rec = tokens[(row['id'], row['seed'], row['sample'])]
            gen = rec['tokens']
            pieces = [tokenizer.decode([t], skip_special_tokens=False) for t in gen]
            text = ''.join(pieces)
            if text != rec['text']:
                problems['text_mismatch'] += 1; continue
            span, _ = R.find_span(text, row['truncated'] == 'True', cfg['family'])
            offs = []; pos = 0
            for p in pieces:
                offs.append((pos, pos + len(p))); pos += len(p)
            idxs = [] if span is None else [i for i, (s, e) in enumerate(offs) if s < span[1] and e > span[0]]
            stored = float(row['conf_mean'])
            if not idxs or len(idxs) != int(row['span_tokens']) or \
                    abs(sum(math.exp(rec['logp'][i]) for i in idxs) / len(idxs) - stored) > 1e-4:
                problems['span_mismatch'] += 1; continue
            n_mentions, positions = choose_positions(pieces, text, span[0], float(value), idxs[0], key)
            prompt = R.build_prompt(questions[row['id']], cfg['family'], 'original')
            enc = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True,
                                                return_tensors='pt', return_dict=True)
            prompt_ids = enc['input_ids'][0].tolist()
            lp = {}
            for c in CONDS:
                if c != 'orig' and not positions[c]:
                    lp[c] = lp['orig']                  # nothing to mask: the condition is the original
                else:
                    lp[c] = span_probability(model, prompt_ids, apply_mask(gen, positions[c], filler), idxs, device)
            out = {'key': key, 'set': set_name, 'id': row['id'], 'correct': int(row['is_correct'] == 'True'),
                   'sc': sc, 'n_valid': n_valid, 'lp_stored': stored, 'n_mentions': n_mentions,
                   'answer_start_token': idxs[0]}
            out.update({f'lp_{c}': lp[c] for c in CONDS})
            out.update({f'n_tok_{c}': len(positions[c]) for c in CONDS[1:]})
            out.update({f'dist_{c}': (sum(idxs[0] - i for i in positions[c]) / len(positions[c])) if positions[c] else ''
                        for c in CONDS[1:]})
            with open(path, 'a', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(out)
            print(f"[{processed:3}] {key:22} mentions={n_mentions:2} orig={lp['orig']:.4f} ans={lp['ans']:.4f} "
                  f"other={lp['other']:.4f} rand={lp['rand']:.4f} near={lp['near']:.4f}")
    return problems


def run(model_key, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = R.MODELS[model_key]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('WARNING: no GPU found, this will be very slow.')
    print(f"Loading {cfg['id']} in bf16 on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg['id'])
    model = AutoModelForCausalLM.from_pretrained(cfg['id'], dtype=torch.bfloat16).to(device).eval()
    ids = tokenizer.encode('_', add_special_tokens=False)
    assert len(ids) == 1, f'"_" is not a single token for this model: {ids}'
    benches = {name: R.load_benchmark(name) for _, name in SETS}
    problems = run_model(cfg, model, tokenizer, ids[0], R.RESULTS, benches, device, limit)
    print('Skipped:', problems)
    if problems['text_mismatch'] or problems['span_mismatch']:
        print('WARNING: some saved rows could not be reproduced. Send me this output before using the results.')
    print('Finished', out_csv(R.RESULTS, cfg['tag']))


# ------------------------------------------------------------------ analysis
def auroc(score, y):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(signals, y, b=BOOT):
    """AUROC of every signal on the same resamples"""
    idx = np.random.default_rng(SEED).integers(0, len(y), size=(b, len(y)))
    return {k: np.array([auroc(v[i], y[i]) for i in idx]) for k, v in signals.items()}


def ci(x):
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def reading(d_orig, d_ctrl, d_sc):
    """outcome of entry 31 from the three 95% intervals"""
    if d_orig[0] > 0 and d_ctrl[0] > 0:
        return 'copying partly supported' if d_sc[0] > 0 else 'copying supported'
    return 'copying not supported'


def table(rows, say):
    y = np.array([int(r['correct']) for r in rows], bool)
    sig = {c: np.array([float(r[f'lp_{c}']) for r in rows]) for c in CONDS}
    sig['sc'] = np.array([float(r['sc']) for r in rows])
    say(f'  n={len(rows)}  correct={int(y.sum())}  wrong={int((~y).sum())}')
    if y.sum() < 5 or (~y).sum() < 5:
        say('  not evaluable (fewer than 5 correct or 5 wrong)'); return None
    bs = boot(sig, y)
    names = {'orig': 'LP original', 'ans': 'LP answer masked', 'other': 'LP other-number control',
             'rand': 'LP random control', 'near': 'LP nearest-number control', 'sc': 'SC'}
    for k, name in names.items():
        lo, hi = ci(bs[k])
        extra = '' if k == 'sc' else f'   mean LP {sig[k].mean():.3f}   share > 0.99 {np.mean(sig[k] > 0.99):.3f}'
        say(f'  {name:26} AUROC {auroc(sig[k], y):.3f} [{lo:.3f}, {hi:.3f}]{extra}')
    diffs = {}
    for a, b in (('ans', 'orig'), ('ans', 'other'), ('ans', 'rand'), ('sc', 'ans'), ('other', 'orig'), ('rand', 'orig'),
                 ('ans', 'near'), ('near', 'orig')):
        iv = ci(bs[a] - bs[b]); diffs[(a, b)] = iv
        say(f'  {a + " minus " + b:26} {auroc(sig[a], y) - auroc(sig[b], y):+.3f} [{iv[0]:+.3f}, {iv[1]:+.3f}]')
    say('  change in the share of answers with LP > 0.99 (same resamples)')
    idx = np.random.default_rng(SEED).integers(0, len(y), size=(BOOT, len(y)))
    for a, b in (('ans', 'orig'), ('ans', 'other'), ('ans', 'rand'), ('ans', 'near'), ('near', 'orig')):
        d_hit = (sig[a] > 0.99).astype(float) - (sig[b] > 0.99).astype(float)
        lo, hi = ci(d_hit[idx].mean(axis=1))
        say(f'  {a + " minus " + b:26} {d_hit.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
    return diffs


def analyze(results, out_path=None):
    lines = []
    def say(s=''):
        print(s); lines.append(s)
    say(f'MASKING TEST (entry 31): GSM8K main + held-out, same-prediction questions. Bootstrap {BOOT} resamples, seed {SEED}.')
    outcomes = []
    for cfg in R.MODELS.values():
        path = out_csv(results, cfg['tag'])
        if not os.path.exists(path):
            say(f"\n{cfg['tag']}: no result file yet"); continue
        rows = read_csv(path)
        with_m = [r for r in rows if int(r['n_tok_ans']) > 0]
        diff = np.array([abs(float(r['lp_orig']) - float(r['lp_stored'])) for r in rows])
        say(f"\n=== {cfg['tag']} ===")
        say(f'  questions {len(rows)}; with an earlier mention {len(with_m)}; without {len(rows) - len(with_m)}')
        say(f'  recomputed original LP against stored LP: mean abs diff {diff.mean():.4f}, max {diff.max():.4f}')
        if diff.mean() > 0.02:
            say('  WARNING: the forward pass does not reproduce the stored values well. Do not interpret yet.')
        if with_m:
            short = sum(int(r['n_tok_other']) < int(r['n_tok_ans']) for r in with_m)
            say(f"  tokens masked per question: answer {np.mean([int(r['n_tok_ans']) for r in with_m]):.1f}, "
                f"other-number {np.mean([int(r['n_tok_other']) for r in with_m]):.1f} "
                f"(fewer than the answer condition in {short} questions)")
            short_near = sum(int(r['n_tok_near']) < int(r['n_tok_ans']) for r in with_m)
            say(f"  nearest-number control: fewer tokens than the answer condition in {short_near} questions")
            say('  mean distance of masked tokens before the answer: ' + ', '.join(
                f"{c} {np.mean([float(r[f'dist_{c}']) for r in with_m if r[f'dist_{c}']]):.1f}"
                for c in CONDS[1:] if any(r[f'dist_{c}'] for r in with_m)))
        say('\n PRIMARY: questions with at least one earlier mention')
        d = table(with_m, say) if with_m else None
        if d:
            o = reading(d[('ans', 'orig')], d[('ans', 'other')], d[('sc', 'ans')])
            outcomes.append(o); say(f'  OUTCOME: {o}')
        say('\n Descriptive: all answered questions')
        table(rows, say)
    if len(outcomes) == 3:
        top = max(set(outcomes), key=outcomes.count)
        say(f"\nOVERALL: {top if outcomes.count(top) >= 2 else 'mixed (no reading shared by two models)'}")
    else:
        say(f'\nOVERALL: waiting, {len(outcomes)} of 3 models evaluated')
    out_path = out_path or os.path.join(results, 'summary', 'masking_test_v1.1.txt')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nSaved', out_path)
    return outcomes


# ------------------------------------------------------------------ self-test
def selftest():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    ok = True
    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)

    chars = [chr(c) for c in range(32, 127)] + ['\n']
    class Tok:                                   # one token per character
        def encode(self, s, add_special_tokens=False): return [chars.index(c) + 2 for c in s]
        def decode(self, ids, skip_special_tokens=False): return ''.join(chars[i - 2] for i in ids)
        def apply_chat_template(self, msgs, **kw): return {'input_ids': torch.tensor([self.encode(msgs[0]['content'])])}
    tok = Tok(); filler = tok.encode('_')[0]

    t = '9*2=18. Not 118. 20-18 gives 2; also -18 and 1,000 and 18.00. \\boxed{18}'
    end = t.index('\\boxed{') + len('\\boxed{')
    got = [t[s:e] for s, e, v in number_mentions(t, end) if v == 18]
    check(f'mentions of 18 are found, including after a subtraction sign: {got}', got == ['18', '18', '18.00'])
    vals = [v for _, _, v in number_mentions(t, end)]
    check('118, -18 and 1,000 are read as other numbers', all(v in vals for v in (118, -18, 1000)))

    pieces = list(t); start = t.index('\\boxed{') + 7
    n, pos = choose_positions(pieces, t, start, 18.0, start, 'x')
    check('three answer mentions, eight digit tokens', n == 3 and len(pos['ans']) == 8)
    check('answer mask holds only digits of the answer mentions', ''.join(t[i] for i in pos['ans']) == '18181800')
    check('controls mask the same number of tokens', len(pos['other']) == len(pos['rand']) == len(pos['ans']))
    check('controls never touch an answer mention', not set(pos['other']) & set(pos['ans']) and not set(pos['rand']) & set(pos['ans']))
    check('other-number control masks digits only', all(t[i].isdigit() for i in pos['other']))
    free_digits = [i for i in range(start) if t[i].isdigit() and i not in pos['ans']]
    check('nearest control takes the closest other digits', pos['near'] == free_digits[-len(pos['ans']):])
    check('nothing at or after the answer is masked', all(i < start for c in CONDS for i in pos[c]))
    check('same question gives the same controls', choose_positions(pieces, t, start, 18.0, start, 'x') == (n, pos))
    gen = tok.encode(t); masked = apply_mask(gen, pos['ans'], filler)
    check('masking keeps the length and changes only the chosen positions',
          len(masked) == len(gen) and [i for i in range(len(gen)) if gen[i] != masked[i]] == pos['ans'])

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=100, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024,
                                         eos_token_id=99, pad_token_id=0, bos_token_id=1)).eval()
    prompt_ids = tok.encode('How many?'); idxs = [start, start + 1]
    fast = span_probability(model, prompt_ids, gen, idxs, 'cpu')
    with torch.no_grad():
        full = torch.softmax(model(torch.tensor([prompt_ids + gen])).logits[0].float(), -1)
    brute = sum(full[len(prompt_ids) + i - 1, gen[i]].item() for i in idxs) / 2
    check(f'probability equals a brute-force forward pass (diff {abs(fast - brute):.1e})', abs(fast - brute) < 1e-6)
    check('masking the reasoning changes the probability', abs(span_probability(model, prompt_ids, masked, idxs, 'cpu') - fast) > 1e-9)

    # end to end on a small fake results folder
    tmp = tempfile.mkdtemp(); cfg = R.MODELS['qwen']
    logged = os.path.join(tmp, cfg['tag'], 'logged'); os.makedirs(logged)
    benches = {}
    for set_name, bench in SETS:
        benches[bench] = []; rows = []; samp = []; lines = []
        for q in range(14):
            qid = f'{set_name}_{q}'; a = 11 + q
            text = f'{q}+{a - q}={a}, so \\boxed{{{a}}}'
            ids = tok.encode(text)
            benches[bench].append({'id': qid, 'question': f'What is {q}+{a - q}?', 'answer': a})
            span, method = R.find_span(text, False, 'other')
            sidx = list(range(span[0], span[1]))
            pid = tok.encode(R.build_prompt(f'What is {q}+{a - q}?', 'other', 'original'))
            with torch.no_grad():
                pr = torch.softmax(model(torch.tensor([pid + ids])).logits[0].float(), -1)
            logp = [math.log(pr[len(pid) + i - 1, ids[i]].item()) for i in range(len(ids))]
            rows.append({'id': qid, 'seed': 0, 'sample': 0, 'got_final_answer': True, 'truncated': False,
                         'model_answer': str(a), 'is_correct': q % 2 == 0, 'span_tokens': len(sidx),
                         'conf_mean': sum(math.exp(logp[i]) for i in sidx) / len(sidx)})
            for k in range(5):
                samp.append({'id': qid, 'seed': 0, 'got_final_answer': True, 'model_answer': str(a if k <= q % 5 else 0)})
            lines.append(json.dumps({'id': qid, 'seed': 0, 'sample': 0, 'tokens': ids, 'logp': logp, 'text': text}))
        for name, data in ((f'{bench}_greedy.csv', rows), (f'{bench}_sample.csv', samp)):
            with open(os.path.join(logged, name), 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
        with gzip.open(os.path.join(logged, f'{bench}_greedy.tokens.jsonl.gz'), 'wt', encoding='utf-8') as g:
            g.write('\n'.join(lines) + '\n')
    p1 = run_model(cfg, model, tok, filler, tmp, benches, 'cpu', limit=5)
    check('a short trial saves 5 questions', len(read_csv(out_csv(tmp, cfg['tag']))) == 5)
    p2 = run_model(cfg, model, tok, filler, tmp, benches, 'cpu')
    out = read_csv(out_csv(tmp, cfg['tag']))
    check('resuming finishes all 28 without duplicates', len(out) == 28 and len({r['key'] for r in out}) == 28)
    check(f'all saved rows are reproduced {p2}', not p2['text_mismatch'] and not p2['span_mismatch'])
    check('recomputed original equals the stored value', max(abs(float(r['lp_orig']) - float(r['lp_stored'])) for r in out) < 1e-5)
    check('every fake question has an earlier mention', all(int(r['n_tok_ans']) > 0 for r in out))
    analyze(tmp)
    check('the three readings follow entry 31',
          reading((.1, .2), (.1, .2), (-.1, .1)) == 'copying supported'
          and reading((.1, .2), (.1, .2), (.05, .2)) == 'copying partly supported'
          and reading((.1, .2), (-.1, .2), (-.1, .1)) == 'copying not supported'
          and reading((-.1, .2), (.1, .2), (-.1, .1)) == 'copying not supported')
    y = np.array([1, 1, 0, 0, 1, 0], bool); s = np.array([.9, .5, .5, .1, .8, .7])
    brute = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in s[y] for b in s[~y]])
    check('AUROC matches a pairwise count, ties included', abs(auroc(s, y) - brute) < 1e-12)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=list(R.MODELS) + ['analyze'])
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    if args.what == 'analyze':
        analyze(R.RESULTS)
    else:
        run(args.what, args.limit)
