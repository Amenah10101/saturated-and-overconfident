"""lp_precision_check_v1.0.py -- does the bf16 forward pass limit the ranking quality of LP?  (float32 rescoring of the saved greedy generations)

Rule fixed in PREREGISTRATION_v1.9.md, entry 24 (written before this script was run).
For every GSM8K greedy answer (main and held-out, three models) the saved prompt and the saved generated token ids are passed through the model loaded
in FLOAT32, the log-probability of each generated token is recomputed, and LP (mean probability of the answer-span tokens) is recomputed. The
generations are not redone, so the predictions are the same; SC values come from the existing samples.

Needs: the token logs (results/<model>/logged/gsm8k-*_greedy.tokens.jsonl.gz), the three models' weights and tokenizers (Hugging Face cache or download),
src/benchmark_gsm8k.py and src/benchmark_gsm8k_heldout.py. float32 weights need about 6 GB of memory per model; the default device is the CPU (slow but exact).
Resumable: the per-answer results are written to results/<model>/logged/gsm8k_precision_fp32.csv and an interrupted run continues from there.

Run from the repo folder:
    py analysis/lp_precision_check_v1.0.py --selftest                 (tiny random model, no download)
    py analysis/lp_precision_check_v1.0.py --limit 5 --models qwen    (5-answer trial; delete the csv afterwards, or run without --limit to continue)
    py analysis/lp_precision_check_v1.0.py                            (all three models, then the analysis)
    py analysis/lp_precision_check_v1.0.py --analyze-only             (analysis from the saved csv files)
Options: --device cpu|cuda (default cpu; cuda needs memory for float32 weights), --models qwen,llama,deepseek, --limit N (per benchmark set).
Writes: results/summary/lp_precision_v1.0.txt and results/summary/lp_precision_tables_v1.0.csv
"""
import os, sys, math, argparse, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('sv11', os.path.join(HERE, 'signal_variants_v1.1.py'))
SV = importlib.util.module_from_spec(_s); _s.loader.exec_module(SV)
RL, P1, pl, TAGS, RES, OUT = SV.RL, SV.P1, SV.pl, SV.TAGS, SV.RES, SV.OUT
BENCHES = ['gsm8k-main', 'gsm8k-heldout']
NAME_OF_KEY = {'qwen': 'Qwen', 'llama': 'Llama', 'deepseek': 'DeepSeek'}
SEED = 20261206; TOL = SV.TOL; DRIFT = 0.05
LOG = []; TABLE = []


def say(s=''):
    print(s); LOG.append(s)


def csv_path(name):
    return os.path.join(RES, TAGS[name], 'logged', 'gsm8k_precision_fp32.csv')


def derive_span(tr, row, dec, find_span, family):
    """re-derive the answer-span token indices of one saved greedy generation and check them against the stored statistics (as signal_variants does)
    returns (indices, stored log-probs of the span tokens) or (None, reason)"""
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
    pr = [math.exp(logp[i]) for i in idxs]
    if len(idxs) != int(row['span_tokens']) or abs(sum(pr) / len(pr) - float(row['conf_mean'])) > TOL:
        return None, 'span statistics differ from the stored ones'
    return idxs, [logp[i] for i in idxs]


def span_logprobs(model, prompt_ids, gen_ids, idxs):
    """log-probability of the generated tokens at the span positions, one forward pass in the model's own dtype (float32 here).
    Also returns, for each span position, whether the chosen token is the argmax. The language-model head is applied only at the span positions."""
    import torch
    dev = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids) + list(gen_ids)], device=dev)
    with torch.no_grad():
        hidden = model.model(input_ids=ids).last_hidden_state[0]
        pos = torch.tensor([len(prompt_ids) - 1 + i for i in idxs], device=dev)
        logits = model.lm_head(hidden[pos]).float()
        lp = torch.log_softmax(logits, dim=-1)
        chosen = torch.tensor([gen_ids[i] for i in idxs], device=dev)
        out = lp.gather(1, chosen.view(-1, 1)).squeeze(1).tolist()
        top1 = (lp.argmax(-1) == chosen).tolist()
    return out, top1


def rescore_model(key, device, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = NAME_OF_KEY[key]; cfg = RL.MODELS[key]; fam = cfg['family']
    path = csv_path(name); done = set()
    if os.path.exists(path):
        done = set(pd.read_csv(path)['key'])
        say(f'  {name}: resuming, {len(done)} answers already rescored')
    make, why = SV.get_decoder(key)
    if make is None:
        say(f'  {name}: {why}'); return False
    tk = AutoTokenizer.from_pretrained(cfg['id'])
    model = None; rows = []
    for b in BENCHES:
        d = os.path.join(RES, TAGS[name], 'logged'); T = SV.tok_file(os.path.join(d, f'{b}_greedy.tokens.jsonl.gz'))
        if T is None:
            say(f'  {name}: token file for {b} not found'); return False
        g = SV.read(os.path.join(d, f'{b}_greedy.csv')); items = {x['id']: x for x in RL.load_benchmark(b)}
        dec = make(False)
        n = 0
        for _, r in g.iterrows():
            if not bool(r['got_final_answer']):
                continue
            n += 1
            if limit and n > limit:
                break
            k = f'{SV.SETKEY[b]}:{r["id"]}'
            if k in done:
                continue
            idxs, stored = derive_span(T[r['id']], r, dec, RL.find_span, fam)
            if idxs is None:
                rows.append(dict(key=k, status=stored)); continue
            if model is None:
                print(f'  Loading {cfg["id"]} in float32 on {device} ...')
                model = AutoModelForCausalLM.from_pretrained(cfg['id'], dtype=torch.float32).to(device).eval()
            prompt = RL.build_prompt(items[r['id']]['question'], fam, 'original')
            enc = tk.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True, return_tensors='pt', return_dict=True)
            p_ids = enc['input_ids'][0].tolist()
            lp32, top1 = span_logprobs(model, p_ids, T[r['id']]['tokens'], idxs)
            diff = [abs(a - c) for a, c in zip(lp32, stored)]
            rows.append(dict(key=k, status='ok', span_tokens=len(idxs), lp32=sum(math.exp(x) for x in lp32) / len(lp32), lp_stored=sum(math.exp(x) for x in stored) / len(stored),
                             mean_abs_dlogp=sum(diff) / len(diff), max_abs_dlogp=max(diff), top1_share=sum(top1) / len(top1)))
            if len(rows) % 25 == 0:
                _flush(path, rows); rows = []
                print(f'    {name}: {len(done) + 1} done (last: {k})')
    _flush(path, rows)
    return True


def _flush(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    old = pd.read_csv(path) if os.path.exists(path) else None
    df = pd.concat([old, df], ignore_index=True) if old is not None else df
    df.to_csv(path, index=False)


def analyze():
    say('=' * 110)
    say('LP PRECISION (entry 24): float32 rescoring of the saved GSM8K greedy generations.  bootstrap %d, seed %d' % (SV.B, SEED))
    say('=' * 110)
    verdict = []
    for mi, name in enumerate(TAGS):
        p = csv_path(name)
        if not os.path.exists(p):
            say(f'\n  {name}: no rescoring file ({p}); run the rescoring first'); continue
        d = pd.read_csv(p); ok = d[d['status'] == 'ok']
        q, _ = SV.build_q(name, BENCHES)
        q['lp32'] = ok.set_index('key')['lp32'].reindex(q.index)
        valid = q['got'] & q['sc_has'] & q['conf_mean'].notna() & q['sc_agree'].notna()
        n_expected = int(valid.sum()); n_have = int((valid & q['lp32'].notna()).sum())
        say(f'\n  {name}: {n_have} of {n_expected} same-prediction answers rescored' + (f'; skipped: {d[d["status"] != "ok"]["status"].value_counts().to_dict()}' if (d['status'] != 'ok').any() else ''))
        if n_have < 0.95 * n_expected:
            say('    too few answers rescored; skipped'); continue
        m = ok.set_index('key').reindex(q.index)
        sel = (valid & q['lp32'].notna()).to_numpy()
        say(f'    rescoring against the stored bf16 log-probabilities (span tokens): mean abs difference {m.loc[sel, "mean_abs_dlogp"].mean():.5f}, max {m.loc[sel, "max_abs_dlogp"].max():.4f}; '
            f'share of span tokens that are the float32 argmax {m.loc[sel, "top1_share"].mean():.3f}')
        drift = float(m.loc[sel, 'mean_abs_dlogp'].mean())
        if drift > DRIFT:
            say(f'    WARNING: mean absolute difference above {DRIFT}: the rescoring does not reproduce the stored log-probabilities (entry 24)')
        r = SV.compare(q, ['lp32'], SEED + mi)
        v = r['v']['lp32']
        rho = q.loc[sel, 'conf_mean'].corr(q.loc[sel, 'lp32'], method='spearman')
        cross = float(((q.loc[sel, 'conf_mean'] > 0.99) != (q.loc[sel, 'lp32'] > 0.99)).mean())
        say(f'    n={r["n"]}  accuracy {r["acc"]:.3f}   AUROC  LP bf16 {r["auc_lp"]:.3f}   LP float32 {v["auc"]:.3f}   SC {r["auc_sc"]:.3f}')
        say(f'    float32 minus bf16 LP {SV.fmt_ci(v["v_minus_lp"])}   SC minus bf16 LP {SV.fmt_ci(r["sc_minus_lp"])}   SC minus float32 LP {SV.fmt_ci(v["sc_minus_v"])}')
        say(f'    Spearman correlation of the two LP versions {rho:.4f};  share of answers on different sides of 0.99: {cross:.3f};  distinct LP values bf16 {q.loc[sel, "conf_mean"].nunique()} float32 {q.loc[sel, "lp32"].nunique()}')
        verdict.append(v['sc_minus_v'][1] <= 0)      # interval includes zero or lies below it
        TABLE.append(dict(model=name, n=r['n'], acc=r['acc'], auc_lp_bf16=r['auc_lp'], auc_lp_fp32=v['auc'], auc_sc=r['auc_sc'],
                          fp32_minus_bf16=v['v_minus_lp'][0], fp32_minus_bf16_lo=v['v_minus_lp'][1], fp32_minus_bf16_hi=v['v_minus_lp'][2],
                          sc_minus_fp32=v['sc_minus_v'][0], sc_minus_fp32_lo=v['sc_minus_v'][1], sc_minus_fp32_hi=v['sc_minus_v'][2],
                          spearman=rho, share_across_099=cross, mean_abs_dlogp=drift, top1_share=float(m.loc[sel, 'top1_share'].mean())))
    if len(verdict) == 3:
        say('\n  Precision account (entry 24): supported in %d of 3 models (interval of SC minus float32 LP includes zero or lies below zero). ' % sum(verdict)
            + ('SUPPORTED.' if sum(verdict) >= 2 else 'NOT SUPPORTED.'))
    else:
        say('\n  Precision account: not decided (fewer than three models analysed).')
    say('\nDONE')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'lp_precision_v1.0.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    pd.DataFrame(TABLE).to_csv(os.path.join(OUT, 'lp_precision_tables_v1.0.csv'), index=False)


def selftest():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('PASS  ' if cond else 'FAIL  ') + name); ok = ok and bool(cond)
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                                         num_key_value_heads=4, max_position_embeddings=256, eos_token_id=299, pad_token_id=0, bos_token_id=1)).eval()
    prompt = [1, 5, 17, 33, 8]
    res = RL.generate_with_stats(model, torch.tensor([prompt]), 25, 'greedy', 0)
    gen, logp, _ = res[0]
    idxs = [3, 4, 5, 10]
    out, top1 = span_logprobs(model, prompt, gen, idxs)
    check('float32 rescoring reproduces the runner statistics (greedy, tiny float32 model) to 1e-4', max(abs(a - logp[i]) for a, i in zip(out, idxs)) < 1e-4)
    check('greedy tokens are the argmax at every span position', all(top1))
    # span derivation on a synthetic generation
    vocab = {1: 'The ', 2: 'cost ', 3: 'is ', 4: '$', 5: '4', 6: '2', 7: ' So ', 8: '\\boxed{', 9: '}'}
    dec = lambda t: vocab[t]
    probs = [.9, .9, .9, .9, .5, .6, .9, .9, .99, .98, .9]; ids = [1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 9]
    row = dict(truncated=False, conf_mean=(.99 + .98) / 2, span_tokens=2)
    tr = dict(tokens=ids, logp=[math.log(p) for p in probs], text=''.join(vocab[t] for t in ids))
    idx, st = derive_span(tr, row, dec, RL.find_span, 'other')
    check('span derivation finds the two answer tokens', idx == [8, 9] and abs(math.exp(st[0]) - .99) < 1e-9)
    bad, why = derive_span(tr, dict(row, conf_mean=.5), dec, RL.find_span, 'other')
    check('stored statistics differ: refused', bad is None and 'statistics' in why)
    # analysis machinery: float32 LP identical to bf16 LP gives a zero difference
    rng = np.random.default_rng(5); n = 200; y = rng.random(n) < .5
    q = pd.DataFrame(dict(got=True, sc_has=True, conf_mean=rng.random(n), sc_agree=np.where(y, .8, .2) + rng.normal(0, .05, n), correct=y), index=[f'k{i}' for i in range(n)])
    q['lp32'] = q['conf_mean']
    r = SV.compare(q, ['lp32'], 1)
    check('identical LP versions: float32 minus bf16 AUROC is 0', abs(r['v']['lp32']['v_minus_lp'][0]) < 1e-12)
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true'); ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--models', default='qwen,llama,deepseek'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.analyze_only:
        for key in a.models.split(','):
            if not rescore_model(key, a.device, a.limit):
                return 1
    analyze()
    return 0


if __name__ == '__main__':
    sys.exit(main())
