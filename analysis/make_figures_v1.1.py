"""make_figures_v1.1.py -- reliability diagrams and risk-coverage curves (Figures 2 and 3 of the paper) for all three benchmarks and all three models.

Uses the same question-level data as the paper's tables:
GSM8K = main + held-out, TriviaQA, ARC-Challenge; each signal (LP, SC) on the greedy answer.
Writes results/summary/figures/fig1_reliability_v1.1.png, fig2_risk_coverage_v1.1.png and results/summary/figures_panels_v1.1.txt
(the AUROC, ECE and accuracy printed in each panel, so the captions can be checked against the numbers).
Usage: python analysis/make_figures_v1.1.py
"""
import os, sys, random, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


SV = load('sv', os.path.join(HERE, 'signal_variants_v1.1.py'))
OUT = os.path.join(pl.RES, 'summary', 'figures'); os.makedirs(OUT, exist_ok=True)
LPC, SCC = '#0072B2', '#D55E00'                      # colour-blind-safe blue / vermillion
BENCHES = [('GSM8K', ['gsm8k-main', 'gsm8k-heldout']), ('TriviaQA', ['triviaqa']), ('ARC-Challenge', ['arc'])]
MODELS = ['DeepSeek', 'Qwen', 'Llama']
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200})


def pairs(q):
    """(LP pairs, SC pairs) as lists of (score, correct); questions with no parseable greedy answer or no valid sample are left out"""
    base = q['got'].astype(bool) & q['sc_has'].astype(bool) & q['conf_mean'].notna() & q['sc_agree'].notna()
    d = q[base]
    corr = d['correct'].astype(bool).to_numpy()
    lp = list(zip(d['conf_mean'].to_numpy(float), corr))
    sc = list(zip(d['sc_agree'].to_numpy(float), corr))
    return lp, sc


def ece_bins(P, nb=10):
    bins = [[] for _ in range(nb)]
    for cf, ok in P: bins[min(int(cf * nb), nb - 1)].append((cf, ok))
    return bins


def ece(P, nb=10):
    n = len(P)
    return sum(len(b) / n * abs(sum(x[0] for x in b) / len(b) - sum(x[1] for x in b) / len(b)) for b in ece_bins(P, nb) if b)


def risk_coverage(P, seed=0):
    rng = random.Random(seed); covs = [0.1 + 0.9 * k / 36 for k in range(37)]; accs = []
    for cv in covs:
        r = []
        for _ in range(60):
            p = P[:]; rng.shuffle(p); p.sort(key=lambda x: -x[0]); k = max(1, int(round(cv * len(p))))
            r.append(sum(x[1] for x in p[:k]) / k)
        accs.append(sum(r) / len(r))
    return covs, accs


data = {}; lines = ['Figure panel numbers (computed by analysis/make_figures_v1.1.py from the CSV files)', '']
for bname, benches in BENCHES:
    for m in MODELS:
        q, _ = SV.build_q(m, benches)
        lp, sc = pairs(q)
        data[(bname, m)] = (lp, sc)
        lines.append(f'{bname:14} {m:9} n={len(lp):4d}  accuracy {np.mean([c for _, c in lp]):.3f}  '
                     f'AUROC LP {pl.auroc([s for s, _ in lp], [c for _, c in lp]):.3f}  SC {pl.auroc([s for s, _ in sc], [c for _, c in sc]):.3f}  '
                     f'ECE LP {ece(lp):.3f}  SC {ece(sc):.3f}')
        print(lines[-1])

# Figure 1: reliability diagrams, rows = benchmark, columns = model, LP and SC overlaid
fig, ax = plt.subplots(3, 3, figsize=(8.2, 8.4), sharex=True, sharey=True)
for i, (bname, _) in enumerate(BENCHES):
    for j, m in enumerate(MODELS):
        a = ax[i, j]; a.plot([0, 1], [0, 1], color='#888', lw=1, ls='--')
        lp, sc = data[(bname, m)]
        for P, c, lab in ((lp, LPC, 'LP'), (sc, SCC, 'SC')):
            bins = ece_bins(P); used = [b for b in bins if b]
            xs = [sum(x[0] for x in b) / len(b) for b in used]; ys = [sum(x[1] for x in b) / len(b) for b in used]; ns = [len(b) for b in used]
            a.plot(xs, ys, color=c, lw=1.4, zorder=2, label=lab)
            a.scatter(xs, ys, s=[8 + 60 * k / max(ns) for k in ns], color=c, edgecolor='white', linewidth=.6, zorder=3)
        a.set_xlim(0, 1.02); a.set_ylim(0, 1.02)
        if i == 0: a.set_title(m, fontsize=9)
        if j == 0: a.set_ylabel(f'{bname}\nobserved accuracy')
        if i == 2: a.set_xlabel('mean confidence in bin')
        if i == 0 and j == 2: a.legend(frameon=False, fontsize=7, loc='lower right')
fig.text(0.5, 0.005, 'Dashed line: perfect calibration. Marker area is proportional to the number of answers in the bin. LP and SC are binned separately.',
         ha='center', fontsize=7, color='#555')
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(os.path.join(OUT, 'fig1_reliability_v1.1.png')); plt.close(fig)

# Figure 2: risk-coverage curves, rows = benchmark, columns = model
fig, ax = plt.subplots(3, 3, figsize=(8.2, 7.2), sharey=True)
for i, (bname, _) in enumerate(BENCHES):
    for j, m in enumerate(MODELS):
        a = ax[i, j]; lp, sc = data[(bname, m)]
        for P, c, lab in ((lp, LPC, 'LP'), (sc, SCC, 'SC')):
            covs, accs = risk_coverage(P); a.plot(covs, accs, color=c, lw=1.5, label=lab)
        a.set_ylim(0.0, 1.0); a.set_xlim(0.1, 1.0)
        if i == 0: a.set_title(m, fontsize=9)
        if j == 0: a.set_ylabel(f'{bname}\naccuracy on answered')
        if i == 2: a.set_xlabel('coverage (share answered)')
        if i == 0 and j == 2: a.legend(frameon=False, fontsize=7, loc='lower left')
fig.text(0.5, 0.005, 'Answers ranked by each signal; accuracy on the most confident share of answers, averaged over random tie orders.', ha='center', fontsize=7, color='#555')
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(os.path.join(OUT, 'fig2_risk_coverage_v1.1.png')); plt.close(fig)

with open(os.path.join(pl.RES, 'summary', 'figures_panels_v1.1.txt'), 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('wrote results/summary/figures/fig1_reliability_v1.1.png, fig2_risk_coverage_v1.1.png and figures_panels_v1.1.txt')
