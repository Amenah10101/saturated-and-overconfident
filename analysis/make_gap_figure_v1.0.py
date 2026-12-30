"""make_gap_figure_v1.0.py -- Figure 1: AUROC of SC minus AUROC of LP with 95% intervals, all nine benchmark-model cells.

Reads the paired differences from the summary tables written by the phase1 and phase2 scripts.
Run from anywhere:   python analysis/make_gap_figure_v1.0.py
Writes: results/summary/fig_gap_v1.0.pdf and .png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use('pdf')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9})
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'summary')


def table(name):
    return pd.read_csv(os.path.join(OUT, name))


g = table('phase1_tables_v1.0.csv'); g = g[(g['table'] == 'H1_paired') & (g['set'] == 'pooled')]
t = table('phase2_triviaqa_tables_v1.1.csv'); t = t[(t['table'] == 'H1_paired') & (t['grading'] == 'strict')]
a = table('phase2_arc_tables_v1.0.csv'); a = a[a['table'] == 'H6_paired']

fig, ax = plt.subplots(figsize=(6.0, 3.4))
y = 0; ticks = []; labels = []
for bench, rows in (('GSM8K', g), ('TriviaQA', t), ('ARC-Challenge', a)):
    if y:
        y += 0.7
    for model in ('DeepSeek', 'Qwen', 'Llama'):
        r = rows[rows['model'] == model].iloc[0]
        d, lo, hi = (round(float(r[k]), 3) for k in ('diff', 'lo', 'hi'))
        clear = lo > 0 or hi < 0
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt='o', color='black', mfc='black' if clear else 'white', ms=5, capsize=2.5, lw=1)
        ticks.append(y); labels.append(f'{bench}, {model}'); y += 1
ax.axvline(0, color='0.5', lw=0.8, ls='--')
ax.set_yticks(ticks, labels); ax.invert_yaxis()
ax.set_xlabel('AUROC of SC minus AUROC of LP')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig_gap_v1.0.pdf'), metadata={'CreationDate': None})
fig.savefig(os.path.join(OUT, 'fig_gap_v1.0.png'), dpi=200)
print('wrote fig_gap_v1.0.pdf and .png')
