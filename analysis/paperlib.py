"""paperlib.py -- shared numpy implementation of the metrics and bootstrap helpers used for the paper's numbers.
"""
import os, re, itertools
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), 'results')
TAGS = {'DeepSeek': 'deepseek-r1-1.5b', 'Qwen': 'qwen2.5-1.5b-instruct', 'Llama': 'llama3.2-1b'}
SETS = ('main', 'heldout')


def normalize(a):
    """Answer string -> first number as a string (commas, \\!, \\%, % stripped), or None."""
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return None
    a = str(a)
    if a in ('', 'None', 'nan'):
        return None
    a = a.replace(',', '').replace('\\!', '').replace('\\%', '').replace('%', '')
    m = re.search(r'-?\d+\.?\d*', a)
    return m.group() if m else None


def same_number(a, gold):
    if a is None:
        return False
    try:
        return float(a) == float(gold)
    except ValueError:
        return False


# ------------------------------------------------------------------ metrics
def auroc(conf, correct):
    conf = np.asarray(conf, float); y = np.asarray(correct, bool)
    n1 = y.sum(); n0 = (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(conf)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auroc_rows(conf, correct):
    """AUROC for each row of 2-D arrays (rows = bootstrap resamples)."""
    conf = np.asarray(conf, float); y = np.asarray(correct, bool)
    r = rankdata(conf, axis=1)
    n1 = y.sum(1); n0 = (~y).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = ((r * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    out[(n1 == 0) | (n0 == 0)] = np.nan
    return out


def ece(conf, correct, nbins=10):
    conf = np.asarray(conf, float); y = np.asarray(correct, float)
    b = np.minimum(np.floor(conf * nbins).astype(int), nbins - 1)
    tot = 0.0
    for k in range(nbins):
        m = b == k
        if m.any():
            tot += m.mean() * abs(conf[m].mean() - y[m].mean())
    return tot


def ece_rows(conf, correct, nbins=10):
    conf = np.asarray(conf, float); y = np.asarray(correct, float)
    b = np.minimum(np.floor(conf * nbins).astype(int), nbins - 1)
    n = conf.shape[1]; tot = np.zeros(conf.shape[0])
    for k in range(nbins):
        m = (b == k)
        cnt = m.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            d = np.abs((conf * m).sum(1) / cnt - (y * m).sum(1) / cnt)
        tot += np.where(cnt > 0, cnt / n * d, 0.0)
    return tot


def brier(conf, correct):
    conf = np.asarray(conf, float); y = np.asarray(correct, float)
    return float(((conf - y) ** 2).mean())


def cw_rate(conf, correct, thr=0.99):
    conf = np.asarray(conf, float); y = np.asarray(correct, bool)
    m = conf > thr
    if not m.any():
        return np.nan, 0
    return float((~y[m]).mean()), int(m.sum())


def sel_acc(conf, correct, cov):
    """Accuracy of the top-k most confident answers, k=floor(cov*n), ties broken at random (exact expectation)."""
    return _top_k_mean(conf, np.asarray(correct, float), int(np.floor(cov * len(conf) + 1e-9)))


def _top_k_mean(conf, val, k):
    conf = np.asarray(conf, float)
    order = np.argsort(-conf, kind='stable')
    c = conf[order]; v = val[order]
    if k <= 0:
        return np.nan
    thr = c[k - 1]
    sure = c > thr
    tie = c == thr
    n_sure = sure.sum(); n_tie = tie.sum()
    tot = v[sure].sum() + (k - n_sure) * v[tie].mean()
    return tot / k


def aurc(conf, correct):
    """Exact expected AURC with random tie-breaking: mean over k of expected error among top-k."""
    conf = np.asarray(conf, float); err = 1 - np.asarray(correct, float)
    n = len(conf)
    return float(np.mean([_top_k_mean(conf, err, k) for k in range(1, n + 1)]))


def boot_idx(n, B, seed):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def pct_ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x); x = x[~np.isnan(x)]
    return float(np.percentile(x, lo)), float(np.percentile(x, hi))


# ------------------------------------------------------------------ weighted (bootstrap-by-counts) metrics
def pair_matrix(conf):
    c = np.asarray(conf, float)
    return (c[:, None] > c[None, :]).astype(float) + 0.5 * (c[:, None] == c[None, :])


def boot_weights(n, B, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)


def w_auroc(G, y, valid, W):
    y = np.asarray(y, bool); v = np.asarray(valid, bool)
    wp = W * (v & y); wn = W * (v & ~y)
    num = ((wp @ G) * wn).sum(1); den = wp.sum(1) * wn.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[den == 0] = np.nan
    return out


def w_ece(conf, y, valid, W, nbins=10):
    conf = np.asarray(conf, float); y = np.asarray(y, float); v = np.asarray(valid, bool)
    b = np.minimum(np.floor(conf * nbins).astype(int), nbins - 1)
    N = W @ v.astype(float); tot = np.zeros(W.shape[0])
    for k in range(nbins):
        m = (b == k) & v
        tot += np.abs(W @ (m * conf) - W @ (m * y))
    with np.errstate(invalid='ignore', divide='ignore'):
        return tot / N


def interp_err(conf, err, cov):
    """Expected error of the top cov*n answers: linear interpolation between floor and ceil of cov*n,
    each with random tie-breaking in expectation (this reproduces the paper's matched-coverage values)."""
    conf = np.asarray(conf, float); err = np.asarray(err, float)
    x = cov * len(conf); k0 = int(np.floor(x + 1e-12)); f = x - k0
    e0 = _top_k_mean(conf, err, k0) if k0 >= 1 else 0.0
    if f < 1e-12:
        return e0
    e1 = _top_k_mean(conf, err, k0 + 1)
    return e0 * (1 - f) + e1 * f if k0 >= 1 else e1


def interp_acc(conf, correct, cov):
    return 1 - interp_err(conf, 1 - np.asarray(correct, float), cov)


# ------------------------------------------------------------------ shared helpers for the analysis scripts
import random as _random
from sklearn.linear_model import LogisticRegression


def platt_cv(conf, y, clip=1e-4, k=5, seed=0):
    """Out-of-fold Platt-scaled probabilities (logistic regression on the logit of clipped confidence)."""
    conf = np.clip(np.asarray(conf, float), clip, 1 - clip); x = np.log(conf / (1 - conf)).reshape(-1, 1)
    y = np.asarray(y, int); idx = list(range(len(y))); _random.Random(seed).shuffle(idx); out = np.zeros(len(y))
    for f in range(k):
        te = np.array(sorted(idx[f::k])); tr = np.array([i for i in idx if i not in set(te)])
        out[te] = LogisticRegression(C=1e4, tol=1e-10, max_iter=2000).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return out


def equal_mass_ece(conf, y, k=10):
    conf = np.asarray(conf, float); y = np.asarray(y, float)
    parts = np.array_split(np.argsort(conf, kind='stable'), k)
    return sum(len(p) / len(conf) * abs(conf[p].mean() - y[p].mean()) for p in parts)


def logit_bins_ece(conf, y, k=10):
    conf = np.clip(np.asarray(conf, float), 1e-4, 1 - 1e-4); z = np.log(conf / (1 - conf)); y = np.asarray(y, float)
    edges = np.linspace(z.min(), z.max() + 1e-9, k + 1)
    b = np.clip(np.searchsorted(edges, z, side='right') - 1, 0, k - 1)
    return sum((b == i).mean() * abs(conf[b == i].mean() - y[b == i].mean()) for i in range(k) if (b == i).any())


def aurc_perfect(y):
    y = np.asarray(y, bool); n = len(y); c = int(y.sum())
    return float(np.mean([max(0, k - c) / k for k in range(1, n + 1)]))


class Out:
    """collects printed lines and writes them to results/summary/<name>.txt"""
    def __init__(self, name):
        self.name = name; self.lines = []

    def __call__(self, s=''):
        print(s); self.lines.append(s)

    def save(self):
        path = os.path.join(os.path.dirname(HERE), 'results', 'summary', self.name + '.txt')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, 'w', encoding='utf-8').write('\n'.join(self.lines) + '\n')
