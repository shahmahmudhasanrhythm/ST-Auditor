"""How we judge an auditor (or any 'trust score').

A trust score is useful if, *within one gene*, the spots it flags really are the
ones with the biggest errors. Ranking across genes is easy and misleading: some
genes are simply harder than others, and a score that only says "gene X is hard"
can't tell a pathologist which spots of gene X to trust. So the headline metrics
are computed inside each (gene, predictor) group and then averaged:

    within_spearman  rank correlation between score and real error
    within_auroc     can the score pick out the worst 20% of predictions?
                     0.5 = coin flip, 1.0 = perfect
    aurc_gain        risk-coverage: keep the c% most-trusted predictions, measure
                     their average error, for every c. Area under that curve,
                     rescaled so 0 = random order and 1 = perfect (oracle) order.

We also report the global Spearman (across all genes together) for completeness.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def _ranks(score, rng):
    """Ranks with random tie-breaking (constant scores then behave like random)."""
    jitter = rng.random(len(score))
    order = np.lexsort((jitter, score))
    r = np.empty(len(score))
    r[order] = np.arange(len(score))
    return r


def _groups(rows: pd.DataFrame) -> list[np.ndarray]:
    key = rows["gene"].to_numpy().astype(np.int64) * 1000 + rows["predictor"].cat.codes.to_numpy()
    order = np.argsort(key, kind="stable")
    _, starts = np.unique(key[order], return_index=True)
    return np.split(order, starts[1:])


def aurc(err: np.ndarray, rank: np.ndarray) -> float:
    """Area under the risk-coverage curve when keeping lowest-rank items first."""
    e = err[np.argsort(rank, kind="stable")]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def per_group_metrics(rows: pd.DataFrame, score: np.ndarray, groups, bad_q: float = 0.8,
                      seed: int = 0) -> dict[str, np.ndarray]:
    """Within-gene AUROC and AURC gain for every (gene, predictor) group.

    One value per group (NaN where undefined), in the order of `groups`, so two
    scores can be compared group by group (a *paired* comparison).
    """
    rng = np.random.default_rng(seed)
    err = rows["err"].to_numpy()
    au = np.full(len(groups), np.nan)
    gain = np.full(len(groups), np.nan)
    for k, idx in enumerate(groups):
        e, r = err[idx], _ranks(score[idx], rng)
        if len(idx) < 10 or np.ptp(e) == 0:
            continue
        bad = e > np.quantile(e, bad_q)
        if 0 < bad.sum() < len(bad):
            au[k] = roc_auc_score(bad, r)
        rand, best = e.mean(), aurc(e, e)
        if rand - best > 1e-12:
            gain[k] = (rand - aurc(e, r)) / (rand - best)
    gene = np.array([rows["gene"].to_numpy()[idx[0]] for idx in groups])
    return {"auroc": au, "aurc_gain": gain, "gene": gene}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, clusters=None, n_boot: int = 2000,
                     seed: int = 0) -> dict:
    """Mean of (a - b), with a 95% bootstrap confidence interval.

    `clusters` (e.g. the gene of each group): the same gene appears once per
    predictor, and those values are not independent. So differences are first
    averaged within each cluster, and whole clusters are resampled. If the whole
    interval is above 0, a beats b with ~95% confidence on this data.
    """
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    ok = np.isfinite(d)
    if clusters is not None:
        cl = np.asarray(clusters)[ok]
        d = pd.Series(d[ok]).groupby(cl).mean().to_numpy()
    else:
        d = d[ok]
    if len(d) == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d))}


def ranking_metrics(rows: pd.DataFrame, score: np.ndarray, bad_q: float = 0.8,
                    seed: int = 0, groups=None) -> dict:
    rng = np.random.default_rng(seed)
    err = rows["err"].to_numpy()
    groups = groups if groups is not None else _groups(rows)
    sp, au, gain = [], [], []
    for idx in groups:
        e, r = err[idx], _ranks(score[idx], rng)
        if len(idx) < 10 or np.ptp(e) == 0:
            continue
        sp.append(spearmanr(r, e)[0])
        bad = e > np.quantile(e, bad_q)
        if 0 < bad.sum() < len(bad):
            au.append(roc_auc_score(bad, r))
        rand, best = e.mean(), aurc(e, e)
        if rand - best > 1e-12:
            gain.append((rand - aurc(e, r)) / (rand - best))
    sub = rng.choice(len(err), size=min(len(err), 300_000), replace=False)
    return {
        "within_spearman": float(np.nanmean(sp)),
        "within_auroc": float(np.nanmean(au)),
        "aurc_gain": float(np.nanmean(gain)),
        "global_spearman": float(spearmanr(score[sub], err[sub])[0]) if np.ptp(score[sub]) > 0 else 0.0,
    }


def selective_correlation(rows: pd.DataFrame, score: np.ndarray, coverage: float = 0.5,
                          seed: int = 0, groups=None) -> dict:
    """Mean per-gene Pearson r on all spots vs on only the `coverage` most-trusted spots.

    Also returns err_topXX: the mean error of the kept spots divided by the mean
    error of all spots (below 1 = keeping trusted spots really removes error).

    Careful: Pearson r on a subset can DROP even when every kept prediction is
    better, because the kept spots may cover a narrower range of expression
    ("restriction of range"). That is why err_topXX is the headline number and
    Pearson is only reported for context.
    """
    rng = np.random.default_rng(seed)
    pred, y = rows["pred"].to_numpy(), rows["y"].to_numpy()
    err = rows["err"].to_numpy()
    groups = groups if groups is not None else _groups(rows)
    r_all, r_kept, ratio = [], [], []
    for idx in groups:
        if len(idx) < 20 or np.ptp(y[idx]) == 0 or np.ptp(pred[idx]) == 0:
            continue
        keep = idx[np.argsort(_ranks(score[idx], rng))[: max(10, int(coverage * len(idx)))]]
        if err[idx].mean() > 0:
            ratio.append(err[keep].mean() / err[idx].mean())
        if np.ptp(y[keep]) == 0 or np.ptp(pred[keep]) == 0:
            continue
        r_all.append(np.corrcoef(pred[idx], y[idx])[0, 1])
        r_kept.append(np.corrcoef(pred[keep], y[keep])[0, 1])
    c = int(coverage * 100)
    return {f"err_top{c}": float(np.mean(ratio)), "pearson_all": float(np.mean(r_all)),
            f"pearson_top{c}": float(np.mean(r_kept))}


def risk_coverage_curve(rows: pd.DataFrame, score: np.ndarray, n_points: int = 20,
                        seed: int = 0, groups=None) -> tuple[np.ndarray, np.ndarray]:
    """Average error of kept predictions as coverage grows (averaged over groups)."""
    rng = np.random.default_rng(seed)
    err = rows["err"].to_numpy()
    groups = groups if groups is not None else _groups(rows)
    cov = np.linspace(0.05, 1.0, n_points)
    curves = []
    for idx in groups:
        e = err[idx][np.argsort(_ranks(score[idx], rng))]
        c = np.cumsum(e) / np.arange(1, len(e) + 1)
        curves.append(c[np.maximum(1, (cov * len(e)).astype(int)) - 1] / e.mean())
    return cov, np.mean(curves, axis=0)

