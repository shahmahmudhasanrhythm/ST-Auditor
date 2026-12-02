"""Run the whole experiment: does the auditor beat the simple trust scores?

Two protocols, chosen automatically:

    leave-one-task-out  (2+ tasks)  train the auditor on all organs but one,
                                    audit the organ it has never seen. This is
                                    the real test: a *universal* auditor.
    within-task         (1 task)    patient folds are split in two halves; train
                                    on one half's errors, audit the other half,
                                    then swap.

Baselines the auditor must beat (higher = trust less):
    predicted_level   the predicted expression itself. A NeurIPS 2026 benchmark
                      found that probabilistic uncertainty is "largely redundant"
                      with this. It is the bar to clear.
    abs_pred_z        distance of the prediction from the gene's average
    disagreement      spread between the different predictors (ensemble disagreement)
    knn_distance      how unlike the training tiles this tile is (out-of-distribution)
    roughness         spatial jumpiness of the prediction
    gene_difficulty   how hard the gene was in cross-validation (constant within a gene)
    neighbour_residual  how wrong ridge was on the 10 most similar-looking training
                      tiles for this gene (a kNN version of local conformal scores)
    random            coin flip
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .auditor import Auditor
from .crossfit import AuditTable
from .metrics import (_groups, paired_bootstrap, per_group_metrics, ranking_metrics,
                      risk_coverage_curve, selective_correlation)
from .router import route

BASELINES = {
    "predicted_level": lambda r: r["pred_z"].to_numpy(),
    "abs_pred_z": lambda r: r["abs_pred_z"].to_numpy(),
    "disagreement": lambda r: r["disagree"].to_numpy(),
    "knn_distance": lambda r: r["knn_dist"].to_numpy(),
    "roughness": lambda r: r["roughness"].to_numpy(),
    "gene_difficulty": lambda r: -r["g_r2"].to_numpy(),
    "neighbour_residual": lambda r: r["nbr_resid"].to_numpy(),
}


def _auditor_scores(tables: list[AuditTable], auditor_kwargs: dict, verbose: bool) -> dict[str, np.ndarray]:
    scores = {}
    if len(tables) >= 2:
        for i, held in enumerate(tables):
            train = [t for j, t in enumerate(tables) if j != i]
            if verbose:
                print(f"  auditor: train on {[t.task for t in train]} -> audit {held.task}")
            scores[held.task] = Auditor(**auditor_kwargs).fit(train).score(held)
    else:
        t = tables[0]
        folds = np.unique(t.rows["fold"])
        half = np.isin(t.rows["fold"], folds[: len(folds) // 2])
        s = np.empty(len(t.rows), dtype=np.float32)
        for train_mask in (half, ~half):
            sub = _subtable(t, train_mask)
            s[~train_mask] = Auditor(**auditor_kwargs).fit([sub]).score(_subtable(t, ~train_mask))
        scores[t.task] = s
    return scores


def _subtable(t: AuditTable, mask: np.ndarray) -> AuditTable:
    return AuditTable(t.task, t.genes, t.predictor_names, t.rows[mask].reset_index(drop=True),
                      t.spot_X, t.Y, t.preds, t.spot_fold, t.meta)


def run_benchmark(tables: list[AuditTable], seed: int = 0, auditor_kwargs: dict | None = None,
                  verbose: bool = True) -> dict:
    auditor_kwargs = {"seed": seed, **(auditor_kwargs or {})}
    protocol = "leave-one-task-out" if len(tables) >= 2 else "within-task"
    if verbose:
        print(f"protocol: {protocol}")
    aud = _auditor_scores(tables, auditor_kwargs, verbose)

    results = {"protocol": protocol, "tasks": {}}
    for t in tables:
        rows = t.rows
        groups = _groups(rows)
        scores = {"auditor": aud[t.task]}
        scores.update({nm: fn(rows) for nm, fn in BASELINES.items()})
        scores["random"] = np.random.default_rng(seed).random(len(rows))

        rank = {}
        for nm, s in scores.items():
            m = ranking_metrics(rows, s, seed=seed, groups=groups)
            m.update(selective_correlation(rows, s, seed=seed, groups=groups))
            rank[nm] = m
        # paired, per-gene comparison of the auditor with the key baselines
        best = max((nm for nm in BASELINES if nm != "predicted_level"),
                   key=lambda nm: rank[nm]["within_auroc"])
        pg = {nm: per_group_metrics(rows, scores[nm], groups, seed=seed)
              for nm in ("auditor", "predicted_level", best)}
        compare = {}
        for base in ("predicted_level", best):
            compare[base] = {m: paired_bootstrap(pg["auditor"][m], pg[base][m],
                                                 clusters=pg["auditor"]["gene"], seed=seed)
                             for m in ("auroc", "aurc_gain")}
        compare["best_other"] = best

        curves = {nm: risk_coverage_curve(rows, scores[nm], seed=seed, groups=groups)[1].tolist()
                  for nm in ("auditor", "predicted_level", "disagreement", "random")}
        curves["coverage"] = risk_coverage_curve(rows, scores["random"], groups=groups[:1])[0].tolist()
        oracle = risk_coverage_curve(rows, rows["err"].to_numpy(), seed=seed, groups=groups)[1]
        curves["oracle"] = oracle.tolist()

        results["tasks"][t.task] = {
            "n_spots": int(t.Y.shape[0]), "n_genes": int(t.Y.shape[1]),
            "n_folds": int(len(np.unique(t.spot_fold))),
            "ranking": rank,
            "routing": route(t, aud[t.task]).to_dict(orient="records"),
            "compare": compare,
            "curves": curves,
        }
        results["tasks"][t.task]["_scores"] = aud[t.task]  # kept in memory, not saved
        results["tasks"][t.task]["_pg"] = pg
    results["summary"] = summarise(results)
    results["pooled"] = _pooled(results, seed)
    return results


def _pooled(results: dict, seed: int) -> dict:
    """Auditor vs predicted_level over the genes of ALL held-out tasks together."""
    out = {}
    tasks = results["tasks"]
    cl = np.concatenate([[f"{t}|{g}" for g in r["_pg"]["auditor"]["gene"]] for t, r in tasks.items()])
    for m in ("auroc", "aurc_gain"):
        a = np.concatenate([r["_pg"]["auditor"][m] for r in tasks.values()])
        b = np.concatenate([r["_pg"]["predicted_level"][m] for r in tasks.values()])
        out[m] = paired_bootstrap(a, b, clusters=cl, seed=seed)
    return out


def _ci(c: dict) -> str:
    sign = "+" if c["diff"] >= 0 else ""
    return f"{sign}{c['diff']:.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"


def per_task_markdown(results: dict) -> str:
    """One row per held-out organ: does the auditor beat the baselines there?"""
    lines = ["### Per held-out task (95% CI, resampling genes)", "",
             "| held-out task | auditor AUROC | predicted level AUROC | auditor − predicted level, AUROC | "
             "auditor − predicted level, AURC gain | best other baseline | auditor − it, AUROC |",
             "|---|---|---|---|---|---|---|"]
    wins = 0
    for task, r in results["tasks"].items():
        c, best = r["compare"], r["compare"]["best_other"]
        rk = r["ranking"]
        win = c["predicted_level"]["auroc"]["lo"] > 0
        wins += win
        lines.append(f"| {task} | {rk['auditor']['within_auroc']:.3f} | {rk['predicted_level']['within_auroc']:.3f} | "
                     f"{_ci(c['predicted_level']['auroc'])}{' ✅' if win else ''} | {_ci(c['predicted_level']['aurc_gain'])} | "
                     f"{best} ({rk[best]['within_auroc']:.3f}) | {_ci(c[best]['auroc'])} |")
    n = len(results["tasks"])
    p = results["pooled"]
    lines += ["", f"**The auditor beats predicted level (95% CI above 0) on {wins} of {n} held-out tasks.** "
              f"All tasks pooled: AUROC {_ci(p['auroc'])}, AURC gain {_ci(p['aurc_gain'])}.", ""]
    return "\n".join(lines)


def summarise(results: dict) -> pd.DataFrame:
    frames = []
    for task, r in results["tasks"].items():
        df = pd.DataFrame(r["ranking"]).T
        df["task"] = task
        frames.append(df)
    allr = pd.concat(frames)
    allr.index.name = "score"
    return allr.groupby(level=0).mean(numeric_only=True).sort_values("within_auroc", ascending=False)


def to_markdown(results: dict) -> str:
    lines = [f"Protocol: **{results['protocol']}**", "", per_task_markdown(results)]
    s = results["summary"].copy()
    lines += ["### Trust-score quality (mean over tasks)", "",
              "| score | within-gene AUROC | within-gene Spearman | AURC gain | error kept / all (top 50%) |",
              "|---|---|---|---|---|"]
    for nm, row in s.iterrows():
        lines.append(f"| {nm} | {row.within_auroc:.3f} | {row.within_spearman:.3f} | "
                     f"{row.aurc_gain:.3f} | {row.err_top50:.3f} |")
    lines += ["", "### Routing (per task)", ""]
    for task, r in results["tasks"].items():
        lines += [f"**{task}** ({r['n_spots']} spots, {r['n_genes']} genes)", "",
                  "| method | mean per-gene Pearson | MAE |", "|---|---|---|"]
        for row in r["routing"]:
            lines.append(f"| {row['method']} | {row['mean_pearson']:.3f} | {row['mae']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def save_results(results: dict, path: str) -> None:
    clean = {"protocol": results["protocol"], "pooled": results["pooled"],
             "summary": results["summary"].reset_index().to_dict(orient="records"),
             "tasks": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                       for k, v in results["tasks"].items()}}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
