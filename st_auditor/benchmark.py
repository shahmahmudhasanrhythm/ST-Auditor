"""Run the whole experiment: does the auditor beat the simple trust scores?

Two protocols, chosen automatically:

    leave-one-task-out  (2+ tasks)  train the auditor on all organs but one,
                                    audit the organ it has never seen. This is
                                    the real test: a *universal* auditor.
    within-task         (1 task)    patient folds are split in two halves; train
                                    on one half's errors, audit the other half,
                                    then swap.

Baselines the auditor must beat (higher = trust less):
    predicted_level        the predicted expression itself. A NeurIPS 2026
                           benchmark found that probabilistic uncertainty is
                           "largely redundant" with this. It is the bar to clear.
    predicted_level_smooth the same, averaged over the 6 neighbouring spots. The
                           auditor smooths its own trust map, so it must also beat
                           a smoothed bar (otherwise the gain could be smoothing alone).
    abs_pred_z             distance of the prediction from the gene's average
    disagreement           spread between the different predictors
    knn_distance           how unlike the training tiles this tile is
    roughness              spatial jumpiness of the prediction
    gene_difficulty        how hard the gene was in cross-validation
    neighbour_residual     how wrong ridge was on the 10 most similar-looking
                           training tiles for this gene
    random                 coin flip

Ablation: the same benchmark is repeated for earlier auditor versions, so the
effect of each upgrade is measured on the same data (see ABLATION).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .auditor import Auditor
from .crossfit import AuditTable, smooth_over_neighbours
from .metrics import (_groups, paired_bootstrap, per_group_metrics, ranking_metrics,
                      risk_coverage_curve, selective_correlation)
from .router import route

BASELINES = {
    "predicted_level": lambda t: t.rows["pred_z"].to_numpy(),
    "predicted_level_smooth": lambda t: smooth_over_neighbours(t, t.rows["pred_z"].to_numpy(), 6),
    "abs_pred_z": lambda t: t.rows["abs_pred_z"].to_numpy(),
    "disagreement": lambda t: t.rows["disagree"].to_numpy(),
    "knn_distance": lambda t: t.rows["knn_dist"].to_numpy(),
    "roughness": lambda t: t.rows["roughness"].to_numpy(),
    "gene_difficulty": lambda t: -t.rows["g_r2"].to_numpy(),
    "neighbour_residual": lambda t: t.rows["nbr_resid"].to_numpy(),
}
BARS = ("predicted_level", "predicted_level_smooth")  # the baselines every claim is tested against

# Auditor versions, oldest first. The last one is the default (`Auditor()`); its
# settings were fixed before seeing any result for them on real data.
ABLATION = {
    "v0.1 (log error)": dict(target="log", smooth_k=0, post_smooth=False),
    "+ smoothed target": dict(target="log", smooth_k=6, post_smooth=False),
    "+ rank target": dict(target="rank", smooth_k=0, post_smooth=False),
    "smoothed + rank": dict(target="rank", smooth_k=6, post_smooth=False),
    "smoothed + rank + smooth map (default)": dict(target="rank", smooth_k=6, post_smooth=True),
}
DEFAULT_VARIANT = "smoothed + rank + smooth map (default)"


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
                      t.spot_X, t.Y, t.preds, t.spot_fold, t.meta, t.nbr)


def _compare(rows, groups, a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    pa = per_group_metrics(rows, a, groups, seed=seed)
    pb = per_group_metrics(rows, b, groups, seed=seed)
    return {m: paired_bootstrap(pa[m], pb[m], clusters=pa["gene"], seed=seed) for m in ("auroc", "aurc_gain")}, pa, pb


def run_benchmark(tables: list[AuditTable], seed: int = 0, auditor_kwargs: dict | None = None,
                  ablation: bool = False, verbose: bool = True) -> dict:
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
        scores.update({nm: fn(t) for nm, fn in BASELINES.items()})
        scores["random"] = np.random.default_rng(seed).random(len(rows))

        rank = {}
        for nm, s in scores.items():
            m = ranking_metrics(rows, s, seed=seed, groups=groups)
            m.update(selective_correlation(rows, s, seed=seed, groups=groups))
            rank[nm] = m

        # paired, per-gene comparisons with the bars and the best other baseline
        best = max((nm for nm in BASELINES if nm not in BARS), key=lambda nm: rank[nm]["within_auroc"])
        compare, pg = {"best_other": best}, {}
        for base in (*BARS, best):
            compare[base], pg["auditor"], pg[base] = _compare(rows, groups, scores["auditor"], scores[base], seed)

        curves = {nm: risk_coverage_curve(rows, scores[nm], seed=seed, groups=groups)[1].tolist()
                  for nm in ("auditor", "predicted_level", "disagreement", "random")}
        curves["coverage"] = risk_coverage_curve(rows, scores["random"], groups=groups[:1])[0].tolist()
        curves["oracle"] = risk_coverage_curve(rows, rows["err"].to_numpy(), seed=seed, groups=groups)[1].tolist()

        results["tasks"][t.task] = {
            "n_spots": int(t.Y.shape[0]), "n_genes": int(t.Y.shape[1]),
            "n_folds": int(len(np.unique(t.spot_fold))),
            "ranking": rank,
            "routing": route(t, aud[t.task]).to_dict(orient="records"),
            "compare": compare,
            "curves": curves,
            "_scores": aud[t.task], "_pg": pg,  # kept in memory, not saved
        }
    results["summary"] = summarise(results)
    results["pooled"] = {base: _pooled(results, base, seed) for base in BARS}
    if ablation:
        results["ablation"] = run_ablation(tables, results, seed, verbose)
    return results


def _pooled(results: dict, base: str, seed: int) -> dict:
    """Auditor vs a baseline over the genes of ALL held-out tasks together."""
    tasks = results["tasks"]
    cl = np.concatenate([[f"{t}|{g}" for g in r["_pg"]["auditor"]["gene"]] for t, r in tasks.items()])
    out = {}
    for m in ("auroc", "aurc_gain"):
        a = np.concatenate([r["_pg"]["auditor"][m] for r in tasks.values()])
        b = np.concatenate([r["_pg"][base][m] for r in tasks.values()])
        out[m] = paired_bootstrap(a, b, clusters=cl, seed=seed)
    return out


def run_ablation(tables, results, seed, verbose) -> pd.DataFrame:
    """Every auditor version vs the smoothed bar, on exactly the same audit tables."""
    bar = "predicted_level_smooth"
    rows_out = []
    for name, kw in ABLATION.items():
        if verbose:
            print(f"ablation: {name}")
        if name == DEFAULT_VARIANT:
            sc = {t.task: results["tasks"][t.task]["_scores"] for t in tables}
        else:
            sc = _auditor_scores(tables, {"seed": seed, **kw}, verbose=False)
        aurocs, gains, errs, wins, pa_all, pb_all, cl = [], [], [], 0, [], [], []
        for t in tables:
            groups = _groups(t.rows)
            m = ranking_metrics(t.rows, sc[t.task], seed=seed, groups=groups)
            errs.append(selective_correlation(t.rows, sc[t.task], seed=seed, groups=groups)["err_top50"])
            aurocs.append(m["within_auroc"]); gains.append(m["aurc_gain"])
            c, pa, pb = _compare(t.rows, groups, sc[t.task], BASELINES[bar](t), seed)
            wins += c["auroc"]["lo"] > 0
            pa_all.append(pa["auroc"]); pb_all.append(pb["auroc"]); cl += [f"{t.task}|{g}" for g in pa["gene"]]
        pooled = paired_bootstrap(np.concatenate(pa_all), np.concatenate(pb_all), clusters=np.array(cl), seed=seed)
        rows_out.append({"auditor version": name, "within-gene AUROC": np.mean(aurocs),
                         "AURC gain": np.mean(gains), "error kept / all (top 50%)": np.mean(errs),
                         "vs smoothed bar, pooled AUROC": _ci(pooled),
                         "wins vs smoothed bar": f"{wins} / {len(tables)}"})
    return pd.DataFrame(rows_out)


def _ci(c: dict) -> str:
    sign = "+" if c["diff"] >= 0 else ""
    return f"{sign}{c['diff']:.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"


def per_task_markdown(results: dict) -> str:
    """One row per held-out organ: does the auditor beat the bars there?"""
    lines = ["### Per held-out task (95% CI, resampling genes)", "",
             "| held-out task | auditor AUROC | predicted level | auditor − predicted level | "
             "auditor − smoothed predicted level | best other baseline | auditor − it |",
             "|---|---|---|---|---|---|---|"]
    wins = {b: 0 for b in BARS}
    for task, r in results["tasks"].items():
        c, best, rk = r["compare"], r["compare"]["best_other"], r["ranking"]
        cells = []
        for b in BARS:
            win = c[b]["auroc"]["lo"] > 0
            wins[b] += win
            cells.append(_ci(c[b]["auroc"]) + (" ✅" if win else ""))
        lines.append(f"| {task} | {rk['auditor']['within_auroc']:.3f} | {rk['predicted_level']['within_auroc']:.3f} | "
                     f"{cells[0]} | {cells[1]} | {best} ({rk[best]['within_auroc']:.3f}) | {_ci(c[best]['auroc'])} |")
    n = len(results["tasks"])
    p = results["pooled"]
    lines += ["", "All differences are within-gene AUROC.", "",
              f"**Beats predicted level on {wins['predicted_level']} of {n} held-out tasks; "
              f"beats the smoothed version on {wins['predicted_level_smooth']} of {n}.** "
              f"Pooled over all tasks: vs predicted level {_ci(p['predicted_level']['auroc'])}, "
              f"vs smoothed {_ci(p['predicted_level_smooth']['auroc'])} (AUROC); "
              f"AURC gain vs predicted level {_ci(p['predicted_level']['aurc_gain'])}.", ""]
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
    if "ablation" in results:
        lines += ["### Ablation: what each upgrade adds", "",
                  "Same audit tables, same protocol, only the auditor changes.", "",
                  results["ablation"].to_markdown(index=False, floatfmt=".3f"), ""]
    s = results["summary"].copy()
    lines += ["### Trust-score quality (mean over tasks)", "",
              "| score | within-gene AUROC | within-gene Spearman | AURC gain | error kept / all (top 50%) |",
              "|---|---|---|---|---|"]
    for nm, row in s.iterrows():
        lines.append(f"| {nm} | {row.within_auroc:.3f} | {row.within_spearman:.3f} | "
                     f"{row.aurc_gain:.3f} | {row.err_top50:.3f} |")
    lines += ["", "### Routing (per task)", "",
              "Pearson is computed the official HEST-Benchmark way: per gene within each held-out "
              "patient fold, then averaged.", ""]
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
             "ablation": results["ablation"].to_dict(orient="records") if "ablation" in results else None,
             "tasks": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                       for k, v in results["tasks"].items()}}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
