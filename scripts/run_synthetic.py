"""End-to-end run on synthetic organs. No downloads, runs on a laptop in ~2 minutes.

    python scripts/run_synthetic.py            # full run (5 organs)
    python scripts/run_synthetic.py --quick    # small run for testing

What it shows: the code works, and the auditor finds the failure modes that were
planted on purpose (see st_auditor/synthetic.py). It is NOT evidence about real
tissue - only the HEST run is.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from st_auditor import build_audit_table, make_synthetic_suite  # noqa: E402
from st_auditor.metrics import ranking_metrics  # noqa: E402
from st_auditor.report import run_and_report  # noqa: E402

warnings.filterwarnings("ignore")


def cheating_ceiling(table) -> dict:
    """Best within-gene ranking if you knew each spot's true region (not allowed in practice).

    Per-spot errors include random counting noise that nothing can predict, so
    this is the realistic upper bound for any auditor on this data.
    """
    rows = table.rows
    region = table.meta["region"][rows["spot"].to_numpy()]
    key = rows["gene"].astype(str) + "|" + region.astype(str) + "|" + rows["predictor"].astype(str)
    score = rows.groupby(key.values)["err"].transform("mean").to_numpy()
    return ranking_metrics(rows, score)


def planted_failures(table, score) -> pd.DataFrame:
    rows = table.rows
    region = np.array(table.meta["region_names"])[table.meta["region"][rows["spot"].to_numpy()]]
    kind = table.meta["gene_kind"][rows["gene"].to_numpy()]
    df = pd.DataFrame({"gene kind": kind, "region": region,
                       "real error": rows["err"].to_numpy(), "auditor's estimate (rank 0-1)": score})
    return df.groupby(["gene kind", "region"]).mean().round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    kw = (dict(n_tasks=3, n_patients=5, grid=16, n_genes=20) if a.quick
          else dict(n_tasks=5, n_patients=8, grid=24, n_genes=40))
    tasks = make_synthetic_suite(seed=a.seed, **kw)
    tables = []
    for t in tasks:
        print(f"cross-fitting {t.name}: {t.n_spots} spots, {t.n_genes} genes, {len(t.patients)} patients")
        tables.append(build_audit_table(t, n_folds=4, seed=a.seed))

    ceil = [cheating_ceiling(t) for t in tables]
    ceiling = float(np.mean([c["within_auroc"] for c in ceil]))

    # run once to get scores, then add the planted-failure table to the report
    res = run_and_report(tables, a.out, "Synthetic organs", seed=a.seed, ceiling=ceiling, verbose=True)
    held = tables[0]
    pf = planted_failures(held, res["tasks"][held.task]["_scores"])
    extra = ["", "### Did it find the planted failures? (held-out organ "
             f"'{held.task}')", "",
             "Hidden and conditional genes should look worse than visible genes, and "
             "conditional genes should look worst in tumour and immune regions.", "",
             pf.to_markdown(), "",
             f"Cheating ceiling (knows true regions): within-gene AUROC {ceiling:.3f}. "
             "Errors at single spots are dominated by counting noise, so no auditor can "
             "get close to 1.0 here."]
    with open(os.path.join(a.out, "report.md"), "a") as f:
        f.write("\n".join(extra) + "\n")
    print(pf)


if __name__ == "__main__":
    main()
