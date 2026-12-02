"""Run ST-Auditor on real tasks saved as .npz (see scripts/hest_to_npz.py).

    python scripts/run_benchmark.py --tasks data/*.npz --out results/hest

With 2+ tasks the auditor is tested leave-one-organ-out (trained on the other
organs, audits an organ it has never seen). With 1 task it is tested across
patients within that organ.
"""
import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from st_auditor import build_audit_table, load_task  # noqa: E402
from st_auditor.predictors import PREDICTORS  # noqa: E402
from st_auditor.report import run_and_report  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True, help=".npz files, one per task")
    ap.add_argument("--out", default="results/hest")
    ap.add_argument("--predictors", nargs="+", default=list(PREDICTORS), choices=list(PREDICTORS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default="HEST-Benchmark")
    ap.add_argument("--no-ablation", action="store_true", help="skip the auditor-version comparison (faster)")
    ap.add_argument("--max-spots-per-task", type=int, default=0,
                    help="randomly keep at most this many spots per task (0 = all); lowers RAM use")
    a = ap.parse_args()

    tables = []
    for path in a.tasks:
        t = load_task(path)
        if a.max_spots_per_task and t.n_spots > a.max_spots_per_task:
            rng = np.random.default_rng(a.seed)
            t = t.subset(np.sort(rng.choice(t.n_spots, a.max_spots_per_task, replace=False)))
        print(f"{t.name}: {t.n_spots} spots, {t.n_genes} genes, {len(t.patients)} patient groups, "
              f"{t.X.shape[1]}-d image features")
        tables.append(build_audit_table(t, a.predictors, n_folds=a.folds, seed=a.seed, verbose=True))
    run_and_report(tables, a.out, a.title, seed=a.seed, ablation=not a.no_ablation)


if __name__ == "__main__":
    main()
