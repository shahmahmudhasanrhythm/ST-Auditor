"""Run a benchmark and write everything to one folder: report.md, results.json, figures."""
from __future__ import annotations

import os
import time

from .benchmark import run_benchmark, save_results, to_markdown
from .plots import auroc_bars, risk_coverage


def run_and_report(tables, out_dir: str, title: str, seed: int = 0, ceiling: float | None = None,
                   extra_md: str = "", verbose: bool = True, ablation: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    res = run_benchmark(tables, seed=seed, verbose=verbose, ablation=ablation)
    save_results(res, os.path.join(out_dir, "results.json"))

    auroc_bars(res["summary"], os.path.join(out_dir, "auroc.png"), ceiling=ceiling,
               title=f"{title}: which trust score finds the bad predictions?")
    first = next(iter(res["tasks"]))
    risk_coverage(res["tasks"][first]["curves"], os.path.join(out_dir, "risk_coverage.png"),
                  title=f"{title}: risk-coverage on held-out task '{first}'")

    md = [f"# {title}", "", to_markdown(res), extra_md, "",
          "![AUROC](auroc.png)", "", "![Risk-coverage](risk_coverage.png)", "",
          f"_Run time: {time.time() - t0:.0f} s, seed {seed}._", ""]
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(md))
    if verbose:
        print(res["summary"].round(3).to_string())
        if "ablation" in res:
            print(res["ablation"].to_string(index=False))
        print(f"wrote {out_dir}/report.md")
    return res
