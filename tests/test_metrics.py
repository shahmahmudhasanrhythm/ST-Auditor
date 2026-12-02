import numpy as np
import pandas as pd

from st_auditor.metrics import ranking_metrics, risk_coverage_curve, selective_correlation


def _rows(n=2000, g=5, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n * g)
    pred = y + rng.normal(size=n * g)
    return pd.DataFrame({"gene": np.tile(np.arange(g), n), "predictor": pd.Categorical(["m"] * (n * g)),
                         "y": y, "pred": pred, "err": np.abs(y - pred)})


def test_perfect_random_reversed():
    r = _rows()
    perfect = ranking_metrics(r, r["err"].to_numpy())
    assert perfect["within_auroc"] > 0.99 and perfect["aurc_gain"] > 0.99
    rand = ranking_metrics(r, np.random.default_rng(1).random(len(r)))
    assert abs(rand["within_auroc"] - 0.5) < 0.03 and abs(rand["aurc_gain"]) < 0.05
    rev = ranking_metrics(r, -r["err"].to_numpy())
    assert rev["within_auroc"] < 0.01


def test_constant_score_is_random():
    r = _rows()
    m = ranking_metrics(r, np.zeros(len(r)))
    assert abs(m["within_auroc"] - 0.5) < 0.03


def test_keeping_trusted_spots_reduces_error():
    r = _rows()
    s = selective_correlation(r, r["err"].to_numpy())
    assert s["err_top50"] < 0.5
    cov, curve = risk_coverage_curve(r, r["err"].to_numpy())
    assert np.all(np.diff(curve) >= -1e-9) and abs(curve[-1] - 1) < 1e-6


def test_paired_bootstrap():
    from st_auditor.metrics import paired_bootstrap
    rng = np.random.default_rng(0)
    a = rng.normal(0.1, 0.05, 200)
    ci = paired_bootstrap(a, np.zeros(200))
    assert ci["lo"] > 0 and ci["lo"] < ci["diff"] < ci["hi"]
    same = paired_bootstrap(a, a)
    assert same["diff"] == 0
