import numpy as np

from st_auditor import Auditor
from st_auditor.benchmark import run_benchmark
from st_auditor.metrics import ranking_metrics
from st_auditor.router import route


def test_auditor_beats_random_on_unseen_organ(small_tables):
    *train, held = small_tables
    s = Auditor(max_rows=100_000, max_iter=150).fit(train).score(held)
    assert s.shape == (len(held.rows),) and np.isfinite(s).all()
    assert ranking_metrics(held.rows, s)["within_auroc"] > 0.53


def test_oracle_scores_give_oracle_routing(small_tables):
    t = small_tables[0]
    df = route(t, t.rows["err"].to_numpy()).set_index("method")
    assert np.isclose(df.loc["auditor_router", "mae"], df.loc["oracle_router", "mae"], rtol=1e-4)
    assert df.loc["oracle_router", "mae"] <= df["mae"].min() + 1e-9


def test_benchmark_runs_both_protocols(small_tables):
    r2 = run_benchmark(small_tables, verbose=False, auditor_kwargs={"max_rows": 30_000, "max_iter": 50})
    assert r2["protocol"] == "leave-one-task-out" and "auditor" in r2["summary"].index
    r1 = run_benchmark(small_tables[:1], verbose=False, auditor_kwargs={"max_rows": 30_000, "max_iter": 50})
    assert r1["protocol"] == "within-task"


def test_unknown_predictor_is_scored(small_tables):
    from st_auditor import build_audit_table, make_synthetic_task
    t = make_synthetic_task("new", n_patients=4, grid=12, n_genes=8, seed=9)
    ext = {"never_seen_model": t.Y.mean(0, keepdims=True).repeat(t.n_spots, 0)}
    tab = build_audit_table(t, ("ridge",), n_folds=4, external_preds=ext)
    s = Auditor(max_rows=30_000, max_iter=50).fit(small_tables).score(tab)
    assert np.isfinite(s).all()


def test_smoothing_stays_on_slide_and_averages(small_tables):
    from st_auditor.crossfit import smooth_over_neighbours
    t = small_tables[0]
    ones = np.ones(len(t.rows), dtype=np.float32)
    assert np.allclose(smooth_over_neighbours(t, ones, 6), 1.0)
    noisy = np.random.default_rng(0).normal(size=len(t.rows)).astype(np.float32)
    assert smooth_over_neighbours(t, noisy, 6).std() < noisy.std()


def test_rank_target_and_versions_all_run(small_tables):
    from st_auditor.benchmark import ABLATION
    *train, held = small_tables
    for kw in ABLATION.values():
        s = Auditor(max_rows=30_000, max_iter=50, **kw).fit(train).score(held)
        assert np.isfinite(s).all()
    a = Auditor(max_rows=30_000, max_iter=50)  # default = rank target
    assert a._target(train[0]).min() >= 0 and a._target(train[0]).max() <= 1


def test_weighted_router_with_oracle_scores(small_tables):
    t = small_tables[0]
    df = route(t, t.rows["err"].to_numpy(), temperature=1e-4).set_index("method")
    assert np.isclose(df.loc["auditor_weighted", "mae"], df.loc["oracle_router", "mae"], rtol=1e-3)
