import warnings

import pytest

from st_auditor import build_audit_table, make_synthetic_task

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def small_task():
    return make_synthetic_task("tiny", n_patients=4, grid=10, n_genes=8, seed=1)


@pytest.fixture(scope="session")
def small_tables():
    tasks = [make_synthetic_task(f"o{i}", n_patients=5, grid=16, n_genes=16, seed=i) for i in range(3)]
    return [build_audit_table(t, ("ridge", "ridge_context", "knn"), n_folds=5) for t in tasks]
