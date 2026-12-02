import numpy as np

from st_auditor import DESCRIPTORS, build_audit_table


def test_table_complete_and_clean(small_task):
    tab = build_audit_table(small_task, ("ridge", "knn"), n_folds=4)
    n, g = small_task.Y.shape
    assert len(tab.rows) == n * g * 2
    assert not tab.rows[DESCRIPTORS + ["err"]].isna().any().any()
    # every (spot, gene, predictor) appears exactly once
    assert not tab.rows.duplicated(["spot", "gene", "predictor"]).any()
    for nm in ("ridge", "knn"):
        assert np.isfinite(tab.preds[nm]).all()


def test_folds_are_patient_level(small_task):
    tab = build_audit_table(small_task, ("ridge",), n_folds=4)
    for p in small_task.patients:
        assert len(np.unique(tab.spot_fold[small_task.patient == p])) == 1


def test_error_is_out_of_fold(small_task):
    """A model scored on its own training data would look far better than this."""
    tab = build_audit_table(small_task, ("knn",), n_folds=4)
    assert tab.rows["err"].mean() > 0.3


def test_external_predictions(small_task):
    ext = {"my_model": small_task.Y.mean(0, keepdims=True).repeat(small_task.n_spots, 0)}
    tab = build_audit_table(small_task, ("ridge",), n_folds=4, external_preds=ext)
    assert set(tab.rows["predictor"].astype(str)) == {"ridge", "my_model"}
