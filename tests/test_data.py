import numpy as np
import pytest

from st_auditor import STTask, load_task, save_task


def test_shapes_validated():
    with pytest.raises(ValueError):
        STTask("bad", np.zeros((5, 3)), np.zeros((4, 2)), np.zeros((5, 2)),
               np.zeros(5), np.zeros(5), ["a", "b"])


def test_neighbors_stay_on_slide(small_task):
    nbr = small_task.spatial_neighbors(6)
    assert nbr.shape == (small_task.n_spots, 6)
    assert (small_task.slide[nbr] == small_task.slide[:, None]).all()
    assert (nbr != np.arange(small_task.n_spots)[:, None]).all()  # grids are big enough to never pad


def test_roundtrip(tmp_path, small_task):
    p = tmp_path / "t.npz"
    save_task(small_task, str(p))
    t2 = load_task(str(p))
    assert t2.name == small_task.name and t2.genes == small_task.genes
    np.testing.assert_allclose(t2.Y, small_task.Y)
