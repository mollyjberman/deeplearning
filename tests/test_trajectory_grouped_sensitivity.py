import numpy as np
import pytest

from scripts.trajectory_grouped_sensitivity import (
    aggregate_cluster_errors,
    cluster_key,
    paired_cluster_bootstrap,
    point_metrics,
    split_sample_id,
)


def test_sample_id_parsing_preserves_colons_in_file_name():
    sample_id = "nested:file.h5:3:17"
    assert split_sample_id(sample_id) == ("nested:file.h5", 3, 17)
    assert cluster_key(sample_id) == "nested:file.h5:3"
    assert cluster_key(sample_id, "file") == "nested:file.h5"


def test_grouping_equal_weights_trajectories_not_windows():
    ids = ["a.h5:0:0", "a.h5:0:1", "a.h5:0:2", "a.h5:1:0"]
    errors = np.asarray([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [9.0, 5.0]])
    keys, grouped = aggregate_cluster_errors(ids, errors)
    assert keys.tolist() == ["a.h5:0", "a.h5:1"]
    np.testing.assert_allclose(grouped, [[1.0, 1.0], [9.0, 5.0]])
    assert point_metrics(grouped) == {"alpha": 5.0, "zeta": 3.0, "mean": 4.0}


def test_paired_bootstrap_direction_and_reproducibility():
    site = np.asarray([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    baseline = site + np.asarray([0.5, 1.0])
    first = paired_cluster_bootstrap(
        site,
        baseline,
        draws=500,
        rng=np.random.default_rng(7),
        confidence=95.0,
    )
    second = paired_cluster_bootstrap(
        site,
        baseline,
        draws=500,
        rng=np.random.default_rng(7),
        confidence=95.0,
    )
    assert first == second
    assert first["alpha"]["estimate"] == pytest.approx(0.5)
    assert first["zeta"]["estimate"] == pytest.approx(1.0)
    assert first["mean"]["estimate"] == pytest.approx(0.75)
    assert first["mean"]["ci_low"] > 0.0


def test_grouping_rejects_malformed_ids_and_shapes():
    with pytest.raises(ValueError, match="expected file:object_id:t0"):
        split_sample_id("missing-fields")
    with pytest.raises(ValueError, match="shape"):
        aggregate_cluster_errors(["a.h5:0:0"], np.ones((2, 2)))
