import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from physics_jepa.diagnostics import (
    CovarianceAccumulator,
    coordinate_std,
    covariance_matrix,
    covariance_offdiag_ratio,
    effective_rank_rankme,
    heldout_epps_pulley,
    numerical_rank,
    participation_ratio,
    prediction_mse,
    singular_values,
    stable_condition_number,
    summarize_embeddings,
    temporal_differences,
    to_records,
    transition_differences,
)


def test_covariance_accumulator_matches_direct_batched_statistics():
    values = torch.randn(37, 5, generator=torch.Generator().manual_seed(40))
    accumulator = CovarianceAccumulator()
    accumulator.update(values[:11]).update(values[11:29]).update(values[29:])

    torch.testing.assert_close(accumulator.mean(), values.double().mean(0))
    torch.testing.assert_close(
        accumulator.covariance(), torch.cov(values.double().T)
    )
    torch.testing.assert_close(covariance_matrix(values), accumulator.covariance())


def test_coordinate_and_covariance_diagnostics_detect_collapse_and_redundancy():
    generator = torch.Generator().manual_seed(41)
    independent = torch.randn(4096, 6, generator=generator)
    collapsed = torch.zeros_like(independent)
    duplicated = independent[:, :1].repeat(1, 6)

    assert coordinate_std(collapsed).max() == 0
    assert coordinate_std(independent).min() > 0.9
    assert covariance_offdiag_ratio(duplicated) > 0.8
    assert covariance_offdiag_ratio(independent) < 0.1


def test_rank_diagnostics_order_full_low_rank_and_collapsed_samples():
    generator = torch.Generator().manual_seed(42)
    full = torch.randn(2048, 8, generator=generator)
    low_rank = full[:, :1].repeat(1, 8)
    collapsed = torch.zeros_like(full)

    assert numerical_rank(full) == 8
    assert numerical_rank(low_rank) == 1
    assert numerical_rank(collapsed) == 0
    assert effective_rank_rankme(full) > effective_rank_rankme(low_rank)
    assert participation_ratio(full) > participation_ratio(low_rank)
    assert stable_condition_number(full) < 2
    assert torch.isinf(stable_condition_number(collapsed))


def test_singular_values_match_raw_matrix_and_offer_centered_spectrum():
    values = torch.randn(31, 4, generator=torch.Generator().manual_seed(43)).double()
    torch.testing.assert_close(singular_values(values), torch.linalg.svdvals(values))
    torch.testing.assert_close(
        singular_values(values, center=True),
        torch.linalg.svdvals(values - values.mean(0)),
    )


def test_rankme_uses_raw_embedding_singular_values_not_covariance_values():
    values = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    raw_spectrum = torch.linalg.svdvals(values.double())
    probabilities = raw_spectrum / raw_spectrum.sum()
    expected = torch.exp(-(probabilities * probabilities.log()).sum())
    torch.testing.assert_close(effective_rank_rankme(values), expected)


def test_heldout_epps_pulley_is_fixed_and_detects_non_gaussian_collapse():
    gaussian = torch.randn(4096, 6, generator=torch.Generator().manual_seed(44))
    collapsed = torch.zeros_like(gaussian)
    kwargs = {"num_slices": 32, "slice_chunk_size": 8, "seed": 99}

    first = heldout_epps_pulley(gaussian, **kwargs)
    second = heldout_epps_pulley(gaussian, **kwargs)

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert first < heldout_epps_pulley(collapsed, **kwargs)


def test_temporal_differences_preserve_channels_and_known_changes():
    latents = torch.zeros(2, 3, 4, 2, 2)
    latents[:, :, 1] = 1
    latents[:, :, 2] = 3
    latents[:, :, 3] = 6
    differences = temporal_differences(latents)

    assert differences.shape == (2 * 3 * 2 * 2, 3)
    assert set(differences[:, 0].tolist()) == {1.0, 2.0, 3.0}
    with pytest.raises(ValueError, match="at least two latent frames"):
        temporal_differences(latents[:, :, :1])


def test_transition_differences_and_prediction_mse():
    context = torch.zeros(2, 3, 1, 2, 2)
    target = torch.full_like(context, 2)
    prediction = torch.full_like(context, 1)

    changes = transition_differences(context, target)
    assert changes.shape == (8, 3)
    assert torch.equal(changes, torch.full_like(changes, 2))
    torch.testing.assert_close(
        prediction_mse(prediction, target), torch.tensor(1.0, dtype=torch.float64)
    )


def test_summary_is_json_ready_and_records_have_required_schema():
    values = torch.randn(64, 4, generator=torch.Generator().manual_seed(45))
    summary = summarize_embeddings(values, num_slices=8)
    records = to_records(
        summary,
        method="global-local",
        seed=7,
        split="val",
        checkpoint="epoch-2.pt",
        step=100,
    )

    json.dumps(summary)
    assert summary["num_samples"] == 64
    assert len(summary["singular_values"]) == 4
    assert len(summary["covariance_singular_values"]) == 4
    assert records
    assert set(records[0]) == {
        "method", "seed", "split", "checkpoint", "step", "metric", "value"
    }
    assert all(record["split"] == "val" for record in records)


def test_cli_reads_embeddings_and_does_not_require_labels(tmp_path):
    artifact = tmp_path / "embeddings.npz"
    output = tmp_path / "diagnostics.json"
    np.savez_compressed(artifact, X_val=np.arange(60).reshape(15, 4))

    subprocess.run(
        [
            sys.executable,
            "scripts/compute_diagnostics.py",
            str(artifact),
            "--output",
            str(output),
            "--method",
            "test",
            "--seed",
            "1",
            "--split",
            "val",
            "--checkpoint",
            "checkpoint.pt",
            "--step",
            "10",
            "--num-slices",
            "4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(output.read_text())
    assert payload["embedding_key"] == "X_val"
    assert payload["summary"]["num_samples"] == 15
