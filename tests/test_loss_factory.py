import pytest

from physics_jepa.losses import (
    LegacySIGRegLoss,
    PredictionOnlyLoss,
    SIGRegLoss,
    VICRegLoss,
    build_jepa_loss,
)


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("none", PredictionOnlyLoss),
        ("vicreg", VICRegLoss),
        ("legacy_sigreg", LegacySIGRegLoss),
        ("gaussian_matching", LegacySIGRegLoss),
        ("sigreg", SIGRegLoss),
    ],
)
def test_factory_builds_explicit_baselines(name, expected_type):
    assert isinstance(build_jepa_loss(name), expected_type)


def test_factory_defaults_to_vicreg():
    assert isinstance(build_jepa_loss(), VICRegLoss)
    assert isinstance(build_jepa_loss(None), VICRegLoss)


def test_factory_rejects_unknown_loss():
    with pytest.raises(ValueError, match="Unknown JEPA loss.*Supported losses"):
        build_jepa_loss("mystery_loss")


@pytest.mark.parametrize("num_slices", [0, -1])
def test_legacy_sigreg_rejects_nonpositive_slice_count(num_slices):
    with pytest.raises(ValueError, match="num_slices must be positive"):
        build_jepa_loss("legacy_sigreg", num_slices=num_slices)


def test_factory_propagates_coefficients():
    loss = build_jepa_loss(
        "vicreg",
        sim_coeff=2,
        std_coeff=40,
        cov_coeff=2,
    )
    assert loss.sim_coeff == 2
    assert loss.std_coeff == 40
    assert loss.cov_coeff == 2

    legacy = build_jepa_loss(
        "legacy_sigreg",
        sim_coeff=3,
        bcs_coeff=4,
        num_slices=17,
    )
    assert legacy.sim_coeff == 3
    assert legacy.bcs_coeff == 4
    assert legacy.num_slices == 17
