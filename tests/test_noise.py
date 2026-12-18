
import numpy as np
import pytest

from eeg_project.preprocessing.noise import add_gaussian_noise


@pytest.fixture
def synthetic_epochs():
    """Generate reproducible synthetic EEG epochs."""

    rng = np.random.default_rng(42)

    return rng.normal(
        loc=0.0,
        scale=10.0,
        size=(5, 22, 1000),
    )


def test_output_shape(synthetic_epochs):
    """Ensure noise addition preserves the input shape."""

    noisy_epochs = add_gaussian_noise(
        synthetic_epochs,
        snr_db=10,
        random_state=42,
    )

    assert noisy_epochs.shape == synthetic_epochs.shape


@pytest.mark.parametrize("snr_db", [20, 10, 5, 0])
def test_achieved_snr(synthetic_epochs, snr_db):
    """Verify that generated noise achieves the requested SNR."""

    noisy_epochs = add_gaussian_noise(
        synthetic_epochs,
        snr_db=snr_db,
        random_state=42,
    )

    noise = noisy_epochs - synthetic_epochs

    signal_centered = (
        synthetic_epochs
        - synthetic_epochs.mean(
            axis=-1,
            keepdims=True,
        )
    )

    signal_power = np.mean(
        signal_centered ** 2,
        axis=-1,
    )

    noise_power = np.mean(
        noise ** 2,
        axis=-1,
    )

    achieved_snr = 10 * np.log10(
        signal_power / noise_power
    )

    np.testing.assert_allclose(
        achieved_snr,
        snr_db,
        atol=1e-8,
    )


def test_reproducibility(synthetic_epochs):
    """Ensure identical seeds produce identical noise."""

    result_1 = add_gaussian_noise(
        synthetic_epochs,
        snr_db=10,
        random_state=42,
    )

    result_2 = add_gaussian_noise(
        synthetic_epochs,
        snr_db=10,
        random_state=42,
    )

    np.testing.assert_array_equal(result_1, result_2)


def test_different_random_seeds(synthetic_epochs):
    """Ensure different seeds produce different noise."""

    result_1 = add_gaussian_noise(
        synthetic_epochs,
        snr_db=10,
        random_state=42,
    )

    result_2 = add_gaussian_noise(
        synthetic_epochs,
        snr_db=10,
        random_state=123,
    )

    assert not np.array_equal(result_1, result_2)


def test_zero_variance_channels():
    """Ensure zero-variance channels remain unchanged."""

    epochs = np.zeros((2, 3, 100))

    noisy_epochs = add_gaussian_noise(
        epochs,
        snr_db=10,
        random_state=42,
    )

    np.testing.assert_array_equal(
        noisy_epochs,
        epochs,
    )


def test_input_shape_validation():
    """Reject invalid input dimensions."""

    with pytest.raises(ValueError):
        add_gaussian_noise(
            np.zeros((100, 100)),
            snr_db=10,
        )


def test_non_finite_input():
    """Reject input containing NaN values."""

    epochs = np.ones((2, 3, 100))
    epochs[0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        add_gaussian_noise(
            epochs,
            snr_db=10,
        )


@pytest.mark.parametrize(
    "snr_db",
    [-1, np.inf, np.nan, "invalid"],
)
def test_invalid_snr(synthetic_epochs, snr_db):
    """Reject invalid SNR values."""

    with pytest.raises(ValueError):
        add_gaussian_noise(
            synthetic_epochs,
            snr_db=snr_db,
        )
