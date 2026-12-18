
import numpy as np
import pytest

from eeg_project.features.frequency import (
    FREQUENCY_BANDS,
    extract_bandpower_features,
)


@pytest.fixture
def synthetic_epochs():
    """Create reproducible synthetic EEG epochs."""

    rng = np.random.default_rng(42)

    return rng.normal(
        loc=0.0,
        scale=10.0,
        size=(10, 22, 1000),
    )


@pytest.fixture
def frequency_specific_epochs():
    """Create signals with distinct mu and beta frequency content."""

    sfreq = 250
    duration = 4.0

    time = np.arange(
        int(sfreq * duration)
    ) / sfreq

    epochs = np.zeros((2, 2, len(time)))

    # Trial 1: strong 10 Hz component (mu band).
    epochs[0, 0] = np.sin(2 * np.pi * 10 * time)
    epochs[0, 1] = np.sin(2 * np.pi * 10 * time)

    # Trial 2: strong 20 Hz component (beta band).
    epochs[1, 0] = np.sin(2 * np.pi * 20 * time)
    epochs[1, 1] = np.sin(2 * np.pi * 20 * time)

    return epochs, sfreq


# --------------------------------------------------
# OUTPUT SHAPE AND FEATURE NAMES
# --------------------------------------------------

def test_output_shape(synthetic_epochs):
    """Ensure feature dimensions match trials and channels."""

    features, feature_names = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
    )

    assert features.shape == (10, 22 * 2)
    assert len(feature_names) == 44


def test_output_is_two_dimensional(synthetic_epochs):
    """Ensure extracted features form a two-dimensional matrix."""

    features, _ = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
    )

    assert features.ndim == 2


def test_feature_names_follow_channel_band_order(synthetic_epochs):
    """Ensure feature names follow channel-first, band-second ordering."""

    _, feature_names = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
    )

    assert feature_names[:4] == [
        "channel_0_mu",
        "channel_0_beta",
        "channel_1_mu",
        "channel_1_beta",
    ]

    assert feature_names[-2:] == [
        "channel_21_mu",
        "channel_21_beta",
    ]


def test_default_frequency_bands():
    """Ensure the default mu and beta frequency bands are configured correctly."""

    assert FREQUENCY_BANDS == {
        "mu": (8.0, 13.0),
        "beta": (13.0, 30.0),
    }


def test_default_bands_are_used_when_none_provided(synthetic_epochs):
    """Ensure None selects the predefined frequency bands."""

    default_features, default_names = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
    )

    explicit_features, explicit_names = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
        bands=FREQUENCY_BANDS,
    )

    np.testing.assert_array_equal(
        default_features,
        explicit_features,
    )

    assert default_names == explicit_names


# --------------------------------------------------
# FREQUENCY-DOMAIN BEHAVIOUR
# --------------------------------------------------

def test_mu_band_detects_10hz_signal(frequency_specific_epochs):
    """Ensure a 10 Hz signal produces strong mu-band power."""

    epochs, sfreq = frequency_specific_epochs

    features, feature_names = extract_bandpower_features(
        epochs,
        sfreq=sfreq,
    )

    mu_index = feature_names.index("channel_0_mu")
    beta_index = feature_names.index("channel_0_beta")

    # First trial contains a 10 Hz sinusoid.
    assert features[0, mu_index] > features[0, beta_index]


def test_beta_band_detects_20hz_signal(frequency_specific_epochs):
    """Ensure a 20 Hz signal produces strong beta-band power."""

    epochs, sfreq = frequency_specific_epochs

    features, feature_names = extract_bandpower_features(
        epochs,
        sfreq=sfreq,
    )

    mu_index = feature_names.index("channel_0_mu")
    beta_index = feature_names.index("channel_0_beta")

    # Second trial contains a 20 Hz sinusoid.
    assert features[1, beta_index] > features[1, mu_index]


def test_mu_power_differs_between_frequency_conditions(
    frequency_specific_epochs,
):
    """Ensure mu power responds differently to 10 Hz and 20 Hz signals."""

    epochs, sfreq = frequency_specific_epochs

    features, feature_names = extract_bandpower_features(
        epochs,
        sfreq=sfreq,
    )

    mu_index = feature_names.index("channel_0_mu")

    assert features[0, mu_index] > features[1, mu_index]


def test_beta_power_differs_between_frequency_conditions(
    frequency_specific_epochs,
):
    """Ensure beta power responds differently to 10 Hz and 20 Hz signals."""

    epochs, sfreq = frequency_specific_epochs

    features, feature_names = extract_bandpower_features(
        epochs,
        sfreq=sfreq,
    )

    beta_index = feature_names.index("channel_0_beta")

    assert features[1, beta_index] > features[0, beta_index]


def test_feature_extraction_is_consistent_across_channels(
    frequency_specific_epochs,
):
    """Ensure identical channel signals produce identical features."""

    epochs, sfreq = frequency_specific_epochs

    features, _ = extract_bandpower_features(
        epochs,
        sfreq=sfreq,
    )

    np.testing.assert_allclose(
        features[:, 0:2],
        features[:, 2:4],
    )


# --------------------------------------------------
# CUSTOM FREQUENCY BANDS
# --------------------------------------------------

def test_custom_frequency_bands(synthetic_epochs):
    """Ensure custom frequency bands can be provided."""

    custom_bands = {
        "theta": (4.0, 8.0),
        "alpha": (8.0, 12.0),
        "gamma": (30.0, 45.0),
    }

    features, feature_names = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
        bands=custom_bands,
    )

    assert features.shape == (10, 22 * 3)
    assert len(feature_names) == 66

    assert feature_names[:3] == [
        "channel_0_theta",
        "channel_0_alpha",
        "channel_0_gamma",
    ]


def test_custom_band_feature_names(synthetic_epochs):
    """Ensure custom band names are preserved in feature names."""

    custom_bands = {
        "low_frequency": (4.0, 8.0),
    }

    _, feature_names = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
        bands=custom_bands,
    )

    assert feature_names[0] == "channel_0_low_frequency"


# --------------------------------------------------
# LOG TRANSFORMATION
# --------------------------------------------------

def test_log_transform_changes_feature_values(synthetic_epochs):
    """Ensure log transformation changes extracted power values."""

    log_features, _ = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
        log_transform=True,
    )

    raw_features, _ = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
        log_transform=False,
    )

    assert not np.allclose(
        log_features,
        raw_features,
    )


def test_log_transform_returns_finite_values(synthetic_epochs):
    """Ensure log-transformed features remain finite."""

    features, _ = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
        log_transform=True,
    )

    assert np.isfinite(features).all()


def test_without_log_transform_returns_non_negative_power(
    synthetic_epochs,
):
    """Ensure untransformed band power is non-negative."""

    features, _ = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
        log_transform=False,
    )

    assert np.all(features >= 0)


def test_zero_signal_with_log_transform():
    """Ensure zero signals produce finite log-transformed features."""

    epochs = np.zeros((3, 4, 1000))

    features, _ = extract_bandpower_features(
        epochs,
        sfreq=250,
        log_transform=True,
    )

    assert np.isfinite(features).all()
    assert np.all(features == -12.0)


def test_zero_signal_without_log_transform():
    """Ensure zero signals produce zero band power without log transformation."""

    epochs = np.zeros((3, 4, 1000))

    features, _ = extract_bandpower_features(
        epochs,
        sfreq=250,
        log_transform=False,
    )

    np.testing.assert_array_equal(
        features,
        np.zeros((3, 8)),
    )


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def test_reproducibility(synthetic_epochs):
    """Ensure identical input produces identical features."""

    features_1, names_1 = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
    )

    features_2, names_2 = extract_bandpower_features(
        synthetic_epochs,
        sfreq=250,
    )

    np.testing.assert_array_equal(
        features_1,
        features_2,
    )

    assert names_1 == names_2


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def test_rejects_invalid_epoch_dimensions():
    """Reject input that is not three-dimensional."""

    with pytest.raises(ValueError, match="shape"):
        extract_bandpower_features(
            np.zeros((22, 1000)),
            sfreq=250,
        )


@pytest.mark.parametrize(
    "shape",
    [
        (0, 22, 1000),
        (10, 0, 1000),
        (10, 22, 0),
    ],
)
def test_rejects_empty_epoch_dimensions(shape):
    """Reject arrays containing empty dimensions."""

    with pytest.raises(ValueError, match="dimensions"):
        extract_bandpower_features(
            np.zeros(shape),
            sfreq=250,
        )


def test_rejects_non_finite_epoch_values():
    """Reject EEG data containing NaN values."""

    epochs = np.ones((3, 4, 1000))
    epochs[0, 0, 100] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        extract_bandpower_features(
            epochs,
            sfreq=250,
        )


@pytest.mark.parametrize(
    "sfreq",
    [0, -250, np.inf, np.nan],
)
def test_rejects_invalid_sampling_frequency(sfreq):
    """Reject non-positive or non-finite sampling frequencies."""

    with pytest.raises(ValueError, match="Sampling frequency"):
        extract_bandpower_features(
            np.zeros((3, 4, 1000)),
            sfreq=sfreq,
        )


@pytest.mark.parametrize(
    "nperseg",
    [0, -1, 1.5, True],
)
def test_rejects_invalid_nperseg(nperseg):
    """Require nperseg to be a positive integer."""

    with pytest.raises(ValueError, match="nperseg"):
        extract_bandpower_features(
            np.zeros((3, 4, 1000)),
            sfreq=250,
            nperseg=nperseg,
        )


def test_rejects_nperseg_larger_than_epoch():
    """Reject Welch segments longer than the available epoch."""

    with pytest.raises(ValueError, match="cannot exceed"):
        extract_bandpower_features(
            np.zeros((3, 4, 100)),
            sfreq=250,
            nperseg=256,
        )


@pytest.mark.parametrize(
    "noverlap",
    [-1, 256, 1.5, True],
)
def test_rejects_invalid_noverlap(noverlap):
    """Require noverlap to be an integer within the valid range."""

    with pytest.raises(ValueError, match="noverlap"):
        extract_bandpower_features(
            np.zeros((3, 4, 1000)),
            sfreq=250,
            noverlap=noverlap,
        )


def test_rejects_invalid_log_transform():
    """Require log_transform to be Boolean."""

    with pytest.raises(ValueError, match="log_transform"):
        extract_bandpower_features(
            np.zeros((3, 4, 1000)),
            sfreq=250,
            log_transform="yes",
        )


@pytest.mark.parametrize(
    "epsilon",
    [0, -1, np.inf, np.nan],
)
def test_rejects_invalid_epsilon(epsilon):
    """Require epsilon to be finite and positive."""

    with pytest.raises(ValueError, match="epsilon"):
        extract_bandpower_features(
            np.zeros((3, 4, 1000)),
            sfreq=250,
            epsilon=epsilon,
        )


@pytest.mark.parametrize(
    "bands",
    [
        {},
        [],
        None,
    ],
)
def test_rejects_empty_or_invalid_band_definitions(bands):
    """Reject empty or incorrectly typed frequency-band definitions."""

    if bands is None:
        # None intentionally selects the default frequency bands.
        return

    with pytest.raises(ValueError, match="bands"):
        extract_bandpower_features(
            np.zeros((3, 4, 1000)),
            sfreq=250,
            bands=bands,
        )


@pytest.mark.parametrize(
    "bands",
    [
        {"": (8.0, 13.0)},
        {"mu": (8.0,)},
        {"mu": (8.0, 13.0, 15.0)},
        {"mu": (13.0, 8.0)},
        {"mu": (-1.0, 13.0)},
        {"mu": (8.0, 126.0)},
        {"mu": (np.nan, 13.0)},
        {"mu": (8.0, np.inf)},
    ],
)
def test_rejects_invalid_frequency_bands(bands):
    """Reject invalid frequency-band names and boundaries."""

    with pytest.raises(ValueError):
        extract_bandpower_features(
            np.zeros((3, 4, 1000)),
            sfreq=250,
            bands=bands,
        )


def test_rejects_frequency_band_with_insufficient_bins():
    """Reject bands containing fewer than two Welch frequency bins."""

    epochs = np.zeros((3, 4, 1000))

    with pytest.raises(ValueError, match="fewer than two"):
        extract_bandpower_features(
            epochs,
            sfreq=250,
            bands={
                "narrow": (10.0, 10.1),
            },
            nperseg=256,
        )
