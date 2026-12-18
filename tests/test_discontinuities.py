
import numpy as np
import pytest

from eeg_project.preprocessing.discontinuities import (
    detect_recording_discontinuities,
)


@pytest.fixture
def synthetic_recording():
    """Create synthetic EEG and EOG data with known discontinuities."""

    rng = np.random.default_rng(42)

    eeg_data = rng.normal(
        loc=0.0,
        scale=20.0,
        size=(22, 1000),
    )

    eog_data = rng.normal(
        loc=0.0,
        scale=20.0,
        size=(3, 1000),
    )

    # Insert two simultaneous flat intervals.
    eeg_data[:, 200:210] = -1600.0
    eog_data[:, 200:210] = -16000.0

    eeg_data[:, 700:715] = -1600.0
    eog_data[:, 700:715] = -16000.0

    return eeg_data, eog_data


def test_detects_simultaneous_discontinuities(synthetic_recording):
    """Detect intervals where all EEG and EOG channels are flat."""

    eeg_data, eog_data = synthetic_recording

    discontinuity_mask, valid_mask = detect_recording_discontinuities(
        eeg_data,
        eog_data,
    )

    expected_mask = np.zeros(1000, dtype=bool)
    expected_mask[200:210] = True
    expected_mask[700:715] = True

    np.testing.assert_array_equal(
        discontinuity_mask,
        expected_mask,
    )

    np.testing.assert_array_equal(
        valid_mask,
        ~expected_mask,
    )


def test_masks_are_complementary(synthetic_recording):
    """Ensure every sample is either valid or invalid, never both."""

    eeg_data, eog_data = synthetic_recording

    discontinuity_mask, valid_mask = detect_recording_discontinuities(
        eeg_data,
        eog_data,
    )

    assert np.all(discontinuity_mask != valid_mask)
    assert np.all(discontinuity_mask | valid_mask)


def test_detects_discontinuity_at_recording_start():
    """Detect a discontinuity beginning at the first sample."""

    eeg_data = np.zeros((22, 100))
    eog_data = np.zeros((3, 100))

    eeg_data[:, :5] = -1600.0
    eog_data[:, :5] = -16000.0

    discontinuity_mask, _ = detect_recording_discontinuities(
        eeg_data,
        eog_data,
    )

    assert np.all(discontinuity_mask[:5])
    assert not np.any(discontinuity_mask[5:])


def test_detects_discontinuity_at_recording_end():
    """Detect a discontinuity extending to the final sample."""

    eeg_data = np.zeros((22, 100))
    eog_data = np.zeros((3, 100))

    eeg_data[:, -5:] = -1600.0
    eog_data[:, -5:] = -16000.0

    discontinuity_mask, _ = detect_recording_discontinuities(
        eeg_data,
        eog_data,
    )

    assert not np.any(discontinuity_mask[:-5])
    assert np.all(discontinuity_mask[-5:])


def test_requires_all_eeg_channels_to_match():
    """Do not detect a discontinuity if one EEG channel differs."""

    eeg_data = np.full((22, 100), -1600.0)
    eog_data = np.full((3, 100), -16000.0)

    eeg_data[0, 50] = 0.0

    discontinuity_mask, _ = detect_recording_discontinuities(
        eeg_data,
        eog_data,
    )

    assert not discontinuity_mask[50]


def test_requires_all_eog_channels_to_match():
    """Do not detect a discontinuity if one EOG channel differs."""

    eeg_data = np.full((22, 100), -1600.0)
    eog_data = np.full((3, 100), -16000.0)

    eog_data[0, 50] = 0.0

    discontinuity_mask, _ = detect_recording_discontinuities(
        eeg_data,
        eog_data,
    )

    assert not discontinuity_mask[50]


def test_requires_eeg_and_eog_to_match_simultaneously():
    """Do not detect a discontinuity when flat intervals do not overlap."""

    eeg_data = np.zeros((22, 100))
    eog_data = np.zeros((3, 100))

    eeg_data[:, 10:20] = -1600.0
    eog_data[:, 20:30] = -16000.0

    discontinuity_mask, _ = detect_recording_discontinuities(
        eeg_data,
        eog_data,
    )

    assert not np.any(discontinuity_mask)


def test_respects_absolute_tolerance():
    """Allow small deviations within the configured tolerance."""

    eeg_data = np.full((22, 100), -1600.005)
    eog_data = np.full((3, 100), -16000.005)

    discontinuity_mask, _ = detect_recording_discontinuities(
        eeg_data,
        eog_data,
        atol=0.01,
    )

    assert np.all(discontinuity_mask)


def test_values_outside_tolerance_are_not_detected():
    """Reject flat values outside the configured tolerance."""

    eeg_data = np.full((22, 100), -1600.02)
    eog_data = np.full((3, 100), -16000.02)

    discontinuity_mask, _ = detect_recording_discontinuities(
        eeg_data,
        eog_data,
        atol=0.01,
    )

    assert not np.any(discontinuity_mask)


def test_custom_flat_values():
    """Support alternative expected EEG and EOG flat values."""

    eeg_data = np.full((4, 100), -100.0)
    eog_data = np.full((2, 100), -500.0)

    discontinuity_mask, valid_mask = detect_recording_discontinuities(
        eeg_data,
        eog_data,
        eeg_flat_value=-100.0,
        eog_flat_value=-500.0,
    )

    assert np.all(discontinuity_mask)
    assert not np.any(valid_mask)


@pytest.mark.parametrize(
    "eeg_data,eog_data",
    [
        (np.zeros(100), np.zeros((3, 100))),
        (np.zeros((22, 100)), np.zeros(100)),
        (np.zeros((22, 100, 1)), np.zeros((3, 100))),
    ],
)
def test_rejects_invalid_dimensions(eeg_data, eog_data):
    """Reject inputs that are not two-dimensional."""

    with pytest.raises(ValueError):
        detect_recording_discontinuities(eeg_data, eog_data)


def test_rejects_empty_eeg_channels():
    """Reject EEG data without channels."""

    eeg_data = np.zeros((0, 100))
    eog_data = np.zeros((3, 100))

    with pytest.raises(ValueError):
        detect_recording_discontinuities(eeg_data, eog_data)


def test_rejects_empty_eog_channels():
    """Reject EOG data without channels."""

    eeg_data = np.zeros((22, 100))
    eog_data = np.zeros((0, 100))

    with pytest.raises(ValueError):
        detect_recording_discontinuities(eeg_data, eog_data)


def test_rejects_different_sample_counts():
    """Require EEG and EOG recordings to have equal sample counts."""

    eeg_data = np.zeros((22, 100))
    eog_data = np.zeros((3, 99))

    with pytest.raises(ValueError):
        detect_recording_discontinuities(eeg_data, eog_data)


def test_rejects_empty_samples():
    """Reject recordings without samples."""

    eeg_data = np.zeros((22, 0))
    eog_data = np.zeros((3, 0))

    with pytest.raises(ValueError):
        detect_recording_discontinuities(eeg_data, eog_data)


def test_rejects_negative_tolerance():
    """Reject negative absolute tolerance values."""

    eeg_data = np.zeros((22, 100))
    eog_data = np.zeros((3, 100))

    with pytest.raises(ValueError):
        detect_recording_discontinuities(
            eeg_data,
            eog_data,
            atol=-0.01,
        )
