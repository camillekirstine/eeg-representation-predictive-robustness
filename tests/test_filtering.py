
import numpy as np
import pandas as pd
import pytest

from eeg_project.preprocessing.filtering import filter_valid_segments


@pytest.fixture
def synthetic_recording():
    """Create EEG data containing two valid segments and one gap."""

    sfreq = 250
    n_samples = 5000

    rng = np.random.default_rng(42)

    eeg_data = rng.normal(
        loc=0.0,
        scale=10.0,
        size=(22, n_samples),
    )

    valid_mask = np.ones(n_samples, dtype=bool)

    # Simulate a recording discontinuity.
    valid_mask[2000:2100] = False

    return eeg_data, sfreq, valid_mask


def test_output_shapes(synthetic_recording):
    """Ensure filtering preserves the original data dimensions."""

    eeg_data, sfreq, valid_mask = synthetic_recording

    filtered_data, filtered_mask, segment_info = filter_valid_segments(
        eeg_data,
        sfreq,
        valid_mask,
        frequency_range=(8, 30),
    )

    assert filtered_data.shape == eeg_data.shape
    assert filtered_mask.shape == valid_mask.shape
    assert isinstance(segment_info, pd.DataFrame)


def test_identifies_continuous_segments(synthetic_recording):
    """Identify valid segments on either side of a discontinuity."""

    eeg_data, sfreq, valid_mask = synthetic_recording

    _, _, segment_info = filter_valid_segments(
        eeg_data,
        sfreq,
        valid_mask,
        frequency_range=(8, 30),
    )

    assert len(segment_info) == 2

    assert segment_info["segment_start"].tolist() == [
        0,
        2100,
    ]

    assert segment_info["segment_end"].tolist() == [
        2000,
        5000,
    ]


def test_applies_edge_guards(synthetic_recording):
    """Exclude the configured edge guard from each segment."""

    eeg_data, sfreq, valid_mask = synthetic_recording

    _, filtered_mask, _ = filter_valid_segments(
        eeg_data,
        sfreq,
        valid_mask,
        frequency_range=(8, 30),
        edge_guard_seconds=1.0,
    )

    expected_mask = np.zeros(5000, dtype=bool)

    # Segment 1: samples 0:2000, with 250 samples excluded at each end.
    expected_mask[250:1750] = True

    # Segment 2: samples 2100:5000, with 250 samples excluded at each end.
    expected_mask[2350:4750] = True

    np.testing.assert_array_equal(
        filtered_mask,
        expected_mask,
    )


def test_discontinuity_samples_remain_excluded(synthetic_recording):
    """Ensure discontinuity samples are never retained."""

    eeg_data, sfreq, valid_mask = synthetic_recording

    _, filtered_mask, _ = filter_valid_segments(
        eeg_data,
        sfreq,
        valid_mask,
        frequency_range=(8, 30),
    )

    assert not np.any(filtered_mask[2000:2100])


def test_excluded_samples_are_nan(synthetic_recording):
    """Ensure invalid and edge-guard samples contain NaN values."""

    eeg_data, sfreq, valid_mask = synthetic_recording

    filtered_data, filtered_mask, _ = filter_valid_segments(
        eeg_data,
        sfreq,
        valid_mask,
        frequency_range=(8, 30),
    )

    assert np.isnan(filtered_data[:, ~filtered_mask]).all()
    assert np.isfinite(filtered_data[:, filtered_mask]).all()


def test_retained_samples_match_segment_metadata(synthetic_recording):
    """Verify retained boundaries and sample counts."""

    eeg_data, sfreq, valid_mask = synthetic_recording

    _, filtered_mask, segment_info = filter_valid_segments(
        eeg_data,
        sfreq,
        valid_mask,
        frequency_range=(8, 30),
    )

    assert segment_info["retained_start"].tolist() == [
        250,
        2350,
    ]

    assert segment_info["retained_end"].tolist() == [
        1750,
        4750,
    ]

    assert segment_info["retained_samples"].tolist() == [
        1500,
        2400,
    ]

    assert filtered_mask.sum() == segment_info[
        "retained_samples"
    ].sum()


def test_segment_metadata_status(synthetic_recording):
    """Ensure successfully filtered segments are labelled correctly."""

    eeg_data, sfreq, valid_mask = synthetic_recording

    _, _, segment_info = filter_valid_segments(
        eeg_data,
        sfreq,
        valid_mask,
        frequency_range=(8, 30),
    )

    assert segment_info["status"].tolist() == [
        "filtered",
        "filtered",
    ]


def test_zero_edge_guard():
    """Retain all samples when no edge guard is requested."""

    eeg_data = np.random.default_rng(42).normal(
        size=(4, 1000),
    )

    valid_mask = np.ones(1000, dtype=bool)

    _, filtered_mask, segment_info = filter_valid_segments(
        eeg_data,
        sfreq=250,
        valid_mask=valid_mask,
        frequency_range=(8, 30),
        edge_guard_seconds=0,
    )

    assert filtered_mask.all()
    assert segment_info.iloc[0]["retained_samples"] == 1000


def test_excludes_segment_when_edge_guards_overlap():
    """Exclude a segment when edge guards leave no samples."""

    eeg_data = np.random.default_rng(42).normal(
        size=(4, 400),
    )

    valid_mask = np.ones(400, dtype=bool)

    _, filtered_mask, segment_info = filter_valid_segments(
        eeg_data,
        sfreq=250,
        valid_mask=valid_mask,
        frequency_range=(8, 30),
        edge_guard_seconds=1.0,
    )

    assert not filtered_mask.any()

    assert segment_info.iloc[0]["status"] == "excluded_edge_guard"
    assert segment_info.iloc[0]["retained_samples"] == 0
    assert pd.isna(segment_info.iloc[0]["retained_start"])
    assert pd.isna(segment_info.iloc[0]["retained_end"])


def test_rejects_non_2d_eeg():
    """Reject EEG data that is not two-dimensional."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros(1000),
            250,
            np.ones(1000, dtype=bool),
            (8, 30),
        )


def test_rejects_empty_eeg():
    """Reject EEG data without channels or samples."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((0, 1000)),
            250,
            np.ones(1000, dtype=bool),
            (8, 30),
        )


def test_rejects_non_1d_valid_mask():
    """Reject multidimensional validity masks."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            250,
            np.ones((2, 500), dtype=bool),
            (8, 30),
        )


def test_rejects_non_boolean_valid_mask():
    """Require a Boolean validity mask."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            250,
            np.ones(1000, dtype=int),
            (8, 30),
        )


def test_rejects_mismatched_mask_length():
    """Require the mask length to match the EEG sample count."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            250,
            np.ones(999, dtype=bool),
            (8, 30),
        )


@pytest.mark.parametrize(
    "sfreq",
    [0, -250, np.inf, np.nan],
)
def test_rejects_invalid_sampling_frequency(sfreq):
    """Reject non-positive or non-finite sampling frequencies."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            sfreq,
            np.ones(1000, dtype=bool),
            (8, 30),
        )


@pytest.mark.parametrize(
    "frequency_range",
    [
        (8,),
        (8, 30, 40),
        (0, 30),
        (-1, 30),
        (30, 8),
        (8, 125),
        (np.nan, 30),
        (8, np.inf),
    ],
)
def test_rejects_invalid_frequency_ranges(frequency_range):
    """Reject invalid cutoff frequencies."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            250,
            np.ones(1000, dtype=bool),
            frequency_range,
        )


@pytest.mark.parametrize(
    "filter_order",
    [0, -1, 1.5, True],
)
def test_rejects_invalid_filter_order(filter_order):
    """Require a positive integer filter order."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            250,
            np.ones(1000, dtype=bool),
            (8, 30),
            filter_order=filter_order,
        )


@pytest.mark.parametrize(
    "edge_guard_seconds",
    [-1, np.inf, np.nan],
)
def test_rejects_invalid_edge_guard(edge_guard_seconds):
    """Reject negative or non-finite edge guard durations."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            250,
            np.ones(1000, dtype=bool),
            (8, 30),
            edge_guard_seconds=edge_guard_seconds,
        )


def test_rejects_no_valid_samples():
    """Reject recordings without any valid samples."""

    with pytest.raises(ValueError):
        filter_valid_segments(
            np.zeros((4, 1000)),
            250,
            np.zeros(1000, dtype=bool),
            (8, 30),
        )


def test_rejects_non_finite_valid_samples():
    """Reject NaN values in samples marked as valid."""

    eeg_data = np.zeros((4, 1000))
    eeg_data[0, 100] = np.nan

    with pytest.raises(ValueError):
        filter_valid_segments(
            eeg_data,
            250,
            np.ones(1000, dtype=bool),
            (8, 30),
        )


def test_rejects_segment_too_short_for_filtering():
    """Reject a segment too short for zero-phase filtering."""

    eeg_data = np.zeros((4, 10))
    valid_mask = np.ones(10, dtype=bool)

    with pytest.raises(ValueError, match="Could not filter segment"):
        filter_valid_segments(
            eeg_data,
            sfreq=250,
            valid_mask=valid_mask,
            frequency_range=(8, 30),
            edge_guard_seconds=0,
        )
