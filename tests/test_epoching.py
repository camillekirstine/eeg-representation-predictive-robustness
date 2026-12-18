
import numpy as np
import pandas as pd
import pytest

from eeg_project.preprocessing.epoching import extract_eeg_epochs


@pytest.fixture
def synthetic_recording():
    """Create synthetic EEG data and motor imagery annotations."""

    rng = np.random.default_rng(42)

    sfreq = 100

    eeg_data = rng.normal(
        loc=0.0,
        scale=10.0,
        size=(4, 1500),
    )

    valid_mask = np.ones(1500, dtype=bool)

    annotations = pd.DataFrame({
        "onset": [
            1.0, 1.5,
            5.0, 5.5,
            9.0, 9.5,
        ],
        "description": [
            "768", "769",
            "768", "770",
            "768", "771",
        ],
    })

    cue_labels = {
        "769": "left_hand",
        "770": "right_hand",
        "771": "both_feet",
    }

    return (
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )


def extract_test_epochs(
    eeg_data,
    valid_mask,
    annotations,
    sfreq=100,
    cue_labels=None,
    **kwargs,
):
    """Call the epoch extraction function using standard test settings."""

    if cue_labels is None:
        cue_labels = {
            "769": "left_hand",
            "770": "right_hand",
            "771": "both_feet",
        }

    return extract_eeg_epochs(
        eeg_data=eeg_data,
        valid_mask=valid_mask,
        annotations=annotations,
        sfreq=sfreq,
        participant="A01",
        epoch_tmin=-0.2,
        epoch_tmax=0.3,
        cue_labels=cue_labels,
        **kwargs,
    )


# --------------------------------------------------
# OUTPUT AND EPOCH CONTENT
# --------------------------------------------------

def test_output_shapes(synthetic_recording):
    """Verify the dimensions of extracted epochs."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    X, y, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert X.shape == (3, 4, 50)
    assert y.shape == (3,)
    assert len(metadata) == 3


def test_extracts_all_valid_trials(synthetic_recording):
    """Extract every trial containing a valid recognised cue."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    X, y, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert len(X) == 3
    assert len(y) == 3
    assert len(metadata) == 3


def test_assigns_correct_class_labels(synthetic_recording):
    """Ensure cue event codes map to the correct class labels."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    _, y, _ = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    np.testing.assert_array_equal(
        y,
        ["left_hand", "right_hand", "both_feet"],
    )


def test_pairs_cues_with_correct_trial_starts(synthetic_recording):
    """Ensure each cue is paired with its corresponding trial start."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    _, _, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    np.testing.assert_allclose(
        metadata["trial_start"],
        [1.0, 5.0, 9.0],
    )

    np.testing.assert_allclose(
        metadata["cue_onset"],
        [1.5, 5.5, 9.5],
    )


def test_calculates_cue_delay_correctly(synthetic_recording):
    """Verify cue delays relative to trial starts."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    _, _, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    np.testing.assert_allclose(
        metadata["cue_delay"],
        [0.5, 0.5, 0.5],
    )


def test_extracts_correct_epoch_boundaries(synthetic_recording):
    """Verify epoch sample boundaries follow cue-relative timing."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    _, _, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    np.testing.assert_array_equal(
        metadata["start_sample"],
        [130, 530, 930],
    )

    np.testing.assert_array_equal(
        metadata["end_sample"],
        [180, 580, 980],
    )


def test_epoch_duration_is_consistent(synthetic_recording):
    """Ensure all extracted epochs have the expected sample count."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    X, _, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert np.all(metadata["n_samples"] == 50)
    assert X.shape[-1] == 50


def test_epoch_data_matches_original_signal(synthetic_recording):
    """Ensure extracted epochs contain the corresponding EEG samples."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    X, _, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    for index, row in metadata.iterrows():
        expected_epoch = eeg_data[
            :,
            int(row["start_sample"]):int(row["end_sample"])
        ]

        np.testing.assert_array_equal(
            X[index],
            expected_epoch,
        )


# --------------------------------------------------
# METADATA
# --------------------------------------------------

def test_records_participant_identifier(synthetic_recording):
    """Ensure participant identity is included in metadata."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    _, _, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert metadata["participant"].tolist() == ["A01"] * 3


def test_records_trial_indices(synthetic_recording):
    """Ensure trial indices correspond to sorted trial starts."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    _, _, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert metadata["trial_index"].tolist() == [0, 1, 2]


def test_sorts_annotations_before_extraction(synthetic_recording):
    """Ensure annotations can be provided in a different order."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    shuffled_annotations = annotations.sample(
        frac=1,
        random_state=42,
    )

    _, y, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        shuffled_annotations,
        sfreq,
        cue_labels,
    )

    np.testing.assert_array_equal(
        y,
        ["left_hand", "right_hand", "both_feet"],
    )

    assert metadata["trial_start"].tolist() == [1.0, 5.0, 9.0]


def test_does_not_modify_original_annotations(synthetic_recording):
    """Ensure annotation sorting does not modify the input DataFrame."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    original_annotations = annotations.copy(deep=True)

    extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    pd.testing.assert_frame_equal(
        annotations,
        original_annotations,
    )


# --------------------------------------------------
# INVALID AND EXCLUDED EPOCHS
# --------------------------------------------------

def test_excludes_epoch_containing_invalid_samples(synthetic_recording):
    """Exclude an epoch containing samples marked invalid."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    valid_mask[150] = False

    X, y, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert len(X) == 2
    assert y.tolist() == ["right_hand", "both_feet"]
    assert metadata["trial_index"].tolist() == [1, 2]


def test_excludes_epoch_containing_non_finite_values(synthetic_recording):
    """Exclude an epoch containing NaN values despite a valid mask."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    eeg_data[0, 150] = np.nan

    X, y, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert len(X) == 2
    assert y.tolist() == ["right_hand", "both_feet"]
    assert metadata["trial_index"].tolist() == [1, 2]


def test_excludes_epoch_before_recording_start(synthetic_recording):
    """Exclude an epoch whose start boundary is negative."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [0.0, 0.1],
        "description": ["768", "769"],
    })

    with pytest.raises(ValueError, match="No valid epochs extracted"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_excludes_epoch_beyond_recording_end(synthetic_recording):
    """Exclude an epoch whose end boundary exceeds the recording."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [14.0, 14.9],
        "description": ["768", "769"],
    })

    with pytest.raises(ValueError, match="No valid epochs extracted"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_excludes_cue_after_maximum_delay(synthetic_recording):
    """Exclude cues occurring beyond the maximum allowed delay."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [1.0, 10.0],
        "description": ["768", "769"],
    })

    with pytest.raises(ValueError, match="No valid epochs extracted"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
            max_cue_delay=8.0,
        )


# --------------------------------------------------
# TRIAL AND CUE ASSOCIATION
# --------------------------------------------------

def test_uses_first_recognised_cue_in_trial(synthetic_recording):
    """Select the first recognised cue before the next trial start."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [1.0, 1.4, 1.6, 5.0],
        "description": ["768", "769", "770", "768"],
    })

    X, y, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert y.tolist() == ["left_hand"]
    assert metadata.iloc[0]["cue_onset"] == 1.4


def test_does_not_pair_cue_from_next_trial(synthetic_recording):
    """Ensure a cue after the next trial start is not reused."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [1.0, 5.0, 5.5],
        "description": ["768", "768", "770"],
    })

    X, y, metadata = extract_test_epochs(
        eeg_data,
        valid_mask,
        annotations,
        sfreq,
        cue_labels,
    )

    assert y.tolist() == ["right_hand"]
    assert metadata["trial_index"].tolist() == [1]


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def test_rejects_non_dataframe_annotations(synthetic_recording):
    """Require annotations to be supplied as a DataFrame."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    with pytest.raises(TypeError):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            [],
            sfreq,
            cue_labels,
        )


@pytest.mark.parametrize(
    "annotations",
    [
        pd.DataFrame({"onset": [1.0]}),
        pd.DataFrame({"description": ["768"]}),
    ],
)
def test_rejects_missing_annotation_columns(
    synthetic_recording,
    annotations,
):
    """Require onset and description columns."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="annotations must contain"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_non_numeric_annotation_onsets(synthetic_recording):
    """Reject annotation onsets that cannot be converted to numbers."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": ["invalid"],
        "description": ["768"],
    })

    with pytest.raises(ValueError, match="finite numeric values"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_non_finite_annotation_onsets(synthetic_recording):
    """Reject annotation onsets containing infinity."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [np.inf],
        "description": ["768"],
    })

    with pytest.raises(ValueError, match="finite"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_duplicate_trial_start_onsets(synthetic_recording):
    """Reject duplicate trial-start events."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [1.0, 1.0, 1.5],
        "description": ["768", "768", "769"],
    })

    with pytest.raises(ValueError, match="unique, increasing"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_missing_trial_start_events(synthetic_recording):
    """Reject annotations without trial-start events."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [1.5],
        "description": ["769"],
    })

    with pytest.raises(ValueError, match="No trial-start events"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_missing_recognised_cues(synthetic_recording):
    """Reject annotations without recognised cue events."""

    eeg_data, valid_mask, _, sfreq, cue_labels = synthetic_recording

    annotations = pd.DataFrame({
        "onset": [1.0, 1.5],
        "description": ["768", "999"],
    })

    with pytest.raises(ValueError, match="No recognised cue events"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_empty_cue_mapping(synthetic_recording):
    """Reject an empty cue-to-class mapping."""

    eeg_data, valid_mask, annotations, sfreq, _ = synthetic_recording

    with pytest.raises(ValueError, match="cue_labels cannot be empty"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels={},
        )


@pytest.mark.parametrize(
    "sfreq",
    [0, -100, np.inf, np.nan],
)
def test_rejects_invalid_sampling_frequency(
    synthetic_recording,
    sfreq,
):
    """Require a positive finite sampling frequency."""

    eeg_data, valid_mask, annotations, _, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="Sampling frequency"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


@pytest.mark.parametrize(
    "epoch_tmin,epoch_tmax",
    [
        (0.3, 0.2),
        (0.2, 0.2),
        (-np.inf, 0.3),
        (-0.2, np.inf),
    ],
)
def test_rejects_invalid_epoch_boundaries(
    synthetic_recording,
    epoch_tmin,
    epoch_tmax,
):
    """Reject invalid or non-finite epoch boundaries."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="Invalid epoch boundaries"):
        extract_eeg_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            "A01",
            epoch_tmin,
            epoch_tmax,
            cue_labels,
        )


@pytest.mark.parametrize(
    "max_cue_delay",
    [0, -1, np.inf, np.nan],
)
def test_rejects_invalid_maximum_cue_delay(
    synthetic_recording,
    max_cue_delay,
):
    """Require a positive finite maximum cue delay."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="max_cue_delay"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
            max_cue_delay=max_cue_delay,
        )


def test_rejects_invalid_eeg_dimensions(synthetic_recording):
    """Reject EEG data that is not two-dimensional."""

    _, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="eeg_data must have shape"):
        extract_test_epochs(
            np.zeros(1500),
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_empty_eeg_channels():
    """Reject EEG data without channels."""

    with pytest.raises(ValueError, match="at least one channel"):
        extract_test_epochs(
            np.zeros((0, 1000)),
            np.ones(1000, dtype=bool),
            pd.DataFrame({
                "onset": [1.0, 1.5],
                "description": ["768", "769"],
            }),
        )


def test_rejects_mismatched_valid_mask(synthetic_recording):
    """Require the validity mask to match the EEG sample count."""

    eeg_data, _, annotations, sfreq, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="valid_mask length"):
        extract_test_epochs(
            eeg_data,
            np.ones(100, dtype=bool),
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_non_boolean_valid_mask(synthetic_recording):
    """Require a Boolean validity mask."""

    eeg_data, _, annotations, sfreq, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="Boolean values"):
        extract_test_epochs(
            eeg_data,
            np.ones(eeg_data.shape[1], dtype=int),
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_no_valid_samples(synthetic_recording):
    """Reject a recording without valid samples."""

    eeg_data, _, annotations, sfreq, cue_labels = synthetic_recording

    with pytest.raises(ValueError, match="No valid EEG samples"):
        extract_test_epochs(
            eeg_data,
            np.zeros(eeg_data.shape[1], dtype=bool),
            annotations,
            sfreq,
            cue_labels,
        )


def test_rejects_no_valid_epochs(synthetic_recording):
    """Raise an error if every candidate epoch is excluded."""

    eeg_data, valid_mask, annotations, sfreq, cue_labels = synthetic_recording

    # Invalidate the sample ranges belonging to all three epochs.
    valid_mask[130:180] = False
    valid_mask[530:580] = False
    valid_mask[930:980] = False

    with pytest.raises(ValueError, match="No valid epochs extracted"):
        extract_test_epochs(
            eeg_data,
            valid_mask,
            annotations,
            sfreq,
            cue_labels,
        )
