
import mne
import numpy as np
import pandas as pd
import pytest

from eeg_project.data.events import (
    BCI_IV_2A_EVENT_MAPPING,
    BCI_IV_2A_CLASS_MAPPING,
    extract_annotation_events,
    get_annotation_summary,
    get_event_mapping,
)


# --------------------------------------------------
# SYNTHETIC RECORDING FIXTURE
# --------------------------------------------------

def create_raw_recording(
    annotations=None,
    sfreq=250,
    duration=10.0,
):
    """Create a small synthetic MNE Raw recording."""

    n_samples = int(sfreq * duration)

    data = np.zeros((2, n_samples))

    info = mne.create_info(
        ch_names=["C3", "C4"],
        sfreq=sfreq,
        ch_types=["eeg", "eeg"],
    )

    raw = mne.io.RawArray(
        data,
        info,
        verbose="ERROR",
    )

    if annotations is not None:
        raw.set_annotations(annotations)

    return raw


@pytest.fixture
def annotated_raw():
    """Create a recording containing BCI-style and non-numeric annotations."""

    annotations = mne.Annotations(
        onset=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        duration=[0.0] * 6,
        description=[
            "768",
            "769",
            "770",
            "769",
            "771",
            "noise",
        ],
    )

    return create_raw_recording(annotations)


@pytest.fixture
def raw_without_annotations():
    """Create a recording without annotations."""

    return create_raw_recording()


# --------------------------------------------------
# ANNOTATION SUMMARY
# --------------------------------------------------

def test_summary_returns_dataframe(annotated_raw):
    """Ensure annotation summaries are returned as a DataFrame."""

    summary = get_annotation_summary(annotated_raw)

    assert isinstance(summary, pd.DataFrame)


def test_summary_has_expected_columns(annotated_raw):
    """Ensure the summary contains description and count columns."""

    summary = get_annotation_summary(annotated_raw)

    assert list(summary.columns) == [
        "description",
        "count",
    ]


def test_summary_counts_annotation_occurrences(annotated_raw):
    """Ensure repeated annotation descriptions are counted correctly."""

    summary = get_annotation_summary(annotated_raw)

    counts = dict(
        zip(
            summary["description"],
            summary["count"],
        )
    )

    assert counts["768"] == 1
    assert counts["769"] == 2
    assert counts["770"] == 1
    assert counts["771"] == 1
    assert counts["noise"] == 1


def test_summary_contains_all_unique_descriptions(annotated_raw):
    """Ensure every unique annotation description is included."""

    summary = get_annotation_summary(annotated_raw)

    assert set(summary["description"]) == {
        "768",
        "769",
        "770",
        "771",
        "noise",
    }


def test_summary_is_sorted_by_description(annotated_raw):
    """Ensure descriptions are sorted in ascending order."""

    summary = get_annotation_summary(annotated_raw)

    descriptions = summary["description"].tolist()

    assert descriptions == sorted(descriptions)


def test_summary_resets_dataframe_index(annotated_raw):
    """Ensure the returned summary has a consecutive index."""

    summary = get_annotation_summary(annotated_raw)

    assert summary.index.tolist() == list(range(len(summary)))


def test_summary_without_annotations(raw_without_annotations):
    """Ensure an empty recording produces an empty summary."""

    summary = get_annotation_summary(raw_without_annotations)

    assert isinstance(summary, pd.DataFrame)
    assert summary.empty

    assert list(summary.columns) == [
        "description",
        "count",
    ]


# --------------------------------------------------
# EVENT EXTRACTION
# --------------------------------------------------

def test_extract_returns_event_array_and_mapping(annotated_raw):
    """Ensure extraction returns an event array and event mapping."""

    events, event_id = extract_annotation_events(
        annotated_raw,
    )

    assert isinstance(events, np.ndarray)
    assert isinstance(event_id, dict)


def test_event_array_has_three_columns(annotated_raw):
    """Ensure MNE event arrays contain three columns."""

    events, _ = extract_annotation_events(
        annotated_raw,
    )

    assert events.ndim == 2
    assert events.shape[1] == 3


def test_default_extraction_includes_numeric_annotations(annotated_raw):
    """Ensure default extraction includes numeric descriptions only."""

    events, event_id = extract_annotation_events(
        annotated_raw,
    )

    assert set(event_id.keys()) == {
        "768",
        "769",
        "770",
        "771",
    }

    assert "noise" not in event_id


def test_default_extraction_uses_annotation_codes(annotated_raw):
    """Ensure extracted event IDs match their numeric descriptions."""

    events, event_id = extract_annotation_events(
        annotated_raw,
    )

    assert event_id == {
        "768": 768,
        "769": 769,
        "770": 770,
        "771": 771,
    }


def test_default_extraction_preserves_event_count(annotated_raw):
    """Ensure all numeric annotation occurrences are extracted."""

    events, _ = extract_annotation_events(
        annotated_raw,
    )

    assert len(events) == 5


def test_extraction_preserves_event_sample_positions(annotated_raw):
    """Ensure annotation onsets are converted to the expected sample positions."""

    events, _ = extract_annotation_events(
        annotated_raw,
    )

    expected_samples = np.array([
        250,
        500,
        750,
        1000,
        1250,
    ])

    np.testing.assert_array_equal(
        events[:, 0],
        expected_samples,
    )


def test_extraction_preserves_event_codes(annotated_raw):
    """Ensure extracted events contain the correct event codes."""

    events, _ = extract_annotation_events(
        annotated_raw,
    )

    expected_codes = np.array([
        768,
        769,
        770,
        769,
        771,
    ])

    np.testing.assert_array_equal(
        events[:, 2],
        expected_codes,
    )


def test_extraction_uses_zero_previous_event_values(annotated_raw):
    """Ensure previous-event values are zero for these independent annotations."""

    events, _ = extract_annotation_events(
        annotated_raw,
    )

    np.testing.assert_array_equal(
        events[:, 1],
        np.zeros(len(events), dtype=int),
    )


def test_extraction_can_select_specific_event_codes(annotated_raw):
    """Ensure extraction can be restricted to requested event codes."""

    events, event_id = extract_annotation_events(
        annotated_raw,
        event_codes=[769, 771],
    )

    assert event_id == {
        "769": 769,
        "771": 771,
    }

    np.testing.assert_array_equal(
        events[:, 2],
        np.array([769, 769, 771]),
    )


def test_extraction_preserves_repeated_requested_events(annotated_raw):
    """Ensure repeated occurrences of a requested code are retained."""

    events, _ = extract_annotation_events(
        annotated_raw,
        event_codes=[769],
    )

    assert len(events) == 2

    np.testing.assert_array_equal(
        events[:, 2],
        np.array([769, 769]),
    )


def test_extraction_preserves_chronological_order(annotated_raw):
    """Ensure extracted events are ordered by sample position."""

    events, _ = extract_annotation_events(
        annotated_raw,
    )

    assert np.all(np.diff(events[:, 0]) >= 0)


def test_extraction_ignores_non_numeric_annotations():
    """Ensure non-numeric annotations do not prevent numeric event extraction."""

    annotations = mne.Annotations(
        onset=[1.0, 2.0, 3.0],
        duration=[0.0, 0.0, 0.0],
        description=[
            "boundary",
            "769",
            "bad_segment",
        ],
    )

    raw = create_raw_recording(annotations)

    events, event_id = extract_annotation_events(raw)

    assert len(events) == 1
    assert event_id == {"769": 769}


# --------------------------------------------------
# EVENT EXTRACTION: VALIDATION
# --------------------------------------------------

def test_rejects_recording_without_annotations(raw_without_annotations):
    """Reject event extraction when the recording has no annotations."""

    with pytest.raises(ValueError, match="no annotations"):
        extract_annotation_events(raw_without_annotations)


def test_rejects_recording_without_numeric_annotations():
    """Reject default extraction when no numeric descriptions exist."""

    annotations = mne.Annotations(
        onset=[1.0, 2.0],
        duration=[0.0, 0.0],
        description=[
            "boundary",
            "bad_segment",
        ],
    )

    raw = create_raw_recording(annotations)

    with pytest.raises(ValueError, match="No numeric event annotations"):
        extract_annotation_events(raw)


def test_rejects_missing_requested_event_code(annotated_raw):
    """Reject requested event codes that are absent from the recording."""

    with pytest.raises(ValueError, match="Requested event codes not found"):
        extract_annotation_events(
            annotated_raw,
            event_codes=[999],
        )


def test_rejects_mixed_existing_and_missing_event_codes(annotated_raw):
    """Reject a request when at least one requested code is missing."""

    with pytest.raises(ValueError, match="Requested event codes not found"):
        extract_annotation_events(
            annotated_raw,
            event_codes=[769, 999],
        )


def test_empty_event_code_list_produces_no_numeric_events(annotated_raw):
    """Reject an empty event-code selection."""

    with pytest.raises(ValueError, match="No numeric event annotations"):
        extract_annotation_events(
            annotated_raw,
            event_codes=[],
        )


# --------------------------------------------------
# BCI COMPETITION IV 2A EVENT MAPPINGS
# --------------------------------------------------

def test_bci_event_mapping_contains_all_event_codes():
    """Ensure the full BCI event mapping contains all five event codes."""

    assert BCI_IV_2A_EVENT_MAPPING == {
        768: "trial_start",
        769: "left_hand",
        770: "right_hand",
        771: "both_feet",
        772: "tongue",
    }


def test_bci_class_mapping_contains_four_classes():
    """Ensure the class mapping excludes the trial-start event."""

    assert BCI_IV_2A_CLASS_MAPPING == {
        769: "left_hand",
        770: "right_hand",
        771: "both_feet",
        772: "tongue",
    }


def test_class_mapping_excludes_trial_start():
    """Ensure trial-start is not treated as a motor imagery class."""

    assert 768 not in BCI_IV_2A_CLASS_MAPPING


def test_get_event_mapping_returns_all_events_by_default():
    """Ensure the default mapping includes the trial-start event."""

    mapping = get_event_mapping()

    assert mapping == BCI_IV_2A_EVENT_MAPPING


def test_get_event_mapping_can_exclude_trial_start():
    """Ensure trial-start can be excluded from the returned mapping."""

    mapping = get_event_mapping(
        include_trial_start=False,
    )

    assert mapping == BCI_IV_2A_CLASS_MAPPING
    assert 768 not in mapping


def test_get_event_mapping_returns_independent_copy():
    """Ensure modifying the returned mapping does not change the original."""

    mapping = get_event_mapping()

    mapping.pop(768)

    assert 768 in BCI_IV_2A_EVENT_MAPPING


def test_get_event_mapping_accepts_explicit_dataset_name():
    """Ensure the supported dataset identifier is accepted."""

    mapping = get_event_mapping(
        dataset="BCI_IV_2a",
    )

    assert mapping == BCI_IV_2A_EVENT_MAPPING


def test_get_event_mapping_rejects_unsupported_dataset():
    """Reject dataset identifiers that are not supported."""

    with pytest.raises(ValueError, match="Unsupported dataset"):
        get_event_mapping(
            dataset="SHU_Motor_Imagery",
        )
