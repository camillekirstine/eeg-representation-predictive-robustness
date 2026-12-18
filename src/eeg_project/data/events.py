
"""
EEG event and annotation utilities.

Provides functions for inspecting MNE annotations,
extracting event arrays and mapping event codes to
experimental class labels.

The initial implementation supports the event structure
of BCI Competition IV Dataset 2a.
"""

from collections import Counter
from typing import Optional, Sequence

import mne
import numpy as np
import pandas as pd


# --------------------------------------------------
# EVENT DEFINITIONS
# --------------------------------------------------

BCI_IV_2A_EVENT_MAPPING = {
    768: "trial_start",
    769: "left_hand",
    770: "right_hand",
    771: "both_feet",
    772: "tongue"
}

BCI_IV_2A_CLASS_MAPPING = {
    769: "left_hand",
    770: "right_hand",
    771: "both_feet",
    772: "tongue"
}


# --------------------------------------------------
# ANNOTATION SUMMARY
# --------------------------------------------------

def get_annotation_summary(raw: mne.io.BaseRaw) -> pd.DataFrame:
    """
    Summarise the annotations in an MNE Raw recording.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        EEG recording containing annotations.

    Returns
    -------
    pandas.DataFrame
        Annotation descriptions and their occurrence counts.
    """

    if len(raw.annotations) == 0:
        return pd.DataFrame(
            columns=["description", "count"]
        )

    counts = Counter(raw.annotations.description)

    summary = pd.DataFrame(
        [
            {
                "description": description,
                "count": count
            }
            for description, count in counts.items()
        ]
    )

    return summary.sort_values(
        "description"
    ).reset_index(drop=True)


# --------------------------------------------------
# EVENT EXTRACTION
# --------------------------------------------------

def extract_annotation_events(
    raw: mne.io.BaseRaw,
    event_codes: Optional[Sequence[int]] = None
) -> tuple[np.ndarray, dict]:
    """
    Convert MNE annotations into an event array.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        EEG recording containing annotations.

    event_codes : sequence of int, optional
        Event codes to extract. If None, all numeric
        annotation descriptions are considered.

    Returns
    -------
    events : numpy.ndarray
        MNE event array with columns:
        sample, previous_event, event_code.

    event_id : dict
        Mapping between annotation descriptions and
        integer event codes.

    Raises
    ------
    ValueError
        If no annotations exist or requested event codes
        cannot be found.
    """

    if len(raw.annotations) == 0:
        raise ValueError(
            "The recording contains no annotations."
        )

    available_descriptions = set(
        raw.annotations.description
    )

    if event_codes is None:
        selected_descriptions = []

        for description in available_descriptions:
            try:
                int(description)
                selected_descriptions.append(description)
            except ValueError:
                continue

    else:
        selected_descriptions = [
            str(code) for code in event_codes
        ]

        missing_codes = [
            description
            for description in selected_descriptions
            if description not in available_descriptions
        ]

        if missing_codes:
            raise ValueError(
                f"Requested event codes not found: {missing_codes}"
            )

    if not selected_descriptions:
        raise ValueError(
            "No numeric event annotations were found."
        )

    event_id = {
        description: int(description)
        for description in selected_descriptions
    }

    events, extracted_event_id = mne.events_from_annotations(
        raw,
        event_id=event_id,
        verbose="ERROR"
    )

    return events, extracted_event_id


# --------------------------------------------------
# EVENT MAPPING
# --------------------------------------------------

def get_event_mapping(
    dataset: str = "BCI_IV_2a",
    include_trial_start: bool = True
) -> dict:
    """
    Return the event-code mapping for a supported dataset.

    Parameters
    ----------
    dataset : str
        Dataset identifier.

    include_trial_start : bool, default=True
        Whether to include the trial-start event.

    Returns
    -------
    dict
        Event-code-to-description mapping.

    Raises
    ------
    ValueError
        If the dataset is not supported.
    """

    if dataset != "BCI_IV_2a":
        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    mapping = BCI_IV_2A_EVENT_MAPPING.copy()

    if not include_trial_start:
        mapping.pop(768)

    return mapping
