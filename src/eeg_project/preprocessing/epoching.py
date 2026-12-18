
"""
EEG epoch extraction utilities.

Extracts labelled EEG epochs relative to motor imagery
cue events.

Trial-start markers are paired with cue events within
their corresponding trial intervals. Epochs containing
invalid samples, discontinuities or non-finite values
are excluded.
"""

import numpy as np
import pandas as pd


def extract_eeg_epochs(
    eeg_data: np.ndarray,
    valid_mask: np.ndarray,
    annotations: pd.DataFrame,
    sfreq: float,
    participant: str,
    epoch_tmin: float,
    epoch_tmax: float,
    cue_labels: dict,
    trial_start_code: str = "768",
    max_cue_delay: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract labelled EEG epochs relative to motor imagery cues.

    Parameters
    ----------
    eeg_data : np.ndarray
        EEG data with shape (channels, samples).

    valid_mask : np.ndarray
        Boolean mask identifying valid samples.

    annotations : pd.DataFrame
        Event annotations containing onset and description.
        Onsets must use the same time origin as eeg_data,
        where time zero corresponds to the first EEG sample.

    sfreq : float
        Sampling frequency in Hz.

    participant : str
        Participant identifier.

    epoch_tmin : float
        Epoch start relative to cue onset, in seconds.

    epoch_tmax : float
        Epoch end relative to cue onset, in seconds.

    cue_labels : dict
        Mapping from event-code strings to class labels.

    trial_start_code : str, default="768"
        Event code identifying trial starts.

    max_cue_delay : float, default=8.0
        Maximum allowed delay between trial start and cue.

    Returns
    -------
    X : np.ndarray
        Epochs with shape (trials, channels, samples).

    y : np.ndarray
        Class labels.

    metadata : pd.DataFrame
        Trial and participant metadata.

    Raises
    ------
    ValueError
        If input data, annotations or experimental
        parameters are invalid, or no valid epochs are found.
    """

    eeg_data = np.asarray(eeg_data)
    valid_mask = np.asarray(valid_mask)

    # --------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------

    if eeg_data.ndim != 2:
        raise ValueError(
            "eeg_data must have shape (channels, samples)."
        )

    if eeg_data.shape[0] == 0 or eeg_data.shape[1] == 0:
        raise ValueError(
            "eeg_data must contain at least one channel and sample."
        )

    if valid_mask.ndim != 1:
        raise ValueError(
            "valid_mask must be one-dimensional."
        )

    if valid_mask.dtype != np.bool_:
        raise ValueError(
            "valid_mask must contain Boolean values."
        )

    if eeg_data.shape[1] != len(valid_mask):
        raise ValueError(
            "valid_mask length must match EEG samples."
        )

    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(
            "Sampling frequency must be positive and finite."
        )

    if (
        not np.isfinite(epoch_tmin)
        or not np.isfinite(epoch_tmax)
        or epoch_tmax <= epoch_tmin
    ):
        raise ValueError(
            "Invalid epoch boundaries."
        )

    if (
        not np.isfinite(max_cue_delay)
        or max_cue_delay <= 0
    ):
        raise ValueError(
            "max_cue_delay must be positive and finite."
        )

    if not isinstance(annotations, pd.DataFrame):
        raise TypeError(
            "annotations must be a pandas DataFrame."
        )

    required_columns = {"onset", "description"}

    if not required_columns.issubset(annotations.columns):
        raise ValueError(
            f"annotations must contain {required_columns}."
        )

    if not cue_labels:
        raise ValueError(
            "cue_labels cannot be empty."
        )

    if not valid_mask.any():
        raise ValueError(
            "No valid EEG samples were provided."
        )

    # --------------------------------------------------
    # PREPARE ANNOTATIONS
    # --------------------------------------------------

    annotations = annotations.copy()

    annotations["description"] = (
        annotations["description"].astype(str)
    )

    annotations["onset"] = pd.to_numeric(
        annotations["onset"],
        errors="coerce"
    )

    if annotations["onset"].isna().any():
        raise ValueError(
            "Annotation onsets must contain finite numeric values."
        )

    if not np.isfinite(annotations["onset"]).all():
        raise ValueError(
            "Annotation onsets must be finite."
        )

    annotations = annotations.sort_values(
        "onset"
    ).reset_index(drop=True)

    cue_codes = {
        str(code): label
        for code, label in cue_labels.items()
    }

    trial_start_code = str(trial_start_code)

    # --------------------------------------------------
    # IDENTIFY TRIAL STARTS AND CUES
    # --------------------------------------------------

    trial_starts = annotations.loc[
        annotations["description"] == trial_start_code,
        "onset"
    ].to_numpy(dtype=float)

    cue_events = annotations.loc[
        annotations["description"].isin(cue_codes),
        ["onset", "description"]
    ].copy()

    if len(trial_starts) == 0:
        raise ValueError(
            f"No trial-start events found for code "
            f"{trial_start_code}."
        )

    if len(cue_events) == 0:
        raise ValueError(
            "No recognised cue events were found."
        )

    if np.any(np.diff(trial_starts) <= 0):
        raise ValueError(
            "Trial-start events must have unique, increasing onsets."
        )

    # --------------------------------------------------
    # PAIR TRIAL STARTS WITH CUES
    # --------------------------------------------------

    epochs = []
    labels = []
    metadata = []

    for trial_index, trial_start in enumerate(trial_starts):

        # Restrict cue search to the current trial interval
        if trial_index + 1 < len(trial_starts):
            next_trial_start = trial_starts[trial_index + 1]

            following_cues = cue_events[
                (cue_events["onset"] > trial_start)
                & (cue_events["onset"] < next_trial_start)
            ]

        else:
            following_cues = cue_events[
                cue_events["onset"] > trial_start
            ]

        if following_cues.empty:
            continue

        cue = following_cues.iloc[0]

        cue_delay = float(
            cue["onset"] - trial_start
        )

        if cue_delay > max_cue_delay:
            continue

        cue_onset = float(cue["onset"])

        # --------------------------------------------------
        # CALCULATE EPOCH SAMPLE BOUNDARIES
        # --------------------------------------------------

        start_sample = int(
            round((cue_onset + epoch_tmin) * sfreq)
        )

        end_sample = int(
            round((cue_onset + epoch_tmax) * sfreq)
        )

        if start_sample < 0 or end_sample > eeg_data.shape[1]:
            continue

        if end_sample <= start_sample:
            continue

        epoch_mask = valid_mask[
            start_sample:end_sample
        ]

        expected_samples = end_sample - start_sample

        if len(epoch_mask) != expected_samples:
            continue

        if not epoch_mask.all():
            continue

        # --------------------------------------------------
        # EXTRACT AND VALIDATE EPOCH
        # --------------------------------------------------

        epoch = eeg_data[
            :,
            start_sample:end_sample
        ]

        if not np.isfinite(epoch).all():
            continue

        label = cue_codes[cue["description"]]

        epochs.append(epoch)
        labels.append(label)

        metadata.append({
            "participant": participant,
            "trial_index": trial_index,
            "class": label,
            "trial_start": float(trial_start),
            "cue_onset": cue_onset,
            "cue_delay": cue_delay,
            "epoch_start": cue_onset + epoch_tmin,
            "epoch_end": cue_onset + epoch_tmax,
            "start_sample": start_sample,
            "end_sample": end_sample,
            "n_samples": expected_samples
        })

    # --------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------

    if not epochs:
        raise ValueError(
            f"No valid epochs extracted for {participant}."
        )

    return (
        np.stack(epochs),
        np.asarray(labels),
        pd.DataFrame(metadata)
    )
