
"""
EEG signal filtering utilities.

Applies zero-phase Butterworth bandpass filtering
independently to continuous valid EEG segments.

Invalid samples and samples near segment boundaries
are excluded from the returned validity mask.

Filtering is never performed across recording
discontinuities.
"""

import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt


def filter_valid_segments(
    eeg_data: np.ndarray,
    sfreq: float,
    valid_mask: np.ndarray,
    frequency_range: tuple[float, float],
    filter_order: int = 4,
    edge_guard_seconds: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Apply zero-phase Butterworth filtering independently
    to each continuous valid EEG segment.

    Parameters
    ----------
    eeg_data : np.ndarray
        EEG data with shape (channels, samples).

    sfreq : float
        Sampling frequency in Hz.

    valid_mask : np.ndarray
        Boolean mask identifying valid samples.

    frequency_range : tuple[float, float]
        Lower and upper filter cutoff frequencies in Hz.

    filter_order : int, default=4
        Butterworth filter order.

    edge_guard_seconds : float, default=1.0
        Number of seconds excluded at each segment boundary.

    Returns
    -------
    filtered_data : np.ndarray
        Filtered EEG data. Excluded samples are NaN.

    filtered_valid_mask : np.ndarray
        Boolean mask identifying retained samples.

    segment_information : pd.DataFrame
        Information about each continuous valid segment.

    Raises
    ------
    ValueError
        If input dimensions or filter parameters are invalid,
        or if a valid segment cannot be filtered.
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

    if len(frequency_range) != 2:
        raise ValueError(
            "frequency_range must contain exactly two values."
        )

    low, high = frequency_range

    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError(
            "Frequency cutoffs must be finite."
        )

    if not 0 < low < high < sfreq / 2:
        raise ValueError(
            "Invalid frequency range. Cutoffs must satisfy "
            "0 < low < high < Nyquist frequency."
        )

    if (
        isinstance(filter_order, bool)
        or not isinstance(filter_order, (int, np.integer))
        or filter_order < 1
    ):
        raise ValueError(
            "filter_order must be a positive integer."
        )

    if (
        not np.isfinite(edge_guard_seconds)
        or edge_guard_seconds < 0
    ):
        raise ValueError(
            "edge_guard_seconds must be non-negative and finite."
        )

    if not valid_mask.any():
        raise ValueError(
            "No valid EEG samples were provided."
        )

    if not np.isfinite(eeg_data[:, valid_mask]).all():
        raise ValueError(
            "Valid EEG samples contain NaN or infinite values."
        )

    # --------------------------------------------------
    # FILTER DESIGN
    # --------------------------------------------------

    sos = butter(
        filter_order,
        [low, high],
        btype="bandpass",
        fs=sfreq,
        output="sos"
    )

    filtered_data = np.full(
        eeg_data.shape,
        np.nan,
        dtype=float
    )

    filtered_valid_mask = np.zeros(
        len(valid_mask),
        dtype=bool
    )

    # --------------------------------------------------
    # IDENTIFY CONTINUOUS VALID SEGMENTS
    # --------------------------------------------------

    transitions = np.diff(
        np.concatenate(
            ([False], valid_mask, [False])
        ).astype(int)
    )

    segment_starts = np.where(transitions == 1)[0]
    segment_ends = np.where(transitions == -1)[0]

    edge_samples = int(
        round(edge_guard_seconds * sfreq)
    )

    segment_information = []

    # --------------------------------------------------
    # FILTER EACH SEGMENT INDEPENDENTLY
    # --------------------------------------------------

    for segment_number, (start, end) in enumerate(
        zip(segment_starts, segment_ends),
        start=1
    ):

        segment = eeg_data[:, start:end]

        try:
            filtered_segment = sosfiltfilt(
                sos,
                segment,
                axis=1
            )

        except ValueError as error:
            raise ValueError(
                f"Could not filter segment {segment_number} "
                f"(samples {start}:{end}, "
                f"length={end - start}). "
                "The segment may be too short for zero-phase "
                "filtering with the selected filter."
            ) from error

        valid_start = start + edge_samples
        valid_end = end - edge_samples

        if valid_end <= valid_start:
            segment_information.append({
                "segment_number": segment_number,
                "segment_start": start,
                "segment_end": end,
                "segment_samples": end - start,
                "retained_start": None,
                "retained_end": None,
                "retained_samples": 0,
                "status": "excluded_edge_guard"
            })

            continue

        local_start = edge_samples
        local_end = segment.shape[1] - edge_samples

        filtered_data[:, valid_start:valid_end] = (
            filtered_segment[:, local_start:local_end]
        )

        filtered_valid_mask[valid_start:valid_end] = True

        segment_information.append({
            "segment_number": segment_number,
            "segment_start": start,
            "segment_end": end,
            "segment_samples": end - start,
            "retained_start": valid_start,
            "retained_end": valid_end,
            "retained_samples": valid_end - valid_start,
            "status": "filtered"
        })

    # --------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------

    return (
        filtered_data,
        filtered_valid_mask,
        pd.DataFrame(segment_information)
    )
