
"""
EEG recording discontinuity detection.

Detects simultaneous flat recording intervals across
all EEG and EOG channels.

The initial implementation targets the specific invalid
recording pattern identified in BCI Competition IV 2a:

- EEG channels: approximately -1600
- EOG channels: approximately -16000

This is a dataset-specific discontinuity detector,
not a general-purpose EEG artifact detector.
"""

import numpy as np


def detect_recording_discontinuities(
    eeg_data: np.ndarray,
    eog_data: np.ndarray,
    eeg_flat_value: float = -1600.0,
    eog_flat_value: float = -16000.0,
    atol: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect simultaneous flat recording samples across
    all EEG and EOG channels.

    Parameters
    ----------
    eeg_data : np.ndarray
        EEG data with shape (channels, samples).

    eog_data : np.ndarray
        EOG data with shape (channels, samples).

    eeg_flat_value : float, default=-1600.0
        Expected flat value across all EEG channels.

    eog_flat_value : float, default=-16000.0
        Expected flat value across all EOG channels.

    atol : float, default=0.01
        Absolute tolerance used when comparing samples
        against the expected flat values.

    Returns
    -------
    discontinuity_mask : np.ndarray
        Boolean array where True identifies invalid samples.

    valid_mask : np.ndarray
        Boolean array where True identifies valid samples.

    Raises
    ------
    ValueError
        If input dimensions, channel counts or sample
        dimensions are invalid.
    """

    eeg_data = np.asarray(eeg_data)
    eog_data = np.asarray(eog_data)

    # Validate dimensions
    if eeg_data.ndim != 2 or eog_data.ndim != 2:
        raise ValueError(
            "EEG and EOG data must have shape (channels, samples)."
        )

    # Validate channel counts
    if eeg_data.shape[0] == 0 or eog_data.shape[0] == 0:
        raise ValueError(
            "EEG and EOG data must contain at least one channel."
        )

    # Validate sample dimensions
    if eeg_data.shape[1] != eog_data.shape[1]:
        raise ValueError(
            "EEG and EOG data must have the same number of samples."
        )

    if eeg_data.shape[1] == 0:
        raise ValueError(
            "EEG and EOG data must contain at least one sample."
        )

    if atol < 0:
        raise ValueError(
            "Absolute tolerance must be non-negative."
        )

    # Identify samples where every EEG channel is flat
    eeg_flat = np.all(
        np.isclose(
            eeg_data,
            eeg_flat_value,
            atol=atol,
            rtol=0.0
        ),
        axis=0
    )

    # Identify samples where every EOG channel is flat
    eog_flat = np.all(
        np.isclose(
            eog_data,
            eog_flat_value,
            atol=atol,
            rtol=0.0
        ),
        axis=0
    )

    # A discontinuity requires both conditions simultaneously
    discontinuity_mask = eeg_flat & eog_flat

    # Valid samples are the inverse of discontinuities
    valid_mask = ~discontinuity_mask

    return discontinuity_mask, valid_mask
