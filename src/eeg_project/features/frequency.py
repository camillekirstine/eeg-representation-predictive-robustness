
# ============================================
# FREQUENCY-DOMAIN FEATURE EXTRACTION
# src/eeg_project/features/frequency.py
# ============================================

import numpy as np
from scipy.signal import welch


FREQUENCY_BANDS = {
    "mu": (8.0, 13.0),
    "beta": (13.0, 30.0)
}


def extract_bandpower_features(
    epochs: np.ndarray,
    sfreq: float,
    bands: dict = None,
    nperseg: int = 256,
    noverlap: int = 128,
    log_transform: bool = True,
    epsilon: float = 1e-12
) -> tuple[np.ndarray, list[str]]:
    """
    Extract Welch PSD-based frequency band power features.

    Parameters
    ----------
    epochs : np.ndarray
        EEG data with shape (trials, channels, samples).

    sfreq : float
        Sampling frequency in Hz.

    bands : dict
        Frequency bands as {name: (low, high)}.

    nperseg : int
        Number of samples per Welch segment.

    noverlap : int
        Number of overlapping samples.

    log_transform : bool
        Apply log10 transformation to band power.

    epsilon : float
        Small positive constant to avoid log(0).

    Returns
    -------
    features : np.ndarray
        Feature matrix with shape (trials, channels * bands).

    feature_names : list[str]
        Names corresponding to feature columns.
    """

    # ----------------------------------------
    # 1. Validate EEG input
    # ----------------------------------------

    epochs = np.asarray(epochs, dtype=np.float64)

    if epochs.ndim != 3:
        raise ValueError(
            "epochs must have shape (trials, channels, samples)."
        )

    if any(dimension == 0 for dimension in epochs.shape):
        raise ValueError(
            "All epoch dimensions must be greater than zero."
        )

    if not np.isfinite(epochs).all():
        raise ValueError(
            "epochs contain non-finite values."
        )

    # ----------------------------------------
    # 2. Validate sampling frequency
    # ----------------------------------------

    if not np.isscalar(sfreq) or not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(
            "Sampling frequency must be a finite positive value."
        )

    nyquist = float(sfreq) / 2.0

    # ----------------------------------------
    # 3. Validate Welch parameters
    # ----------------------------------------

    if (
        not isinstance(nperseg, (int, np.integer))
        or isinstance(nperseg, (bool, np.bool_))
        or nperseg <= 0
    ):
        raise ValueError(
            "nperseg must be a positive integer."
        )

    if nperseg > epochs.shape[-1]:
        raise ValueError(
            "nperseg cannot exceed the epoch length."
        )

    if (
        not isinstance(noverlap, (int, np.integer))
        or isinstance(noverlap, (bool, np.bool_))
        or not 0 <= noverlap < nperseg
    ):
        raise ValueError(
            "noverlap must be an integer between 0 and nperseg - 1."
        )

    # ----------------------------------------
    # 4. Validate numerical parameters
    # ----------------------------------------

    if not isinstance(log_transform, (bool, np.bool_)):
        raise ValueError(
            "log_transform must be a boolean."
        )

    if (
        not np.isscalar(epsilon)
        or not np.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError(
            "epsilon must be a finite positive value."
        )

    # ----------------------------------------
    # 5. Validate frequency bands
    # ----------------------------------------

    if bands is None:
        bands = FREQUENCY_BANDS

    if not isinstance(bands, dict) or not bands:
        raise ValueError(
            "bands must be a non-empty dictionary."
        )

    validated_bands = []

    for band_name, limits in bands.items():

        if not isinstance(band_name, str) or not band_name.strip():
            raise ValueError(
                "Frequency band names must be non-empty strings."
            )

        if not isinstance(limits, (tuple, list)) or len(limits) != 2:
            raise ValueError(
                f"Band '{band_name}' must contain (low, high) limits."
            )

        low, high = limits

        if (
            not np.isscalar(low)
            or not np.isscalar(high)
            or not np.isfinite(low)
            or not np.isfinite(high)
        ):
            raise ValueError(
                f"Band '{band_name}' must have finite numerical limits."
            )

        low = float(low)
        high = float(high)

        if not 0 <= low < high <= nyquist:
            raise ValueError(
                f"Invalid frequency band '{band_name}': "
                f"expected 0 <= low < high <= {nyquist} Hz."
            )

        validated_bands.append((band_name, low, high))

    # ----------------------------------------
    # 6. Calculate Welch power spectral density
    # ----------------------------------------

    frequencies, psd = welch(
        epochs,
        fs=float(sfreq),
        nperseg=nperseg,
        noverlap=noverlap,
        axis=-1
    )

    # ----------------------------------------
    # 7. Extract band power features
    # ----------------------------------------

    feature_arrays = []
    feature_names = []

    n_channels = epochs.shape[1]

    for channel_idx in range(n_channels):

        for band_name, low, high in validated_bands:

            # Include the lower boundary and exclude
            # the upper boundary.
            band_mask = (
                (frequencies >= low) &
                (frequencies < high)
            )

            band_frequencies = frequencies[band_mask]

            if len(band_frequencies) < 2:
                raise ValueError(
                    f"Frequency band '{band_name}' contains fewer "
                    "than two PSD frequency bins. Increase nperseg "
                    "or adjust the frequency band."
                )

            # Integrate PSD across the selected frequency band.
            band_power = np.trapezoid(
                psd[:, channel_idx, band_mask],
                band_frequencies,
                axis=-1
            )

            # Protect against numerical issues.
            band_power = np.maximum(band_power, 0.0)

            if log_transform:
                band_power = np.log10(
                    np.maximum(band_power, epsilon)
                )

            feature_arrays.append(band_power)

            feature_names.append(
                f"channel_{channel_idx}_{band_name}"
            )

    # ----------------------------------------
    # 8. Assemble feature matrix
    # ----------------------------------------

    features = np.column_stack(feature_arrays)

    if not np.isfinite(features).all():
        raise ValueError(
            "Feature extraction produced non-finite values."
        )

    return features, feature_names
