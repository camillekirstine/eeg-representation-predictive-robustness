
import numpy as np

from scipy.signal import butter, sosfiltfilt


def add_gaussian_noise(
    epochs: np.ndarray,
    snr_db: float,
    random_state: int = 42,
) -> np.ndarray:
    """
    Add broadband Gaussian noise to EEG epochs at a specified SNR.

    Noise is generated independently for each trial and channel.
    Each generated noise sequence is centred and scaled so that its
    empirical power achieves the requested SNR relative to the
    centred EEG signal.

    Parameters
    ----------
    epochs : np.ndarray
        EEG data with shape (trials, channels, samples).

    snr_db : float
        Desired signal-to-noise ratio in decibels.
        Must be finite and non-negative.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Noisy EEG epochs with the same shape as the input.
    """

    epochs = np.asarray(epochs, dtype=np.float64)

    if epochs.ndim != 3:
        raise ValueError(
            "Expected epochs with shape (trials, channels, samples)."
        )

    if any(dimension == 0 for dimension in epochs.shape):
        raise ValueError(
            "Epoch dimensions must all be greater than zero."
        )

    if not np.isfinite(epochs).all():
        raise ValueError(
            "Input epochs contain non-finite values."
        )

    if not np.isscalar(snr_db):
        raise ValueError(
            "snr_db must be a scalar numerical value."
        )

    try:
        snr_db = float(snr_db)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "snr_db must be a numerical value."
        ) from None

    if not np.isfinite(snr_db) or snr_db < 0:
        raise ValueError(
            "snr_db must be finite and non-negative."
        )

    with np.errstate(over="ignore", under="ignore"):
        snr_linear = np.power(10.0, snr_db / 10.0)

    if not np.isfinite(snr_linear):
        raise ValueError(
            "The specified SNR is outside the supported numerical range."
        )

    signal_centered = (
        epochs - np.mean(epochs, axis=-1, keepdims=True)
    )

    signal_power = np.mean(
        signal_centered ** 2,
        axis=-1,
        keepdims=True,
    )

    rng = np.random.default_rng(random_state)

    noise = rng.normal(
        loc=0.0,
        scale=1.0,
        size=epochs.shape,
    )

    noise -= np.mean(noise, axis=-1, keepdims=True)

    generated_noise_power = np.mean(
        noise ** 2,
        axis=-1,
        keepdims=True,
    )

    target_noise_power = signal_power / snr_linear

    scaling_factor = np.zeros_like(signal_power)

    np.divide(
        np.sqrt(target_noise_power),
        np.sqrt(generated_noise_power),
        out=scaling_factor,
        where=(
            (generated_noise_power > 0)
            & (signal_power > 0)
        ),
    )

    noise *= scaling_factor

    return epochs + noise


def add_band_limited_gaussian_noise(
    epochs: np.ndarray,
    snr_db: float,
    sfreq: float,
    frequency_range: tuple[float, float] = (8.0, 30.0),
    filter_order: int = 4,
    random_state: int = 42,
) -> np.ndarray:
    """
    Add band-limited Gaussian noise to EEG epochs at a specified SNR.

    Gaussian noise is generated independently for each trial and
    channel, filtered using a zero-phase Butterworth bandpass filter,
    and scaled to achieve the requested empirical SNR.

    Parameters
    ----------
    epochs : np.ndarray
        EEG data with shape (trials, channels, samples).

    snr_db : float
        Desired signal-to-noise ratio in decibels.
        Must be finite and non-negative.

    sfreq : float
        Sampling frequency in Hz.

    frequency_range : tuple[float, float]
        Lower and upper noise frequencies in Hz.
        Defaults to the EEG analysis band (8-30 Hz).

    filter_order : int
        Butterworth filter order. Defaults to 4.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Noisy EEG epochs with the same shape as the input.

    Notes
    -----
    Signal and noise power are calculated using variance, excluding
    the DC component.

    Noise is filtered before scaling. Each trial/channel sequence
    is independently normalised to achieve the requested empirical
    SNR.

    The filtering is zero-phase and therefore introduces no
    systematic phase delay.

    Channels with zero signal variance remain unchanged.
    """

    # --------------------------------------------------
    # 1. Validate input data
    # --------------------------------------------------

    epochs = np.asarray(epochs, dtype=np.float64)

    if epochs.ndim != 3:
        raise ValueError(
            "Expected epochs with shape (trials, channels, samples)."
        )

    if any(dimension == 0 for dimension in epochs.shape):
        raise ValueError(
            "Epoch dimensions must all be greater than zero."
        )

    if not np.isfinite(epochs).all():
        raise ValueError(
            "Input epochs contain non-finite values."
        )

    # --------------------------------------------------
    # 2. Validate SNR
    # --------------------------------------------------

    if not np.isscalar(snr_db):
        raise ValueError(
            "snr_db must be a scalar numerical value."
        )

    try:
        snr_db = float(snr_db)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "snr_db must be a numerical value."
        ) from None

    if not np.isfinite(snr_db) or snr_db < 0:
        raise ValueError(
            "snr_db must be finite and non-negative."
        )

    with np.errstate(over="ignore", under="ignore"):
        snr_linear = np.power(10.0, snr_db / 10.0)

    if not np.isfinite(snr_linear):
        raise ValueError(
            "The specified SNR is outside the supported numerical range."
        )

    # --------------------------------------------------
    # 3. Validate sampling frequency and filter settings
    # --------------------------------------------------

    if not np.isscalar(sfreq):
        raise ValueError(
            "sfreq must be a scalar numerical value."
        )

    try:
        sfreq = float(sfreq)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "sfreq must be a numerical value."
        ) from None

    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(
            "sfreq must be finite and greater than zero."
        )

    if (
        not isinstance(frequency_range, (tuple, list))
        or len(frequency_range) != 2
    ):
        raise ValueError(
            "frequency_range must contain lower and upper frequencies."
        )

    try:
        low_frequency, high_frequency = map(
            float, frequency_range
        )
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "frequency_range must contain numerical values."
        ) from None

    if (
        not np.isfinite(low_frequency)
        or not np.isfinite(high_frequency)
        or low_frequency <= 0
        or high_frequency <= low_frequency
        or high_frequency >= sfreq / 2
    ):
        raise ValueError(
            "frequency_range must be valid and below the Nyquist frequency."
        )

    if (
        isinstance(filter_order, (bool, np.bool_))
        or not isinstance(filter_order, (int, np.integer))
        or filter_order < 1
    ):
        raise ValueError(
            "filter_order must be a positive integer."
        )

    # --------------------------------------------------
    # 4. Generate Gaussian noise
    # --------------------------------------------------

    rng = np.random.default_rng(random_state)

    noise = rng.normal(
        loc=0.0,
        scale=1.0,
        size=epochs.shape,
    )

    # --------------------------------------------------
    # 5. Apply bandpass filter to noise
    # --------------------------------------------------

    sos = butter(
        filter_order,
        [low_frequency, high_frequency],
        btype="bandpass",
        fs=sfreq,
        output="sos",
    )

    try:
        noise = sosfiltfilt(
            sos,
            noise,
            axis=-1,
        )
    except ValueError as error:
        raise ValueError(
            "Epochs are too short for the selected zero-phase filter."
        ) from error

    # Remove residual DC offset.
    noise -= np.mean(
        noise,
        axis=-1,
        keepdims=True,
    )

    # --------------------------------------------------
    # 6. Calculate signal and noise power
    # --------------------------------------------------

    signal_centered = (
        epochs - np.mean(
            epochs,
            axis=-1,
            keepdims=True,
        )
    )

    signal_power = np.mean(
        signal_centered ** 2,
        axis=-1,
        keepdims=True,
    )

    generated_noise_power = np.mean(
        noise ** 2,
        axis=-1,
        keepdims=True,
    )

    # --------------------------------------------------
    # 7. Scale noise to the requested SNR
    # --------------------------------------------------

    target_noise_power = signal_power / snr_linear

    scaling_factor = np.zeros_like(signal_power)

    np.divide(
        np.sqrt(target_noise_power),
        np.sqrt(generated_noise_power),
        out=scaling_factor,
        where=(
            (generated_noise_power > 0)
            & (signal_power > 0)
        ),
    )

    noise *= scaling_factor

    # --------------------------------------------------
    # 8. Return noisy epochs
    # --------------------------------------------------

    return epochs + noise
