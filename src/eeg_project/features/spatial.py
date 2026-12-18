
# ============================================
# SPATIAL FEATURE EXTRACTION
# src/eeg_project/features/spatial.py
# ============================================

import numpy as np
from mne.decoding import CSP


def _validate_class_labels(labels: np.ndarray) -> None:
    """
    Validate numerical or categorical class labels.

    Supports numerical labels, strings and object arrays
    containing valid scalar labels.
    """

    if labels.dtype.kind in {"f", "c"}:
        if not np.isfinite(labels).all():
            raise ValueError(
                "Labels contain non-finite values."
            )

    elif labels.dtype.kind in {"U", "S"}:
        if any(not str(label).strip() for label in labels):
            raise ValueError(
                "Labels contain empty values."
            )

    elif labels.dtype.kind == "O":
        for label in labels:

            if label is None:
                raise ValueError(
                    "Labels contain missing values."
                )

            if isinstance(label, (float, np.floating)):
                if not np.isfinite(label):
                    raise ValueError(
                        "Labels contain non-finite values."
                    )

            if isinstance(label, (str, np.str_)):
                if not str(label).strip():
                    raise ValueError(
                        "Labels contain empty values."
                    )

    elif labels.dtype.kind not in {"b", "i", "u"}:
        raise ValueError(
            "Labels must contain numerical or categorical "
            "scalar values."
        )


def fit_csp_transformer(
    epochs: np.ndarray,
    labels: np.ndarray,
    n_components: int = 6,
    reg: float | str | None = None,
    log: bool = True,
    norm_trace: bool = False
) -> CSP:
    """
    Fit a Common Spatial Patterns (CSP) transformer.

    Parameters
    ----------
    epochs : np.ndarray
        Training EEG data with shape
        (trials, channels, samples).

    labels : np.ndarray
        Numerical or categorical class labels for each trial.

    n_components : int
        Number of spatial components to retain.

    reg : float, str or None
        Covariance regularisation parameter passed to MNE CSP.

    log : bool
        Apply logarithmic transformation to average power.

    norm_trace : bool
        Apply trace normalisation to covariance matrices.

    Returns
    -------
    CSP
        Fitted CSP transformer.
    """

    # ----------------------------------------
    # 1. Validate training data
    # ----------------------------------------

    epochs = np.asarray(epochs, dtype=np.float64)
    labels = np.asarray(labels)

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
            "Training epochs contain non-finite values."
        )

    if labels.ndim != 1:
        raise ValueError(
            "labels must be a one-dimensional array."
        )

    if len(labels) != epochs.shape[0]:
        raise ValueError(
            "The number of labels must match the number of epochs."
        )

    _validate_class_labels(labels)

    classes = np.unique(labels)

    if len(classes) < 2:
        raise ValueError(
            "CSP requires at least two distinct classes."
        )

    if (
        not isinstance(n_components, (int, np.integer))
        or isinstance(n_components, (bool, np.bool_))
        or not 1 <= n_components <= epochs.shape[1]
    ):
        raise ValueError(
            "n_components must be a positive integer no greater "
            "than the number of EEG channels."
        )

    if not isinstance(log, (bool, np.bool_)):
        raise ValueError("log must be a boolean.")

    if not isinstance(norm_trace, (bool, np.bool_)):
        raise ValueError("norm_trace must be a boolean.")

    if reg is not None:
        if isinstance(reg, (int, float, np.integer, np.floating)):
            if not np.isfinite(reg) or not 0 <= reg <= 1:
                raise ValueError(
                    "Numerical reg values must be between 0 and 1."
                )
        elif not isinstance(reg, str):
            raise ValueError(
                "reg must be None, a numerical value, or a string."
            )

    # ----------------------------------------
    # 2. Configure CSP
    # ----------------------------------------

    csp = CSP(
        n_components=n_components,
        reg=reg,
        log=log,
        norm_trace=norm_trace,
        transform_into="average_power"
    )

    # ----------------------------------------
    # 3. Fit CSP using training data only
    # ----------------------------------------

    csp.fit(epochs, labels)

    return csp


def transform_csp_features(
    csp: CSP,
    epochs: np.ndarray
) -> np.ndarray:
    """
    Transform EEG epochs into CSP spatial features.

    Uses an already-fitted CSP transformer.

    Parameters
    ----------
    csp : CSP
        Previously fitted MNE CSP transformer.

    epochs : np.ndarray
        EEG data with shape
        (trials, channels, samples).

    Returns
    -------
    np.ndarray
        CSP feature matrix with shape
        (trials, n_components).
    """

    # ----------------------------------------
    # 1. Validate input data
    # ----------------------------------------

    if not isinstance(csp, CSP):
        raise TypeError(
            "csp must be a fitted MNE CSP instance."
        )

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
            "Epochs contain non-finite values."
        )

    # Check compatibility with the fitted transformer.
    if not hasattr(csp, "filters_"):
        raise ValueError(
            "CSP transformer has not been fitted."
        )

    if epochs.shape[1] != csp.filters_.shape[1]:
        raise ValueError(
            "The number of EEG channels does not match "
            "the fitted CSP transformer."
        )

    # ----------------------------------------
    # 2. Transform epochs
    # ----------------------------------------

    features = csp.transform(epochs)

    features = np.asarray(features, dtype=np.float64)

    if not np.isfinite(features).all():
        raise ValueError(
            "CSP transformation produced non-finite features."
        )

    return features
