
import numpy as np


def calculate_robustness_metrics(
    clean_score,
    degraded_score,
):
    """
    Calculate performance degradation relative to a clean reference condition.

    Parameters
    ----------
    clean_score : float
        Classification metric measured under clean signal conditions.

    degraded_score : float
        The same classification metric measured under degraded signal
        conditions.

    Returns
    -------
    dict
        Dictionary containing:
        - clean_score
        - degraded_score
        - performance_drop
        - relative_drop

    Notes
    -----
    Performance drop is calculated as:

        clean_score - degraded_score

    Relative drop is calculated as:

        performance_drop / clean_score

    If clean_score is zero, relative_drop is undefined and returned as NaN.

    Negative performance drops are preserved. They indicate that performance
    improved under the degraded condition.
    """

    # --------------------------------------------------
    # Validate inputs
    # --------------------------------------------------

    if not np.isscalar(clean_score) or not np.isscalar(degraded_score):
        raise ValueError(
            "clean_score and degraded_score must be scalar values."
        )

    try:
        clean_score = float(clean_score)
        degraded_score = float(degraded_score)
    except (TypeError, ValueError):
        raise ValueError(
            "clean_score and degraded_score must be numeric."
        ) from None

    if not np.isfinite(clean_score) or not np.isfinite(degraded_score):
        raise ValueError(
            "clean_score and degraded_score must be finite."
        )

    if not 0.0 <= clean_score <= 1.0:
        raise ValueError(
            "clean_score must be between 0.0 and 1.0."
        )

    if not 0.0 <= degraded_score <= 1.0:
        raise ValueError(
            "degraded_score must be between 0.0 and 1.0."
        )

    # --------------------------------------------------
    # Calculate performance degradation
    # --------------------------------------------------

    performance_drop = clean_score - degraded_score

    if clean_score == 0.0:
        relative_drop = np.nan
    else:
        relative_drop = performance_drop / clean_score

    # --------------------------------------------------
    # Return results
    # --------------------------------------------------

    return {
        "clean_score": clean_score,
        "degraded_score": degraded_score,
        "performance_drop": performance_drop,
        "relative_drop": relative_drop,
    }
