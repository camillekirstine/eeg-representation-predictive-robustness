
import numpy as np
import pytest

from eeg_project.evaluation.robustness import calculate_robustness_metrics


def test_normal_performance_degradation():
    """Check absolute and relative performance degradation."""

    results = calculate_robustness_metrics(
        clean_score=0.80,
        degraded_score=0.60,
    )

    assert np.isclose(results["clean_score"], 0.80)
    assert np.isclose(results["degraded_score"], 0.60)
    assert np.isclose(results["performance_drop"], 0.20)
    assert np.isclose(results["relative_drop"], 0.25)


def test_improved_performance_under_degradation():
    """Allow negative performance drops when performance improves."""

    results = calculate_robustness_metrics(
        clean_score=0.80,
        degraded_score=0.90,
    )

    assert np.isclose(results["performance_drop"], -0.10)
    assert np.isclose(results["relative_drop"], -0.125)


def test_zero_clean_performance():
    """Return NaN for relative drop when the clean score is zero."""

    results = calculate_robustness_metrics(
        clean_score=0.0,
        degraded_score=0.0,
    )

    assert np.isclose(results["performance_drop"], 0.0)
    assert np.isnan(results["relative_drop"])


def test_boundary_values():
    """Check maximum possible performance degradation."""

    results = calculate_robustness_metrics(
        clean_score=1.0,
        degraded_score=0.0,
    )

    assert np.isclose(results["performance_drop"], 1.0)
    assert np.isclose(results["relative_drop"], 1.0)


@pytest.mark.parametrize(
    "clean_score, degraded_score",
    [
        (-0.1, 0.5),
        (0.5, 1.1),
        (np.nan, 0.5),
        (0.5, np.inf),
        ("invalid", 0.5),
        ([0.8], 0.5),
    ],
)
def test_invalid_inputs(clean_score, degraded_score):
    """Reject invalid or non-scalar performance scores."""

    with pytest.raises(ValueError):
        calculate_robustness_metrics(
            clean_score,
            degraded_score,
        )
