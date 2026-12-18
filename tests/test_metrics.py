
import numpy as np
import pytest

from eeg_project.evaluation.metrics import calculate_classification_metrics


@pytest.fixture
def classification_data():
    """Provide synthetic four-class classification data."""

    y_true = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1,
        2, 2, 2, 2,
        3, 3, 3, 3,
    ])

    y_pred = np.array([
        0, 0, 0, 1,
        1, 1, 2, 1,
        2, 2, 2, 3,
        3, 3, 0, 3,
    ])

    labels = [0, 1, 2, 3]

    class_names = [
        "left_hand",
        "right_hand",
        "both_feet",
        "tongue",
    ]

    return y_true, y_pred, labels, class_names


def test_classification_metrics_values(classification_data):
    """Check that classification metrics have the expected values."""

    y_true, y_pred, labels, class_names = classification_data

    results = calculate_classification_metrics(
        y_true,
        y_pred,
        labels=labels,
        class_names=class_names,
    )

    assert np.isclose(results["accuracy"], 0.75)
    assert np.isclose(results["balanced_accuracy"], 0.75)
    assert np.isclose(results["macro_f1"], 0.75)


def test_confusion_matrix(classification_data):
    """Check confusion matrix values and class ordering."""

    y_true, y_pred, labels, class_names = classification_data

    results = calculate_classification_metrics(
        y_true,
        y_pred,
        labels=labels,
        class_names=class_names,
    )

    expected_matrix = np.array([
        [3, 1, 0, 0],
        [0, 3, 1, 0],
        [0, 0, 3, 1],
        [1, 0, 0, 3],
    ])

    np.testing.assert_array_equal(
        results["confusion_matrix"],
        expected_matrix,
    )

    np.testing.assert_array_equal(
        results["labels"],
        labels,
    )


def test_classification_report(classification_data):
    """Check that the classification report contains all classes."""

    y_true, y_pred, labels, class_names = classification_data

    results = calculate_classification_metrics(
        y_true,
        y_pred,
        labels=labels,
        class_names=class_names,
    )

    report = results["classification_report"]

    for class_name in class_names:
        assert class_name in report
        assert np.isclose(report[class_name]["f1-score"], 0.75)

    assert "macro avg" in report
    assert "weighted avg" in report


def test_metrics_without_explicit_labels(classification_data):
    """Check that class labels can be inferred automatically."""

    y_true, y_pred, _, _ = classification_data

    results = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    np.testing.assert_array_equal(
        results["labels"],
        [0, 1, 2, 3],
    )


def test_mismatched_array_lengths():
    """Reject arrays containing different numbers of samples."""

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [0, 1, 2],
            [0, 1],
        )


def test_multidimensional_arrays():
    """Reject multidimensional classification labels."""

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [[0, 1], [1, 2]],
            [[0, 1], [1, 2]],
        )


def test_empty_arrays():
    """Reject empty classification arrays."""

    with pytest.raises(ValueError):
        calculate_classification_metrics([], [])


def test_missing_class_labels():
    """Reject explicit labels that omit observed classes."""

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [0, 1, 2],
            [0, 1, 2],
            labels=[0, 1],
        )


def test_incorrect_number_of_class_names():
    """Reject class names that do not match the label count."""

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [0, 1, 2],
            [0, 1, 2],
            labels=[0, 1, 2],
            class_names=["left_hand", "right_hand"],
        )


def test_duplicate_class_names():
    """Reject duplicate human-readable class names."""

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            labels=[0, 1],
            class_names=["class", "class"],
        )


def test_duplicate_class_labels():
    """Reject duplicate explicit class labels."""

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            labels=[0, 1, 1],
        )


def test_non_finite_numeric_labels():
    """Reject NaN and infinite numeric class labels."""

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [0, 1, np.nan],
            [0, 1, 2],
        )

    with pytest.raises(ValueError):
        calculate_classification_metrics(
            [0, 1, 2],
            [0, 1, np.inf],
        )
