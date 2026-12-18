
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from sklearn.utils.multiclass import unique_labels


def calculate_classification_metrics(
    y_true,
    y_pred,
    labels=None,
    class_names=None,
):
    """
    Calculate classification metrics for a multi-class EEG classification task.

    Parameters
    ----------
    y_true : array-like
        Ground-truth class labels.

    y_pred : array-like
        Predicted class labels.

    labels : array-like, optional
        Explicit class label order. Useful for ensuring consistent confusion
        matrix ordering across participants and experimental conditions.

    class_names : list of str, optional
        Human-readable names corresponding to the labels.

    Returns
    -------
    dict
        Dictionary containing accuracy, balanced accuracy, macro-F1,
        confusion matrix, labels, and classification report.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # --------------------------------------------------
    # Validate input dimensions
    # --------------------------------------------------

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "y_true and y_pred must be one-dimensional arrays."
        )

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError(
            "y_true and y_pred must not be empty."
        )

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must contain the same number of samples."
        )

    # --------------------------------------------------
    # Validate numeric labels when applicable
    # --------------------------------------------------

    if y_true.dtype.kind in "fc" and not np.all(np.isfinite(y_true)):
        raise ValueError("y_true contains non-finite values.")

    if y_pred.dtype.kind in "fc" and not np.all(np.isfinite(y_pred)):
        raise ValueError("y_pred contains non-finite values.")

    # --------------------------------------------------
    # Determine and validate class labels
    # --------------------------------------------------

    if labels is None:
        labels = unique_labels(y_true, y_pred)
    else:
        labels = np.asarray(labels)

        if labels.ndim != 1:
            raise ValueError("labels must be one-dimensional.")

        if len(labels) == 0:
            raise ValueError("labels must not be empty.")

        if len(np.unique(labels)) != len(labels):
            raise ValueError("labels must not contain duplicates.")

        observed_labels = unique_labels(y_true, y_pred)

        if not np.all(np.isin(observed_labels, labels)):
            raise ValueError(
                "labels must include every class found in y_true and y_pred."
            )

    # --------------------------------------------------
    # Validate class names
    # --------------------------------------------------

    if class_names is not None:
        if len(class_names) != len(labels):
            raise ValueError(
                "class_names must contain one name for each label."
            )

        if len(set(class_names)) != len(class_names):
            raise ValueError(
                "class_names must contain unique names."
            )

    # --------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # --------------------------------------------------
    # Return results
    # --------------------------------------------------

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": matrix,
        "labels": labels,
        "classification_report": report,
    }
