
# ============================================
# CLASSICAL MACHINE LEARNING MODELS
# src/eeg_project/models/classical.py
# ============================================

import numpy as np

from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _validate_class_labels(labels: np.ndarray) -> None:
    """
    Validate numerical or categorical class labels.

    Supports numerical labels, strings and object arrays
    containing valid scalar labels.
    """

    if labels.dtype.kind in {"f", "c"}:

        if not np.isfinite(labels).all():
            raise ValueError(
                "labels contain non-finite values."
            )

    elif labels.dtype.kind in {"U", "S"}:

        if any(not str(label).strip() for label in labels):
            raise ValueError(
                "labels contain empty values."
            )

    elif labels.dtype.kind == "O":

        for label in labels:

            if label is None:
                raise ValueError(
                    "labels contain missing values."
                )

            if isinstance(label, (float, np.floating)):
                if not np.isfinite(label):
                    raise ValueError(
                        "labels contain non-finite values."
                    )

            if isinstance(label, (str, np.str_)):
                if not str(label).strip():
                    raise ValueError(
                        "labels contain empty values."
                    )

    elif labels.dtype.kind not in {"b", "i", "u"}:

        raise ValueError(
            "labels must contain numerical or categorical "
            "scalar values."
        )


def build_classical_model(
    model_name: str,
    random_state: int = 42
):
    """
    Build a classical machine learning classifier.

    Supported models
    ----------------
    LDA
        Linear Discriminant Analysis.

    SVM_RBF
        Support Vector Machine with an RBF kernel.
        Features are standardised before classification.
        Probability estimates use cross-validated calibration.

    Parameters
    ----------
    model_name : str
        Name of the model to construct.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    estimator
        An unfitted scikit-learn estimator or pipeline.
    """

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")

    model_name = model_name.upper()

    if model_name == "LDA":

        model = LinearDiscriminantAnalysis()

    elif model_name == "SVM_RBF":

        svm_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    random_state=random_state
                )
            )
        ])

        model = CalibratedClassifierCV(
            estimator=svm_pipeline,
            method="sigmoid",
            cv=5,
            ensemble=False
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            "Supported models are 'LDA' and 'SVM_RBF'."
        )

    return model


def fit_classical_model(
    model,
    features: np.ndarray,
    labels: np.ndarray
):
    """
    Fit a classical classifier.

    Parameters
    ----------
    model
        An unfitted scikit-learn estimator.

    features : np.ndarray
        Training feature matrix with shape
        (trials, features).

    labels : np.ndarray
        Numerical or categorical training class labels.

    Returns
    -------
    estimator
        Fitted classifier.
    """

    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)

    if features.ndim != 2:
        raise ValueError(
            "features must have shape (trials, features)."
        )

    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(
            "features must contain at least one trial and one feature."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "features contain non-finite values."
        )

    if labels.ndim != 1:
        raise ValueError(
            "labels must be a one-dimensional array."
        )

    if len(labels) != features.shape[0]:
        raise ValueError(
            "The number of labels must match the number of trials."
        )

    _validate_class_labels(labels)

    if len(np.unique(labels)) < 2:
        raise ValueError(
            "Classification requires at least two distinct classes."
        )

    model.fit(features, labels)

    return model


def predict_classical_model(
    model,
    features: np.ndarray
) -> np.ndarray:
    """
    Generate class predictions using a fitted classifier.

    Parameters
    ----------
    model
        Fitted scikit-learn estimator.

    features : np.ndarray
        Feature matrix with shape (trials, features).

    Returns
    -------
    np.ndarray
        Predicted class labels.
    """

    features = np.asarray(features, dtype=np.float64)

    if features.ndim != 2:
        raise ValueError(
            "features must have shape (trials, features)."
        )

    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(
            "features must contain at least one trial and one feature."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "features contain non-finite values."
        )

    if not hasattr(model, "classes_"):
        raise ValueError(
            "The model must be fitted before making predictions."
        )

    return model.predict(features)


def predict_classical_probabilities(
    model,
    features: np.ndarray
) -> np.ndarray:
    """
    Generate class probability estimates.

    Parameters
    ----------
    model
        Fitted classifier supporting predict_proba.

    features : np.ndarray
        Feature matrix with shape (trials, features).

    Returns
    -------
    np.ndarray
        Probability matrix with shape
        (trials, number of classes).
    """

    features = np.asarray(features, dtype=np.float64)

    if features.ndim != 2:
        raise ValueError(
            "features must have shape (trials, features)."
        )

    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(
            "features must contain at least one trial and one feature."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "features contain non-finite values."
        )

    if not hasattr(model, "classes_"):
        raise ValueError(
            "The model must be fitted before estimating probabilities."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The selected model does not support predict_proba."
        )

    probabilities = model.predict_proba(features)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probability estimation produced non-finite values."
        )

    return probabilities
