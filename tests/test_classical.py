
import numpy as np
import pytest

from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from eeg_project.models.classical import (
    build_classical_model,
    fit_classical_model,
    predict_classical_model,
    predict_classical_probabilities,
)


@pytest.fixture
def synthetic_data():
    """Create reproducible four-class classification data."""

    rng = np.random.default_rng(42)

    n_trials_per_class = 30
    n_features = 12

    labels = np.repeat(
        [0, 1, 2, 3],
        n_trials_per_class,
    )

    features = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(len(labels), n_features),
    )

    # Introduce class-specific feature patterns.
    for class_label in range(4):
        class_mask = labels == class_label
        features[class_mask, class_label] += 3.0

    return features, labels


@pytest.fixture
def training_data(synthetic_data):
    """Return a reproducible training subset."""

    features, labels = synthetic_data

    return features[:100], labels[:100]


@pytest.fixture
def fitted_lda(synthetic_data):
    """Return a fitted LDA classifier."""

    features, labels = synthetic_data

    model = build_classical_model("LDA")

    return fit_classical_model(
        model,
        features,
        labels,
    )


@pytest.fixture
def fitted_svm(synthetic_data):
    """Return a fitted calibrated RBF-SVM classifier."""

    features, labels = synthetic_data

    model = build_classical_model("SVM_RBF")

    return fit_classical_model(
        model,
        features,
        labels,
    )


# --------------------------------------------------
# MODEL CONSTRUCTION
# --------------------------------------------------

def test_builds_lda_model():
    """Ensure LDA construction returns the correct estimator."""

    model = build_classical_model("LDA")

    assert isinstance(model, LinearDiscriminantAnalysis)


def test_builds_svm_rbf_model():
    """Ensure SVM_RBF construction returns a calibrated classifier."""

    model = build_classical_model("SVM_RBF")

    assert isinstance(model, CalibratedClassifierCV)


def test_svm_uses_five_fold_calibration():
    """Ensure SVM probability calibration uses five folds."""

    model = build_classical_model("SVM_RBF")

    assert model.cv == 5
    assert model.method == "sigmoid"
    assert model.ensemble is False


def test_svm_uses_standard_scaling_pipeline():
    """Ensure the SVM estimator includes feature standardisation."""

    model = build_classical_model("SVM_RBF")

    assert isinstance(model.estimator, Pipeline)

    assert isinstance(
        model.estimator.named_steps["scaler"],
        StandardScaler,
    )


def test_svm_uses_rbf_kernel():
    """Ensure the SVM uses an RBF kernel."""

    model = build_classical_model("SVM_RBF")

    svc = model.estimator.named_steps["svc"]

    assert isinstance(svc, SVC)
    assert svc.kernel == "rbf"
    assert svc.C == 1.0
    assert svc.gamma == "scale"


def test_model_name_is_case_insensitive():
    """Ensure model names are normalised to uppercase."""

    model_lower = build_classical_model("lda")
    model_upper = build_classical_model("LDA")

    assert isinstance(model_lower, LinearDiscriminantAnalysis)
    assert isinstance(model_upper, LinearDiscriminantAnalysis)


def test_svm_model_name_is_case_insensitive():
    """Ensure SVM_RBF can be provided in lowercase."""

    model = build_classical_model("svm_rbf")

    assert isinstance(model, CalibratedClassifierCV)


def test_random_state_is_passed_to_svm():
    """Ensure the configured random state reaches the SVM estimator."""

    model = build_classical_model(
        "SVM_RBF",
        random_state=123,
    )

    svc = model.estimator.named_steps["svc"]

    assert svc.random_state == 123


def test_models_are_unfitted_when_constructed():
    """Ensure model construction does not fit the estimator."""

    lda = build_classical_model("LDA")
    svm = build_classical_model("SVM_RBF")

    assert not hasattr(lda, "classes_")
    assert not hasattr(svm, "classes_")


def test_rejects_non_string_model_name():
    """Require model_name to be a string."""

    with pytest.raises(TypeError, match="model_name"):
        build_classical_model(123)


def test_rejects_unsupported_model():
    """Reject model names that are not supported."""

    with pytest.raises(ValueError, match="Unsupported model"):
        build_classical_model("RANDOM_FOREST")


# --------------------------------------------------
# MODEL FITTING
# --------------------------------------------------

@pytest.mark.parametrize(
    "model_name",
    ["LDA", "SVM_RBF"],
)
def test_fit_returns_fitted_model(synthetic_data, model_name):
    """Ensure fitting returns a fitted estimator."""

    features, labels = synthetic_data

    model = build_classical_model(model_name)

    fitted_model = fit_classical_model(
        model,
        features,
        labels,
    )

    assert fitted_model is model
    assert hasattr(fitted_model, "classes_")


@pytest.mark.parametrize(
    "model_name",
    ["LDA", "SVM_RBF"],
)
def test_fitted_model_contains_all_classes(synthetic_data, model_name):
    """Ensure fitted classifiers retain all four class labels."""

    features, labels = synthetic_data

    model = build_classical_model(model_name)

    fit_classical_model(
        model,
        features,
        labels,
    )

    np.testing.assert_array_equal(
        model.classes_,
        np.array([0, 1, 2, 3]),
    )


def test_lda_fitting(synthetic_data):
    """Ensure LDA can be fitted using the synthetic data."""

    features, labels = synthetic_data

    model = build_classical_model("LDA")

    fit_classical_model(
        model,
        features,
        labels,
    )

    assert model.means_.shape == (4, features.shape[1])


def test_svm_fitting(synthetic_data):
    """Ensure calibrated SVM fitting completes successfully."""

    features, labels = synthetic_data

    model = build_classical_model("SVM_RBF")

    fit_classical_model(
        model,
        features,
        labels,
    )

    assert len(model.calibrated_classifiers_) == 1


def test_svm_scaler_is_fitted_on_training_data(training_data):
    """Ensure SVM standardisation uses training data statistics."""

    features, labels = training_data

    model = build_classical_model("SVM_RBF")

    fit_classical_model(
        model,
        features,
        labels,
    )

    fitted_pipeline = model.calibrated_classifiers_[0].estimator
    fitted_scaler = fitted_pipeline.named_steps["scaler"]

    np.testing.assert_allclose(
        fitted_scaler.mean_,
        features.mean(axis=0),
    )


def test_svm_scaler_has_training_feature_dimensions(training_data):
    """Ensure the fitted scaler retains the training feature count."""

    features, labels = training_data

    model = build_classical_model("SVM_RBF")

    fit_classical_model(
        model,
        features,
        labels,
    )

    fitted_pipeline = model.calibrated_classifiers_[0].estimator
    fitted_scaler = fitted_pipeline.named_steps["scaler"]

    assert fitted_scaler.n_features_in_ == features.shape[1]


def test_fitting_does_not_modify_original_features(training_data):
    """Ensure fitting does not modify the supplied feature matrix."""

    features, labels = training_data
    original_features = features.copy()

    model = build_classical_model("LDA")

    fit_classical_model(
        model,
        features,
        labels,
    )

    np.testing.assert_array_equal(
        features,
        original_features,
    )


# --------------------------------------------------
# CLASS PREDICTIONS
# --------------------------------------------------

@pytest.mark.parametrize(
    "fixture_name",
    ["fitted_lda", "fitted_svm"],
)
def test_prediction_output_shape(
    request,
    synthetic_data,
    fixture_name,
):
    """Ensure predictions contain one label per trial."""

    model = request.getfixturevalue(fixture_name)

    features, _ = synthetic_data

    predictions = predict_classical_model(
        model,
        features,
    )

    assert predictions.shape == (len(features),)


@pytest.mark.parametrize(
    "fixture_name",
    ["fitted_lda", "fitted_svm"],
)
def test_predictions_contain_known_classes(
    request,
    synthetic_data,
    fixture_name,
):
    """Ensure predictions belong to the fitted class set."""

    model = request.getfixturevalue(fixture_name)

    features, _ = synthetic_data

    predictions = predict_classical_model(
        model,
        features,
    )

    assert np.isin(
        predictions,
        model.classes_,
    ).all()


@pytest.mark.parametrize(
    "fixture_name",
    ["fitted_lda", "fitted_svm"],
)
def test_prediction_is_reproducible(
    request,
    synthetic_data,
    fixture_name,
):
    """Ensure repeated predictions produce identical results."""

    model = request.getfixturevalue(fixture_name)

    features, _ = synthetic_data

    predictions_1 = predict_classical_model(
        model,
        features,
    )

    predictions_2 = predict_classical_model(
        model,
        features,
    )

    np.testing.assert_array_equal(
        predictions_1,
        predictions_2,
    )


def test_prediction_accepts_different_number_of_trials(fitted_lda):
    """Ensure prediction accepts a smaller test dataset."""

    predictions = predict_classical_model(
        fitted_lda,
        np.ones((10, 12)),
    )

    assert predictions.shape == (10,)


def test_prediction_rejects_unfitted_model():
    """Reject prediction before model fitting."""

    model = build_classical_model("LDA")

    with pytest.raises(ValueError, match="must be fitted"):
        predict_classical_model(
            model,
            np.ones((10, 12)),
        )


# --------------------------------------------------
# PROBABILITY PREDICTIONS
# --------------------------------------------------

@pytest.mark.parametrize(
    "fixture_name",
    ["fitted_lda", "fitted_svm"],
)
def test_probability_output_shape(
    request,
    synthetic_data,
    fixture_name,
):
    """Ensure probability dimensions match trials and classes."""

    model = request.getfixturevalue(fixture_name)

    features, _ = synthetic_data

    probabilities = predict_classical_probabilities(
        model,
        features,
    )

    assert probabilities.shape == (len(features), 4)


@pytest.mark.parametrize(
    "fixture_name",
    ["fitted_lda", "fitted_svm"],
)
def test_probabilities_are_finite(
    request,
    synthetic_data,
    fixture_name,
):
    """Ensure probability estimates contain only finite values."""

    model = request.getfixturevalue(fixture_name)

    features, _ = synthetic_data

    probabilities = predict_classical_probabilities(
        model,
        features,
    )

    assert np.isfinite(probabilities).all()


@pytest.mark.parametrize(
    "fixture_name",
    ["fitted_lda", "fitted_svm"],
)
def test_probabilities_are_between_zero_and_one(
    request,
    synthetic_data,
    fixture_name,
):
    """Ensure all probability estimates are valid."""

    model = request.getfixturevalue(fixture_name)

    features, _ = synthetic_data

    probabilities = predict_classical_probabilities(
        model,
        features,
    )

    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


@pytest.mark.parametrize(
    "fixture_name",
    ["fitted_lda", "fitted_svm"],
)
def test_probability_rows_sum_to_one(
    request,
    synthetic_data,
    fixture_name,
):
    """Ensure class probabilities sum to one for each trial."""

    model = request.getfixturevalue(fixture_name)

    features, _ = synthetic_data

    probabilities = predict_classical_probabilities(
        model,
        features,
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(features)),
        atol=1e-7,
    )


def test_probability_predictions_reject_unfitted_model():
    """Reject probability estimation before model fitting."""

    model = build_classical_model("LDA")

    with pytest.raises(ValueError, match="must be fitted"):
        predict_classical_probabilities(
            model,
            np.ones((10, 12)),
        )


def test_probability_predictions_require_predict_proba():
    """Reject fitted classifiers without probability support."""

    model = LinearSVC()

    model.fit(
        np.array([
            [0.0, 0.0],
            [0.1, 0.2],
            [1.0, 1.0],
            [1.1, 1.2],
        ]),
        np.array([0, 0, 1, 1]),
    )

    with pytest.raises(ValueError, match="does not support predict_proba"):
        predict_classical_probabilities(
            model,
            np.array([
                [0.2, 0.1],
                [1.2, 1.1],
            ]),
        )


# --------------------------------------------------
# INPUT VALIDATION: FITTING
# --------------------------------------------------

def test_fit_rejects_invalid_feature_dimensions():
    """Reject feature matrices that are not two-dimensional."""

    with pytest.raises(ValueError, match="shape"):
        fit_classical_model(
            build_classical_model("LDA"),
            np.ones(12),
            np.repeat([0, 1], 6),
        )


@pytest.mark.parametrize(
    "shape",
    [
        (0, 12),
        (10, 0),
    ],
)
def test_fit_rejects_empty_feature_dimensions(shape):
    """Reject empty feature matrices."""

    with pytest.raises(ValueError, match="at least one"):
        fit_classical_model(
            build_classical_model("LDA"),
            np.zeros(shape),
            np.zeros(shape[0]),
        )


def test_fit_rejects_non_finite_features():
    """Reject feature matrices containing non-finite values."""

    features = np.ones((10, 6))
    features[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        fit_classical_model(
            build_classical_model("LDA"),
            features,
            np.repeat([0, 1], 5),
        )


def test_fit_rejects_multidimensional_labels():
    """Require labels to be one-dimensional."""

    with pytest.raises(ValueError, match="one-dimensional"):
        fit_classical_model(
            build_classical_model("LDA"),
            np.ones((10, 6)),
            np.zeros((10, 1)),
        )


def test_fit_rejects_mismatched_label_count():
    """Ensure the number of labels matches the number of trials."""

    with pytest.raises(ValueError, match="match"):
        fit_classical_model(
            build_classical_model("LDA"),
            np.ones((10, 6)),
            np.zeros(9),
        )


def test_fit_rejects_non_finite_labels():
    """Reject labels containing non-finite values."""

    labels = np.repeat([0.0, 1.0], 5)
    labels[0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        fit_classical_model(
            build_classical_model("LDA"),
            np.ones((10, 6)),
            labels,
        )


def test_fit_rejects_single_class():
    """Require at least two distinct classes."""

    with pytest.raises(ValueError, match="at least two"):
        fit_classical_model(
            build_classical_model("LDA"),
            np.ones((10, 6)),
            np.zeros(10),
        )


# --------------------------------------------------
# INPUT VALIDATION: PREDICTION
# --------------------------------------------------

@pytest.mark.parametrize(
    "prediction_function",
    [
        predict_classical_model,
        predict_classical_probabilities,
    ],
)
def test_prediction_functions_reject_invalid_dimensions(
    fitted_lda,
    prediction_function,
):
    """Reject prediction input that is not two-dimensional."""

    with pytest.raises(ValueError, match="shape"):
        prediction_function(
            fitted_lda,
            np.ones(12),
        )


@pytest.mark.parametrize(
    "prediction_function",
    [
        predict_classical_model,
        predict_classical_probabilities,
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        (0, 12),
        (10, 0),
    ],
)
def test_prediction_functions_reject_empty_features(
    fitted_lda,
    prediction_function,
    shape,
):
    """Reject prediction input containing empty dimensions."""

    with pytest.raises(ValueError, match="at least one"):
        prediction_function(
            fitted_lda,
            np.zeros(shape),
        )


@pytest.mark.parametrize(
    "prediction_function",
    [
        predict_classical_model,
        predict_classical_probabilities,
    ],
)
def test_prediction_functions_reject_non_finite_features(
    fitted_lda,
    prediction_function,
):
    """Reject prediction input containing non-finite values."""

    features = np.ones((10, 12))
    features[0, 0] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        prediction_function(
            fitted_lda,
            features,
        )
