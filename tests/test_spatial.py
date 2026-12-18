
import numpy as np
import pytest
from mne.decoding import CSP

from eeg_project.features.spatial import (
    fit_csp_transformer,
    transform_csp_features,
)


@pytest.fixture
def synthetic_eeg():
    """Create reproducible multiclass EEG data with class-specific spatial patterns."""

    rng = np.random.default_rng(42)

    n_trials = 90
    n_channels = 6
    n_samples = 250

    labels = np.repeat([0, 1, 2], 30)

    epochs = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(n_trials, n_channels, n_samples),
    )

    # Give each class a distinct dominant spatial channel.
    for trial_idx, label in enumerate(labels):
        epochs[trial_idx, label] *= 3.0

    return epochs, labels


@pytest.fixture
def fitted_csp(synthetic_eeg):
    """Return a fitted CSP transformer."""

    epochs, labels = synthetic_eeg

    return fit_csp_transformer(
        epochs,
        labels,
        n_components=4,
    )


# --------------------------------------------------
# CSP FITTING
# --------------------------------------------------

def test_returns_mne_csp_instance(synthetic_eeg):
    """Ensure fitting returns an MNE CSP instance."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
        n_components=4,
    )

    assert isinstance(csp, CSP)


def test_csp_is_fitted(synthetic_eeg):
    """Ensure fitting produces spatial filters."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
        n_components=4,
    )

    assert hasattr(csp, "filters_")
    assert hasattr(csp, "patterns_")


def test_default_number_of_components(synthetic_eeg):
    """Ensure the default configuration retains six components."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
    )

    assert csp.n_components == 6


def test_custom_number_of_components(synthetic_eeg):
    """Ensure a custom component count is retained."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
        n_components=3,
    )

    assert csp.n_components == 3


def test_csp_supports_multiclass_data(synthetic_eeg):
    """Ensure CSP can be fitted with more than two classes."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
        n_components=4,
    )

    assert len(csp.classes_) == 3


def test_csp_accepts_two_classes(synthetic_eeg):
    """Ensure CSP also supports binary classification."""

    epochs, labels = synthetic_eeg

    binary_mask = labels != 2

    csp = fit_csp_transformer(
        epochs[binary_mask],
        labels[binary_mask],
        n_components=4,
    )

    assert len(csp.classes_) == 2


def test_csp_configuration(synthetic_eeg):
    """Ensure the configured CSP parameters are passed correctly."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
        n_components=4,
        reg=0.1,
        log=False,
        norm_trace=True,
    )

    assert csp.n_components == 4
    assert csp.reg == 0.1
    assert csp.log is False
    assert csp.norm_trace is True
    assert csp.transform_into == "average_power"


def test_csp_accepts_no_regularisation(synthetic_eeg):
    """Ensure None is accepted as the regularisation setting."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
        reg=None,
    )

    assert csp.reg is None


@pytest.mark.parametrize("reg", [0.0, 1.0])
def test_csp_accepts_regularisation_boundaries(synthetic_eeg, reg):
    """Ensure numerical regularisation boundaries are accepted."""

    epochs, labels = synthetic_eeg

    csp = fit_csp_transformer(
        epochs,
        labels,
        reg=reg,
    )

    assert csp.reg == reg


# --------------------------------------------------
# CSP TRANSFORMATION
# --------------------------------------------------

def test_transform_output_shape(synthetic_eeg, fitted_csp):
    """Ensure transformation returns trials by components."""

    epochs, _ = synthetic_eeg

    features = transform_csp_features(
        fitted_csp,
        epochs,
    )

    assert features.shape == (90, 4)


def test_transform_returns_two_dimensional_array(
    synthetic_eeg,
    fitted_csp,
):
    """Ensure transformed features are two-dimensional."""

    epochs, _ = synthetic_eeg

    features = transform_csp_features(
        fitted_csp,
        epochs,
    )

    assert features.ndim == 2


def test_transform_returns_finite_features(
    synthetic_eeg,
    fitted_csp,
):
    """Ensure transformed features contain only finite values."""

    epochs, _ = synthetic_eeg

    features = transform_csp_features(
        fitted_csp,
        epochs,
    )

    assert np.isfinite(features).all()


def test_transform_is_reproducible(
    synthetic_eeg,
    fitted_csp,
):
    """Ensure transforming identical epochs produces identical features."""

    epochs, _ = synthetic_eeg

    features_1 = transform_csp_features(
        fitted_csp,
        epochs,
    )

    features_2 = transform_csp_features(
        fitted_csp,
        epochs,
    )

    np.testing.assert_array_equal(
        features_1,
        features_2,
    )


def test_transform_accepts_different_number_of_trials(
    synthetic_eeg,
    fitted_csp,
):
    """Ensure fitted CSP can transform a different number of trials."""

    epochs, _ = synthetic_eeg

    test_epochs = epochs[:12]

    features = transform_csp_features(
        fitted_csp,
        test_epochs,
    )

    assert features.shape == (12, 4)


def test_transform_does_not_change_fitted_filters(
    synthetic_eeg,
    fitted_csp,
):
    """Ensure transforming test data does not refit or modify CSP filters."""

    epochs, _ = synthetic_eeg

    original_filters = fitted_csp.filters_.copy()
    test_epochs = epochs[:15]

    transform_csp_features(
        fitted_csp,
        test_epochs,
    )

    np.testing.assert_array_equal(
        fitted_csp.filters_,
        original_filters,
    )


def test_training_and_test_transforms_use_same_filters(
    synthetic_eeg,
    fitted_csp,
):
    """Ensure training and test features use the same fitted spatial filters."""

    epochs, _ = synthetic_eeg

    training_epochs = epochs[:60]
    test_epochs = epochs[60:]

    filters_before = fitted_csp.filters_.copy()

    training_features = transform_csp_features(
        fitted_csp,
        training_epochs,
    )

    test_features = transform_csp_features(
        fitted_csp,
        test_epochs,
    )

    assert training_features.shape == (60, 4)
    assert test_features.shape == (30, 4)

    np.testing.assert_array_equal(
        fitted_csp.filters_,
        filters_before,
    )


# --------------------------------------------------
# INPUT VALIDATION: FITTING
# --------------------------------------------------

def test_rejects_invalid_epoch_dimensions():
    """Reject training data that is not three-dimensional."""

    with pytest.raises(ValueError, match="shape"):
        fit_csp_transformer(
            np.zeros((10, 250)),
            np.repeat([0, 1], 5),
        )


@pytest.mark.parametrize(
    "shape",
    [
        (0, 6, 250),
        (10, 0, 250),
        (10, 6, 0),
    ],
)
def test_rejects_empty_epoch_dimensions(shape):
    """Reject training data containing empty dimensions."""

    with pytest.raises(ValueError, match="dimensions"):
        fit_csp_transformer(
            np.zeros(shape),
            np.zeros(10),
        )


def test_rejects_non_finite_training_epochs():
    """Reject training epochs containing NaN values."""

    epochs = np.ones((10, 6, 250))
    epochs[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        fit_csp_transformer(
            epochs,
            np.repeat([0, 1], 5),
        )


def test_rejects_multidimensional_labels():
    """Require labels to be one-dimensional."""

    with pytest.raises(ValueError, match="one-dimensional"):
        fit_csp_transformer(
            np.ones((10, 6, 250)),
            np.zeros((10, 1)),
        )


def test_rejects_mismatched_label_count():
    """Ensure the number of labels matches the number of epochs."""

    with pytest.raises(ValueError, match="match"):
        fit_csp_transformer(
            np.ones((10, 6, 250)),
            np.zeros(9),
        )


def test_rejects_non_finite_labels():
    """Reject numeric labels containing non-finite values."""

    labels = np.repeat([0.0, 1.0], 5)
    labels[0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        fit_csp_transformer(
            np.ones((10, 6, 250)),
            labels,
        )


def test_rejects_single_class():
    """Require at least two distinct classes."""

    with pytest.raises(ValueError, match="at least two"):
        fit_csp_transformer(
            np.ones((10, 6, 250)),
            np.zeros(10),
        )


@pytest.mark.parametrize(
    "n_components",
    [
        0,
        -1,
        7,
        1.5,
        True,
    ],
)
def test_rejects_invalid_component_count(
    synthetic_eeg,
    n_components,
):
    """Require a positive integer no greater than the channel count."""

    epochs, labels = synthetic_eeg

    with pytest.raises(ValueError, match="n_components"):
        fit_csp_transformer(
            epochs,
            labels,
            n_components=n_components,
        )


def test_rejects_invalid_log_parameter(synthetic_eeg):
    """Require log to be Boolean."""

    epochs, labels = synthetic_eeg

    with pytest.raises(ValueError, match="log"):
        fit_csp_transformer(
            epochs,
            labels,
            log="yes",
        )


def test_rejects_invalid_norm_trace_parameter(synthetic_eeg):
    """Require norm_trace to be Boolean."""

    epochs, labels = synthetic_eeg

    with pytest.raises(ValueError, match="norm_trace"):
        fit_csp_transformer(
            epochs,
            labels,
            norm_trace="yes",
        )


@pytest.mark.parametrize(
    "reg",
    [
        -0.1,
        1.1,
        np.nan,
        np.inf,
    ],
)
def test_rejects_invalid_numerical_regularisation(
    synthetic_eeg,
    reg,
):
    """Require numerical regularisation to be finite and between zero and one."""

    epochs, labels = synthetic_eeg

    with pytest.raises(ValueError, match="reg values"):
        fit_csp_transformer(
            epochs,
            labels,
            reg=reg,
        )


def test_rejects_invalid_regularisation_type(synthetic_eeg):
    """Reject unsupported regularisation parameter types."""

    epochs, labels = synthetic_eeg

    with pytest.raises(ValueError, match="reg must"):
        fit_csp_transformer(
            epochs,
            labels,
            reg=[],
        )


# --------------------------------------------------
# INPUT VALIDATION: TRANSFORMATION
# --------------------------------------------------

def test_rejects_non_csp_transformer():
    """Require an MNE CSP instance."""

    with pytest.raises(TypeError, match="MNE CSP"):
        transform_csp_features(
            object(),
            np.ones((10, 6, 250)),
        )


def test_rejects_unfitted_csp():
    """Reject a CSP transformer that has not been fitted."""

    csp = CSP(n_components=4)

    with pytest.raises(ValueError, match="not been fitted"):
        transform_csp_features(
            csp,
            np.ones((10, 6, 250)),
        )


def test_rejects_invalid_transform_dimensions(fitted_csp):
    """Reject transformation input that is not three-dimensional."""

    with pytest.raises(ValueError, match="shape"):
        transform_csp_features(
            fitted_csp,
            np.ones((6, 250)),
        )


@pytest.mark.parametrize(
    "shape",
    [
        (0, 6, 250),
        (10, 0, 250),
        (10, 6, 0),
    ],
)
def test_rejects_empty_transform_dimensions(fitted_csp, shape):
    """Reject transformation input containing empty dimensions."""

    with pytest.raises(ValueError, match="dimensions"):
        transform_csp_features(
            fitted_csp,
            np.zeros(shape),
        )


def test_rejects_non_finite_transform_epochs(fitted_csp):
    """Reject transformation data containing non-finite values."""

    epochs = np.ones((10, 6, 250))
    epochs[0, 0, 0] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        transform_csp_features(
            fitted_csp,
            epochs,
        )


def test_rejects_mismatched_channel_count(fitted_csp):
    """Ensure transformation uses the fitted channel configuration."""

    with pytest.raises(ValueError, match="number of EEG channels"):
        transform_csp_features(
            fitted_csp,
            np.ones((10, 5, 250)),
        )
