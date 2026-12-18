
import numpy as np
import pandas as pd
import pytest

from sklearn.model_selection import train_test_split

from eeg_project.evaluation.calibration import (
    run_participant_calibration,
)


@pytest.fixture
def calibration_data():
    """Create a small synthetic dataset for calibration tests."""

    rng = np.random.default_rng(42)

    n_features = 6

    # Source participants.
    X_source = rng.normal(size=(200, n_features))
    y_source = np.tile([0, 1], 100)

    # Target participants.
    participants = np.repeat(
        ["participant_01", "participant_02"],
        100
    )

    y_target = np.tile(
        np.tile([0, 1], 50),
        2
    )

    X_target = rng.normal(size=(200, n_features))

    # Add a small class-dependent signal.
    X_source[y_source == 1, 0] += 0.8
    X_target[y_target == 1, 0] += 0.8

    return (
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
    )


def test_calibration_returns_dataframes(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    results, predictions = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(0.2,),
        n_repeats=2,
    )

    assert isinstance(results, pd.DataFrame)
    assert isinstance(predictions, pd.DataFrame)


def test_calibration_result_count(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    results, predictions = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(0.1, 0.2),
        n_repeats=3,
    )

    # 2 participants × 2 fractions × 3 repeats × 2 conditions.
    assert len(results) == 24

    # Every evaluation trial has one prediction record.
    assert len(predictions) > 0


def test_calibration_contains_expected_conditions(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    results, _ = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(0.2,),
        n_repeats=1,
    )

    assert set(results["condition"]) == {
        "Zero_calibration",
        "Calibrated",
    }


def test_calibration_metrics_are_valid(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    results, _ = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(0.2,),
        n_repeats=2,
    )

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ]

    for column in metric_columns:
        assert results[column].between(0, 1).all()


def test_calibration_fractions_are_recorded(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    results, _ = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(0.1, 0.3),
        n_repeats=1,
    )

    assert set(results["calibration_fraction"]) == {0.1, 0.3}


def test_calibration_is_reproducible(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    first_results, first_predictions = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(0.2,),
        n_repeats=2,
        random_state=42,
    )

    second_results, second_predictions = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(0.2,),
        n_repeats=2,
        random_state=42,
    )

    pd.testing.assert_frame_equal(
        first_results,
        second_results
    )

    pd.testing.assert_frame_equal(
        first_predictions,
        second_predictions
    )


def test_calibration_and_evaluation_trials_do_not_overlap(
    calibration_data
):
    """Verify that calibration and evaluation trials are disjoint."""

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    fraction = 0.2
    repeats = 2
    random_state = 42

    results, predictions = run_participant_calibration(
        X_source,
        y_source,
        X_target,
        y_target,
        participants,
        calibration_fractions=(fraction,),
        n_repeats=repeats,
        random_state=random_state,
    )

    participant_names = list(
        dict.fromkeys(participants.tolist())
    )

    for participant_index, participant in enumerate(
        participant_names
    ):

        participant_indices = np.flatnonzero(
            participants == participant
        )

        participant_labels = y_target[participant_indices]

        for repeat in range(repeats):

            split_seed = (
                random_state
                + participant_index * 10000
                + int(fraction * 1000) * 100
                + repeat
            )

            calibration_positions, evaluation_positions = (
                train_test_split(
                    np.arange(len(participant_indices)),
                    train_size=fraction,
                    stratify=participant_labels,
                    random_state=split_seed,
                )
            )

            calibration_indices = set(
                participant_indices[calibration_positions]
            )

            evaluation_indices = set(
                participant_indices[evaluation_positions]
            )

            # Calibration and evaluation trials must be disjoint.
            assert calibration_indices.isdisjoint(
                evaluation_indices
            )

            # Together they must account for every participant trial.
            assert (
                calibration_indices | evaluation_indices
                == set(participant_indices)
            )

            # The returned predictions must contain precisely
            # the evaluation trials.
            observed_indices = set(
                predictions.loc[
                    (predictions["participant"] == participant)
                    & (predictions["repeat"] == repeat + 1),
                    "trial_position"
                ]
            )

            assert observed_indices == evaluation_indices

            # Each evaluation trial must occur exactly once.
            observed_count = predictions.loc[
                (predictions["participant"] == participant)
                & (predictions["repeat"] == repeat + 1),
                "trial_position"
            ].nunique()

            assert observed_count == len(evaluation_indices)

    # Confirm that the corresponding result records exist.
    assert len(results) == (
        len(participant_names) * repeats * 2
    )


def test_invalid_feature_dimensions_raise_error(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    with pytest.raises(ValueError):

        run_participant_calibration(
            X_source[:, :-1],
            y_source,
            X_target,
            y_target,
            participants,
        )


def test_non_finite_features_raise_error(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    X_source[0, 0] = np.nan

    with pytest.raises(ValueError):

        run_participant_calibration(
            X_source,
            y_source,
            X_target,
            y_target,
            participants,
        )


def test_invalid_calibration_fraction_raises_error(calibration_data):

    X_source, y_source, X_target, y_target, participants = (
        calibration_data
    )

    with pytest.raises(ValueError):

        run_participant_calibration(
            X_source,
            y_source,
            X_target,
            y_target,
            participants,
            calibration_fractions=(1.0,),
        )


def test_single_class_source_data_raises_error(calibration_data):

    X_source, _, X_target, y_target, participants = (
        calibration_data
    )

    y_source = np.zeros(len(X_source), dtype=int)

    with pytest.raises(ValueError):

        run_participant_calibration(
            X_source,
            y_source,
            X_target,
            y_target,
            participants,
        )
