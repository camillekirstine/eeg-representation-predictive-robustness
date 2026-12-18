
"""
Participant-specific calibration experiments for EEG classification.

The module evaluates whether labelled calibration trials from a
previously unseen participant improve classification performance.

The source classifier is trained on the original source participants.
For each target participant, calibration trials are added to the
source training data and the classifier is refitted.

The original and calibrated classifiers are evaluated on identical
held-out target-participant trials.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from eeg_project.models.classical import (
    build_classical_model,
    fit_classical_model,
    predict_classical_model,
)


def run_participant_calibration(
    source_features,
    source_labels,
    target_features,
    target_labels,
    target_participants,
    calibration_fractions=(0.10, 0.20, 0.30),
    n_repeats=20,
    model_name="LDA",
    random_state=42,
):
    """
    Run repeated participant-specific calibration experiments.

    Parameters
    ----------
    source_features : array-like, shape (n_source_trials, n_features)
        Feature matrix from the source training participants.

    source_labels : array-like, shape (n_source_trials,)
        Class labels for the source training participants.

    target_features : array-like, shape (n_target_trials, n_features)
        Feature matrix from the held-out target participants.

    target_labels : array-like, shape (n_target_trials,)
        Class labels for the target participants.

    target_participants : array-like, shape (n_target_trials,)
        Participant identifier associated with each target trial.
        The order must match target_features and target_labels.

    calibration_fractions : iterable of float, default=(0.10, 0.20, 0.30)
        Fractions of each participant's trials allocated to calibration.

    n_repeats : int, default=20
        Number of repeated stratified calibration splits per participant
        and calibration fraction.

    model_name : str, default="LDA"
        Classical classifier supported by build_classical_model.

    random_state : int, default=42
        Base random seed used for reproducible splits and model creation.

    Returns
    -------
    results : pandas.DataFrame
        Evaluation metrics for baseline and calibrated models.

    predictions : pandas.DataFrame
        Trial-level predictions for each evaluation split.

    Notes
    -----
    The calibrated model is refitted using the original source training
    data plus the target participant's labelled calibration trials.

    This is source-data augmentation, not a warm-start or incremental
    update of the original fitted model.

    Calibration trials are never included in the evaluation set.

    The repeated splits are not independent participants and should not
    be treated as independent observations for population-level
    statistical inference.
    """

    # --------------------------------------------------
    # Validate feature matrices
    # --------------------------------------------------

    source_features = np.asarray(
        source_features,
        dtype=np.float64
    )

    target_features = np.asarray(
        target_features,
        dtype=np.float64
    )

    if source_features.ndim != 2:
        raise ValueError(
            "source_features must have shape (trials, features)."
        )

    if target_features.ndim != 2:
        raise ValueError(
            "target_features must have shape (trials, features)."
        )

    if source_features.shape[0] == 0 or source_features.shape[1] == 0:
        raise ValueError("source_features must not be empty.")

    if target_features.shape[0] == 0 or target_features.shape[1] == 0:
        raise ValueError("target_features must not be empty.")

    if source_features.shape[1] != target_features.shape[1]:
        raise ValueError(
            "Source and target feature matrices must have the same "
            "number of features."
        )

    if not np.isfinite(source_features).all():
        raise ValueError(
            "source_features contain non-finite values."
        )

    if not np.isfinite(target_features).all():
        raise ValueError(
            "target_features contain non-finite values."
        )

    # --------------------------------------------------
    # Validate labels and participant identifiers
    # --------------------------------------------------

    source_labels = np.asarray(source_labels)
    target_labels = np.asarray(target_labels)
    target_participants = np.asarray(target_participants)

    if source_labels.ndim != 1 or target_labels.ndim != 1:
        raise ValueError(
            "Source and target labels must be one-dimensional."
        )

    if len(source_labels) != len(source_features):
        raise ValueError(
            "The number of source labels must match source_features."
        )

    if len(target_labels) != len(target_features):
        raise ValueError(
            "The number of target labels must match target_features."
        )

    if target_participants.ndim != 1:
        raise ValueError(
            "target_participants must be one-dimensional."
        )

    if len(target_participants) != len(target_features):
        raise ValueError(
            "The number of participant identifiers must match "
            "target_features."
        )

    if pd.isna(source_labels).any() or pd.isna(target_labels).any():
        raise ValueError("Class labels must not contain missing values.")

    if pd.isna(target_participants).any():
        raise ValueError(
            "Participant identifiers must not contain missing values."
        )

    if len(np.unique(source_labels)) < 2:
        raise ValueError(
            "Source training data must contain at least two classes."
        )

    if set(np.unique(target_labels)) - set(np.unique(source_labels)):
        raise ValueError(
            "Target labels contain classes not present in source data."
        )

    # --------------------------------------------------
    # Validate experiment configuration
    # --------------------------------------------------

    if not isinstance(n_repeats, (int, np.integer)) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer.")

    if not isinstance(random_state, (int, np.integer)):
        raise TypeError("random_state must be an integer.")

    calibration_fractions = tuple(calibration_fractions)

    if not calibration_fractions:
        raise ValueError(
            "At least one calibration fraction must be provided."
        )

    if len(set(calibration_fractions)) != len(calibration_fractions):
        raise ValueError(
            "Calibration fractions must not contain duplicates."
        )

    for fraction in calibration_fractions:
        if not isinstance(fraction, (int, float, np.number)):
            raise TypeError(
                "Calibration fractions must be numeric."
            )

        if not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError(
                "Calibration fractions must be between 0 and 1."
            )

    # Preserve participant order from the input.
    participants = list(dict.fromkeys(target_participants.tolist()))

    results = []
    prediction_records = []

    # --------------------------------------------------
    # Fit source model once
    # --------------------------------------------------

    source_model = build_classical_model(
        model_name,
        random_state=random_state
    )

    fit_classical_model(
        source_model,
        source_features,
        source_labels
    )

    # --------------------------------------------------
    # Participant-specific calibration
    # --------------------------------------------------

    for participant_index, participant in enumerate(participants):

        participant_indices = np.flatnonzero(
            target_participants == participant
        )

        participant_features = target_features[participant_indices]
        participant_labels = target_labels[participant_indices]

        if len(np.unique(participant_labels)) < 2:
            raise ValueError(
                f"Participant {participant} does not contain "
                "at least two classes."
            )

        class_counts = np.unique(
            participant_labels,
            return_counts=True
        )[1]

        if np.min(class_counts) < 2:
            raise ValueError(
                f"Participant {participant} has fewer than two "
                "trials in at least one class."
            )

        # --------------------------------------------------
        # Calibration fractions
        # --------------------------------------------------

        for calibration_fraction in calibration_fractions:

            for repeat in range(n_repeats):

                split_seed = (
                    int(random_state)
                    + participant_index * 10000
                    + int(calibration_fraction * 1000) * 100
                    + repeat
                )

                # Stratified calibration/evaluation split.
                calibration_positions, evaluation_positions = (
                    train_test_split(
                        np.arange(len(participant_indices)),
                        train_size=calibration_fraction,
                        stratify=participant_labels,
                        random_state=split_seed
                    )
                )

                X_calibration = participant_features[
                    calibration_positions
                ]

                y_calibration = participant_labels[
                    calibration_positions
                ]

                X_evaluation = participant_features[
                    evaluation_positions
                ]

                y_evaluation = participant_labels[
                    evaluation_positions
                ]

                # --------------------------------------------------
                # Zero-calibration baseline
                # --------------------------------------------------

                baseline_predictions = predict_classical_model(
                    source_model,
                    X_evaluation
                )

                # --------------------------------------------------
                # Fit calibrated model
                # --------------------------------------------------

                X_adapted_train = np.concatenate(
                    [
                        source_features,
                        X_calibration
                    ],
                    axis=0
                )

                y_adapted_train = np.concatenate(
                    [
                        source_labels,
                        y_calibration
                    ],
                    axis=0
                )

                adapted_model = build_classical_model(
                    model_name,
                    random_state=split_seed
                )

                fit_classical_model(
                    adapted_model,
                    X_adapted_train,
                    y_adapted_train
                )

                adapted_predictions = predict_classical_model(
                    adapted_model,
                    X_evaluation
                )

                # --------------------------------------------------
                # Evaluate both conditions
                # --------------------------------------------------

                conditions = [
                    ("Zero_calibration", baseline_predictions),
                    ("Calibrated", adapted_predictions),
                ]

                for condition, predictions in conditions:

                    results.append({
                        "participant": participant,
                        "calibration_fraction": calibration_fraction,
                        "repeat": repeat + 1,
                        "condition": condition,
                        "model": model_name.upper(),
                        "calibration_trials": len(calibration_positions),
                        "evaluation_trials": len(evaluation_positions),
                        "accuracy": accuracy_score(
                            y_evaluation,
                            predictions
                        ),
                        "balanced_accuracy": balanced_accuracy_score(
                            y_evaluation,
                            predictions
                        ),
                        "macro_precision": precision_score(
                            y_evaluation,
                            predictions,
                            average="macro",
                            zero_division=0
                        ),
                        "macro_recall": recall_score(
                            y_evaluation,
                            predictions,
                            average="macro",
                            zero_division=0
                        ),
                        "macro_f1": f1_score(
                            y_evaluation,
                            predictions,
                            average="macro",
                            zero_division=0
                        ),
                    })

                # --------------------------------------------------
                # Store trial-level predictions
                # --------------------------------------------------

                prediction_records.append(
                    pd.DataFrame({
                        "participant": participant,
                        "calibration_fraction": calibration_fraction,
                        "repeat": repeat + 1,
                        "trial_position": (
                            participant_indices[evaluation_positions]
                        ),
                        "true_label": y_evaluation,
                        "baseline_prediction": baseline_predictions,
                        "calibrated_prediction": adapted_predictions,
                        "model": model_name.upper(),
                    })
                )

    # --------------------------------------------------
    # Return results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    predictions_df = pd.concat(
        prediction_records,
        ignore_index=True
    )

    return results_df, predictions_df
