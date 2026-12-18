
"""
Central configuration for the EEG research project.

Dataset definitions, signal processing settings, model
parameters and experimental conditions are maintained here.
"""

# ============================================
# REPRODUCIBILITY
# ============================================

RANDOM_STATE = 42


# ============================================
# DATASET CONFIGURATION
# ============================================

DATASETS = {
    "BCI_IV_2a": {
        "role": "primary",
        "sampling_frequency": 250,
        "eeg_channels": 22,
        "eog_channels": 3,
        "n_classes": 4,
        "class_mapping": {
            769: "left_hand",
            770: "right_hand",
            771: "both_feet",
            772: "tongue"
        },
        "epoch_tmin": 1.3,
        "epoch_tmax": 4.0
    },

    "SHU_Motor_Imagery": {
        "role": "secondary",
        "sampling_frequency": 250,
        "eeg_channels": 32,
        "eog_channels": 0,
        "n_classes": 2,
        "class_mapping": {
            1: "left",
            2: "right"
        },
        "epoch_tmin": None,
        "epoch_tmax": None
    }
}

PRIMARY_DATASET = "BCI_IV_2a"
SECONDARY_DATASET = "SHU_Motor_Imagery"


# ============================================
# FREQUENCY REPRESENTATION
# ============================================

FREQUENCY_BANDS = {
    "mu": (8.0, 13.0),
    "beta": (13.0, 30.0)
}

FREQUENCY_FILTER_CONFIG = {
    "frequency_range": (8.0, 30.0),
    "filter_order": 4,
    "method": "zero_phase_butterworth",
    "edge_guard_seconds": 1.0
}


# ============================================
# SPATIAL REPRESENTATION
# ============================================

CSP_CONFIG = {
    "n_components": 6,
    "reg": None,
    "log": True,
    "norm_trace": False,
    "transform_into": "average_power"
}


# ============================================
# CLASSICAL MODELS
# ============================================

CLASSICAL_MODELS = {
    "LDA": {
        "type": "linear_discriminant_analysis"
    },

    "SVM_RBF": {
        "type": "support_vector_machine",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale"
    }
}


# ============================================
# NOISE EXPERIMENT
# ============================================

NOISE_SNR_LEVELS = [20, 10, 5, 0]

NOISE_EXPERIMENT_CONFIG = {
    "training_condition": "clean",
    "noise_type": "additive_gaussian",
    "snr_levels_db": NOISE_SNR_LEVELS,
    "random_state": RANDOM_STATE
}


# ============================================
# EVALUATION
# ============================================

EVALUATION_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1"
]

TRAIN_TEST_CONFIG = {
    "test_size": 0.20,
    "random_state": RANDOM_STATE,
    "stratify": True,
    "split_by_participant": True
}
