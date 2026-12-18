
# ============================================
# EEGNET DEEP LEARNING MODEL
# src/eeg_project/models/eegnet.py
# ============================================

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """
    Compact EEGNet-style convolutional neural network.

    Input:
        (batch, channels, samples)

    Output:
        (batch, n_classes)
    """

    def __init__(
        self,
        n_channels: int = 22,
        n_samples: int = 675,
        n_classes: int = 4,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout_rate: float = 0.5
    ):

        super().__init__()

        integer_parameters = {
            "n_channels": n_channels,
            "n_samples": n_samples,
            "n_classes": n_classes,
            "F1": F1,
            "D": D,
            "F2": F2,
            "kernel_length": kernel_length
        }

        for name, value in integer_parameters.items():

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if not isinstance(dropout_rate, (int, float)):
            raise ValueError(
                "dropout_rate must be numerical."
            )

        if not 0 <= dropout_rate < 1:
            raise ValueError(
                "dropout_rate must be between 0 and 1."
            )

        if n_samples < 32:
            raise ValueError(
                "n_samples must be at least 32."
            )

        if kernel_length > n_samples:
            raise ValueError(
                "kernel_length cannot exceed n_samples."
            )

        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes

        self.F1 = F1
        self.D = D
        self.F2 = F2

        # Temporal convolution
        self.temporal_conv = nn.Sequential(

            nn.Conv2d(
                1,
                F1,
                kernel_size=(1, kernel_length),
                padding="same",
                bias=False
            ),

            nn.BatchNorm2d(F1)
        )

        # Depthwise spatial convolution
        self.spatial_conv = nn.Sequential(

            nn.Conv2d(
                F1,
                F1 * D,
                kernel_size=(n_channels, 1),
                groups=F1,
                bias=False
            ),

            nn.BatchNorm2d(F1 * D),

            nn.ELU(),

            nn.AvgPool2d(
                kernel_size=(1, 4)
            ),

            nn.Dropout(dropout_rate)
        )

        # Separable convolution
        self.separable_conv = nn.Sequential(

            nn.Conv2d(
                F1 * D,
                F1 * D,
                kernel_size=(1, 16),
                padding="same",
                groups=F1 * D,
                bias=False
            ),

            nn.Conv2d(
                F1 * D,
                F2,
                kernel_size=(1, 1),
                bias=False
            ),

            nn.BatchNorm2d(F2),

            nn.ELU(),

            nn.AvgPool2d(
                kernel_size=(1, 8)
            ),

            nn.Dropout(dropout_rate)
        )

        # Calculate output dimensions analytically.
        # This avoids running dummy data through BatchNorm.

        after_first_pool = n_samples // 4
        after_second_pool = after_first_pool // 8

        flattened_size = F2 * after_second_pool

        # Classification layer
        self.classifier = nn.Linear(
            flattened_size,
            n_classes
        )

    def _extract_features(self, x):

        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.separable_conv(x)

        return x

    def forward(self, x):

        if not isinstance(x, torch.Tensor):
            raise TypeError(
                "Input must be a PyTorch tensor."
            )

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape "
                "(batch, channels, samples)."
            )

        if x.shape[0] == 0:
            raise ValueError(
                "Input batch cannot be empty."
            )

        if x.shape[1] != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels, "
                f"received {x.shape[1]}."
            )

        if x.shape[2] != self.n_samples:
            raise ValueError(
                f"Expected {self.n_samples} samples, "
                f"received {x.shape[2]}."
            )

        if not torch.is_floating_point(x):
            raise TypeError(
                "Input tensor must contain floating-point values."
            )

        if not torch.isfinite(x).all():
            raise ValueError(
                "Input contains non-finite values."
            )

        # Add convolutional input dimension.
        x = x.unsqueeze(1)

        # Extract learned EEG representations.
        x = self._extract_features(x)

        # Flatten feature maps.
        x = torch.flatten(x, start_dim=1)

        # Return class logits.
        return self.classifier(x)
