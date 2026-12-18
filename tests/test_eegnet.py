
# ============================================
# EEGNET MODEL TESTS
# tests/test_eegnet.py
# ============================================

import pytest
import torch

from eeg_project.models.eegnet import EEGNet


def test_model_initialization():

    model = EEGNet()

    assert isinstance(model, EEGNet)

    assert sum(
        parameter.numel()
        for parameter in model.parameters()
    ) > 0


def test_output_shape():

    model = EEGNet()

    inputs = torch.randn(8, 22, 675)

    outputs = model(inputs)

    assert outputs.shape == (8, 4)


def test_single_trial_output_shape():

    model = EEGNet()

    inputs = torch.randn(1, 22, 675)

    outputs = model(inputs)

    assert outputs.shape == (1, 4)


def test_custom_configuration():

    model = EEGNet(
        n_channels=16,
        n_samples=500,
        n_classes=2
    )

    inputs = torch.randn(4, 16, 500)

    outputs = model(inputs)

    assert outputs.shape == (4, 2)


def test_forward_pass_produces_finite_values():

    model = EEGNet()

    inputs = torch.randn(4, 22, 675)

    outputs = model(inputs)

    assert torch.isfinite(outputs).all()


def test_gradients_are_calculated():

    model = EEGNet()

    inputs = torch.randn(4, 22, 675)

    labels = torch.tensor([0, 1, 2, 3])

    criterion = torch.nn.CrossEntropyLoss()

    outputs = model(inputs)

    loss = criterion(outputs, labels)

    loss.backward()

    assert loss.item() > 0

    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_model_rejects_wrong_channel_count():

    model = EEGNet()

    inputs = torch.randn(4, 21, 675)

    with pytest.raises(ValueError):
        model(inputs)


def test_model_rejects_wrong_sample_count():

    model = EEGNet()

    inputs = torch.randn(4, 22, 674)

    with pytest.raises(ValueError):
        model(inputs)


def test_model_rejects_non_tensor_input():

    model = EEGNet()

    with pytest.raises(TypeError):
        model([[1, 2, 3]])


def test_model_rejects_non_finite_input():

    model = EEGNet()

    inputs = torch.randn(4, 22, 675)

    inputs[0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        model(inputs)


def test_model_rejects_empty_batch():

    model = EEGNet()

    inputs = torch.empty(0, 22, 675)

    with pytest.raises(ValueError):
        model(inputs)


def test_model_runs_on_available_device():

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = EEGNet().to(device)

    inputs = torch.randn(
        4, 22, 675,
        device=device
    )

    outputs = model(inputs)

    # Compare device types rather than device indices.
    assert outputs.device.type == device.type

    assert outputs.shape == (4, 4)
