
from pathlib import Path
from unittest.mock import Mock

import mne
import pytest

from eeg_project.data.loading import load_raw_recording


@pytest.fixture
def mock_raw():
    """Create a mock MNE Raw object."""
    return Mock(spec=mne.io.BaseRaw)


@pytest.fixture
def gdf_file(tmp_path):
    """Create a temporary GDF file."""
    file_path = tmp_path / "recording.gdf"
    file_path.touch()
    return file_path


@pytest.fixture
def edf_file(tmp_path):
    """Create a temporary EDF file."""
    file_path = tmp_path / "recording.edf"
    file_path.touch()
    return file_path


# ---------------------------------------------------------
# GDF loading
# ---------------------------------------------------------

def test_load_gdf_uses_gdf_reader(gdf_file, mock_raw, monkeypatch):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_gdf", reader)

    result = load_raw_recording(gdf_file)

    assert result is mock_raw
    reader.assert_called_once_with(
        gdf_file,
        preload=True,
        verbose="ERROR"
    )


def test_load_gdf_accepts_string_path(gdf_file, mock_raw, monkeypatch):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_gdf", reader)

    result = load_raw_recording(str(gdf_file))

    assert result is mock_raw
    reader.assert_called_once()


def test_load_gdf_forwards_preload_argument(
    gdf_file, mock_raw, monkeypatch
):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_gdf", reader)

    load_raw_recording(gdf_file, preload=False)

    assert reader.call_args.kwargs["preload"] is False


def test_load_gdf_forwards_verbose_argument(
    gdf_file, mock_raw, monkeypatch
):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_gdf", reader)

    load_raw_recording(gdf_file, verbose="WARNING")

    assert reader.call_args.kwargs["verbose"] == "WARNING"


# ---------------------------------------------------------
# EDF loading
# ---------------------------------------------------------

def test_load_edf_uses_edf_reader(edf_file, mock_raw, monkeypatch):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_edf", reader)

    result = load_raw_recording(edf_file)

    assert result is mock_raw
    reader.assert_called_once_with(
        edf_file,
        preload=True,
        verbose="ERROR"
    )


def test_load_edf_forwards_preload_argument(
    edf_file, mock_raw, monkeypatch
):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_edf", reader)

    load_raw_recording(edf_file, preload=False)

    assert reader.call_args.kwargs["preload"] is False


def test_load_edf_forwards_verbose_argument(
    edf_file, mock_raw, monkeypatch
):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_edf", reader)

    load_raw_recording(edf_file, verbose="WARNING")

    assert reader.call_args.kwargs["verbose"] == "WARNING"


# ---------------------------------------------------------
# File extension handling
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "extension",
    [".GDF", ".Gdf", ".EDF", ".Edf"]
)
def test_load_recording_accepts_uppercase_extensions(
    tmp_path, mock_raw, monkeypatch, extension
):
    file_path = tmp_path / f"recording{extension}"
    file_path.touch()

    gdf_reader = Mock(return_value=mock_raw)
    edf_reader = Mock(return_value=mock_raw)

    monkeypatch.setattr(mne.io, "read_raw_gdf", gdf_reader)
    monkeypatch.setattr(mne.io, "read_raw_edf", edf_reader)

    result = load_raw_recording(file_path)

    assert result is mock_raw

    if extension.lower() == ".gdf":
        gdf_reader.assert_called_once()
        edf_reader.assert_not_called()
    else:
        edf_reader.assert_called_once()
        gdf_reader.assert_not_called()


@pytest.mark.parametrize(
    "extension",
    [".fif", ".csv", ".txt", ".mat", ".bdf", ""]
)
def test_unsupported_extension_raises_value_error(
    tmp_path, extension
):
    file_path = tmp_path / f"recording{extension}"
    file_path.touch()

    with pytest.raises(ValueError, match="Unsupported EEG file format"):
        load_raw_recording(file_path)


def test_unsupported_extension_lists_supported_formats(tmp_path):
    file_path = tmp_path / "recording.txt"
    file_path.touch()

    with pytest.raises(ValueError) as exc_info:
        load_raw_recording(file_path)

    assert ".gdf" in str(exc_info.value)
    assert ".edf" in str(exc_info.value)


# ---------------------------------------------------------
# File validation
# ---------------------------------------------------------

def test_missing_file_raises_file_not_found_error(tmp_path):
    file_path = tmp_path / "missing.gdf"

    with pytest.raises(FileNotFoundError, match="EEG recording not found"):
        load_raw_recording(file_path)


def test_directory_path_raises_value_error(tmp_path):
    directory = tmp_path / "recordings"
    directory.mkdir()

    with pytest.raises(ValueError, match="Expected a file"):
        load_raw_recording(directory)


def test_missing_file_is_checked_before_extension(tmp_path):
    file_path = tmp_path / "missing.unsupported"

    with pytest.raises(FileNotFoundError):
        load_raw_recording(file_path)


def test_directory_is_checked_before_extension(tmp_path):
    directory = tmp_path / "recordings.unsupported"
    directory.mkdir()

    with pytest.raises(ValueError, match="Expected a file"):
        load_raw_recording(directory)


# ---------------------------------------------------------
# Path handling
# ---------------------------------------------------------

def test_path_object_is_accepted(gdf_file, mock_raw, monkeypatch):
    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_gdf", reader)

    result = load_raw_recording(Path(gdf_file))

    assert result is mock_raw


def test_home_directory_expansion(
    tmp_path, mock_raw, monkeypatch
):
    home_directory = tmp_path / "home"
    home_directory.mkdir()

    recording = home_directory / "recording.gdf"
    recording.touch()

    monkeypatch.setenv("HOME", str(home_directory))

    reader = Mock(return_value=mock_raw)
    monkeypatch.setattr(mne.io, "read_raw_gdf", reader)

    result = load_raw_recording("~/recording.gdf")

    assert result is mock_raw
    reader.assert_called_once_with(
        recording,
        preload=True,
        verbose="ERROR"
    )


# ---------------------------------------------------------
# Reader error propagation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    ("extension", "reader_name"),
    [
        (".gdf", "read_raw_gdf"),
        (".edf", "read_raw_edf")
    ]
)
def test_reader_errors_are_propagated(
    tmp_path, monkeypatch, extension, reader_name
):
    file_path = tmp_path / f"recording{extension}"
    file_path.touch()

    reader = Mock(side_effect=RuntimeError("Recording could not be read"))
    monkeypatch.setattr(mne.io, reader_name, reader)

    with pytest.raises(
        RuntimeError,
        match="Recording could not be read"
    ):
        load_raw_recording(file_path)
