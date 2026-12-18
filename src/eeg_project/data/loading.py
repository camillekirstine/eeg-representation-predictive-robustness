
"""
Raw EEG data loading utilities.

Supports the raw recording formats currently used in
the EEG research project:

- GDF: BCI Competition IV Dataset 2a
- EDF: SHU Motor Imagery Dataset

The functions return MNE Raw objects. Event extraction,
preprocessing and epoching are handled by separate modules.
"""

from pathlib import Path
from typing import Union

import mne


PathLike = Union[str, Path]


def load_raw_recording(
    file_path: PathLike,
    preload: bool = True,
    verbose: str = "ERROR"
) -> mne.io.BaseRaw:
    """
    Load a raw EEG recording using MNE.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the EEG recording.
    preload : bool, default=True
        Whether to load the recording data into memory.
    verbose : str, default="ERROR"
        MNE logging level.

    Returns
    -------
    mne.io.BaseRaw
        Loaded raw EEG recording.

    Raises
    ------
    FileNotFoundError
        If the recording does not exist.
    ValueError
        If the file format is unsupported.
    """

    file_path = Path(file_path).expanduser()

    if not file_path.exists():
        raise FileNotFoundError(
            f"EEG recording not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            f"Expected a file, received: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension == ".gdf":
        raw = mne.io.read_raw_gdf(
            file_path,
            preload=preload,
            verbose=verbose
        )

    elif extension == ".edf":
        raw = mne.io.read_raw_edf(
            file_path,
            preload=preload,
            verbose=verbose
        )

    else:
        raise ValueError(
            f"Unsupported EEG file format: {extension}. "
            "Currently supported formats: .gdf, .edf"
        )

    return raw
