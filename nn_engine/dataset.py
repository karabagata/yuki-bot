from __future__ import annotations
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class ChessPositionDataset(Dataset):
    """PyTorch Dataset backed by an HDF5 file of chess positions.

    Opens the HDF5 file lazily on first access so that each DataLoader
    worker process gets its own independent file handle. Opening in
    __init__ causes all workers to share one handle, serializing reads.

    Args:
        path: path to HDF5 file with datasets 'X' (uint8) and 'y' (float32)
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._file = None
        self._X = None
        self._y = None
        # Read length without keeping the file open
        with h5py.File(self._path, "r") as f:
            self._len = f["X"].shape[0]

    def _open(self) -> None:
        if self._file is None:
            self._file = h5py.File(self._path, "r")
            self._X = self._file["X"]
            self._y = self._file["y"]

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._open()
        x = torch.from_numpy(self._X[idx].astype(np.float32))
        y = torch.tensor(float(self._y[idx]), dtype=torch.float32)
        return x, y

    def __del__(self):
        if self._file is not None:
            self._file.close()
