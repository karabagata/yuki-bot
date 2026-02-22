from __future__ import annotations
from pathlib import Path
import numpy as np
import h5py


class HDF5Writer:
    """Incrementally appends (X, y) batches to an HDF5 file.

    Datasets grow on disk via HDF5 extensible (chunked) storage.
    Compression keeps the file small despite binary plane data.

    Usage:
        with HDF5Writer("positions.h5") as writer:
            writer.append(X_batch, y_batch)
    """

    def __init__(self, path: str | Path, append: bool = False, compression_level: int = 4):
        self._path = Path(path)
        self._append = append
        self._compression_level = compression_level
        self._file: h5py.File | None = None
        self._X: h5py.Dataset | None = None
        self._y: h5py.Dataset | None = None

    def __enter__(self) -> HDF5Writer:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._append and self._path.exists():
            self._file = h5py.File(self._path, "a")
            self._X = self._file["X"]
            self._y = self._file["y"]
        else:
            self._file = h5py.File(self._path, "w")
        return self

    def append(self, X: np.ndarray, y: np.ndarray) -> None:
        batch = len(X)
        if self._X is None:
            self._X = self._file.create_dataset(
                "X",
                shape=(0, 18, 8, 8),
                maxshape=(None, 18, 8, 8),
                dtype=np.uint8,
                compression="gzip",
                compression_opts=self._compression_level,
                chunks=(512, 18, 8, 8),
            )
            self._y = self._file.create_dataset(
                "y",
                shape=(0,),
                maxshape=(None,),
                dtype=np.float32,
                compression="gzip",
                compression_opts=self._compression_level,
                chunks=(512,),
            )
        n = self._X.shape[0]
        self._X.resize(n + batch, axis=0)
        self._y.resize(n + batch, axis=0)
        self._X[n:] = X
        self._y[n:] = y

    def __exit__(self, *_) -> None:
        if self._file:
            self._file.close()
