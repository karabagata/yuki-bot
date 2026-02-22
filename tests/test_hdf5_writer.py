import numpy as np
import h5py
import pytest
from nn_engine.hdf5_writer import HDF5Writer


@pytest.fixture
def tmp_h5(tmp_path):
    return tmp_path / "test.h5"


def test_creates_file(tmp_h5):
    with HDF5Writer(tmp_h5):
        pass
    assert tmp_h5.exists()


def test_append_single_batch_shapes(tmp_h5):
    X = np.zeros((10, 18, 8, 8), dtype=np.uint8)
    y = np.full(10, 0.5, dtype=np.float32)
    with HDF5Writer(tmp_h5) as w:
        w.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        assert f["X"].shape == (10, 18, 8, 8)
        assert f["y"].shape == (10,)


def test_append_multiple_batches_accumulates(tmp_h5):
    X = np.zeros((10, 18, 8, 8), dtype=np.uint8)
    y = np.zeros(10, dtype=np.float32)
    with HDF5Writer(tmp_h5) as w:
        w.append(X, y)
        w.append(X, y)
        w.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        assert f["X"].shape == (30, 18, 8, 8)
        assert f["y"].shape == (30,)


def test_correct_dtypes(tmp_h5):
    X = np.zeros((5, 18, 8, 8), dtype=np.uint8)
    y = np.array([1.0, 0.0, 0.5, 1.0, 0.0], dtype=np.float32)
    with HDF5Writer(tmp_h5) as w:
        w.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        assert f["X"].dtype == np.uint8
        assert f["y"].dtype == np.float32


def test_values_preserved(tmp_h5):
    X = np.random.randint(0, 2, (5, 18, 8, 8), dtype=np.uint8)
    y = np.array([1.0, 0.0, 0.5, 1.0, 0.0], dtype=np.float32)
    with HDF5Writer(tmp_h5) as w:
        w.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        np.testing.assert_array_equal(f["X"][:], X)
        np.testing.assert_array_equal(f["y"][:], y)


def test_second_batch_values_preserved(tmp_h5):
    X1 = np.zeros((5, 18, 8, 8), dtype=np.uint8)
    X2 = np.ones((5, 18, 8, 8), dtype=np.uint8)
    y1 = np.zeros(5, dtype=np.float32)
    y2 = np.ones(5, dtype=np.float32)
    with HDF5Writer(tmp_h5) as w:
        w.append(X1, y1)
        w.append(X2, y2)
    with h5py.File(tmp_h5, "r") as f:
        np.testing.assert_array_equal(f["X"][5:], X2)
        np.testing.assert_array_equal(f["y"][5:], y2)
