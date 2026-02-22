import numpy as np
import h5py
import torch
import pytest
from nn_engine.dataset import ChessPositionDataset


@pytest.fixture
def small_h5(tmp_path):
    path = tmp_path / "positions.h5"
    n = 50
    X = np.random.randint(0, 2, (n, 18, 8, 8), dtype=np.uint8)
    y = np.random.choice([0.0, 0.5, 1.0], size=n).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=X)
        f.create_dataset("y", data=y)
    return path, X, y


def test_len_matches_hdf5_rows(small_h5):
    path, X, _ = small_h5
    ds = ChessPositionDataset(path)
    assert len(ds) == len(X)


def test_getitem_returns_tuple(small_h5):
    path, _, _ = small_h5
    ds = ChessPositionDataset(path)
    item = ds[0]
    assert isinstance(item, tuple) and len(item) == 2


def test_tensor_shape(small_h5):
    path, _, _ = small_h5
    ds = ChessPositionDataset(path)
    tensor, _ = ds[0]
    assert tensor.shape == torch.Size([18, 8, 8])


def test_tensor_is_float32(small_h5):
    path, _, _ = small_h5
    ds = ChessPositionDataset(path)
    tensor, _ = ds[0]
    assert tensor.dtype == torch.float32


def test_label_is_scalar_float_tensor(small_h5):
    path, _, _ = small_h5
    ds = ChessPositionDataset(path)
    _, label = ds[0]
    assert isinstance(label, torch.Tensor)
    assert label.shape == torch.Size([])
    assert label.dtype == torch.float32


def test_values_preserved(small_h5):
    path, X, y = small_h5
    ds = ChessPositionDataset(path)
    tensor, label = ds[0]
    np.testing.assert_array_almost_equal(tensor.numpy(), X[0].astype(np.float32))
    assert label.item() == pytest.approx(y[0])


def test_last_index_accessible(small_h5):
    path, X, _ = small_h5
    ds = ChessPositionDataset(path)
    tensor, _ = ds[len(X) - 1]
    assert tensor.shape == torch.Size([18, 8, 8])
