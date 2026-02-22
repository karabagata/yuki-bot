import torch
from nn_engine.model import ValueNetwork


def test_output_shape_single():
    model = ValueNetwork()
    x = torch.zeros(1, 18, 8, 8)
    out = model(x)
    assert out.shape == (1, 1)


def test_output_shape_batch():
    model = ValueNetwork()
    x = torch.zeros(32, 18, 8, 8)
    out = model(x)
    assert out.shape == (32, 1)


def test_output_bounded_between_zero_and_one():
    model = ValueNetwork()
    x = torch.randn(64, 18, 8, 8)
    out = model(x)
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0


def test_output_is_float32():
    model = ValueNetwork()
    x = torch.zeros(4, 18, 8, 8)
    out = model(x)
    assert out.dtype == torch.float32


def test_parameter_count_is_approx_1_5m():
    model = ValueNetwork()
    total = sum(p.numel() for p in model.parameters())
    assert 1_000_000 < total < 2_000_000, f"Got {total:,} parameters"


def test_forward_does_not_crash_on_ones_input():
    model = ValueNetwork()
    x = torch.ones(8, 18, 8, 8)
    out = model(x)
    assert out.shape == (8, 1)


def test_model_is_in_eval_mode_by_default_after_eval_call():
    model = ValueNetwork()
    model.eval()
    assert not model.training
