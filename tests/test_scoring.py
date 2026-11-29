"""Tests for the scoring math (WeatherBench 2 definitions)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rollout_engine.scoring import (
    latitude_weights,
    rmse_from_mse,
    weighted_acc,
    weighted_mse,
)

LAT_64x32 = np.linspace(-87.1875, 87.1875, 32)  # the real 5.625-degree grid


def test_latitude_weights_mean_one_and_follow_cosine_on_the_real_grid() -> None:
    w = latitude_weights(LAT_64x32)
    assert abs(float(w.mean()) - 1) < 1e-6
    cosine = np.cos(np.deg2rad(LAT_64x32))
    np.testing.assert_allclose(w.numpy(), cosine / cosine.mean(), rtol=1e-5)
    assert w[0] < w[16]  # polar rows count less than equatorial rows


def test_weighted_mse_of_a_constant_error() -> None:
    w = latitude_weights(LAT_64x32)
    truth = torch.randn(2, 3, 32, 64)
    mse = weighted_mse(truth + 2.0, truth, w)
    assert mse.shape == (2, 3)
    torch.testing.assert_close(mse, torch.full((2, 3), 4.0))


def test_rmse_takes_the_square_root_after_averaging_over_time() -> None:
    mse = torch.tensor([[1.0], [9.0]])  # two time steps
    assert float(rmse_from_mse(mse)[0]) == pytest.approx(np.sqrt(5.0))  # not (1 + 3) / 2 = 2


def test_acc_perfect_opposite_and_scale_free() -> None:
    w = latitude_weights(LAT_64x32)
    clim = torch.randn(1, 2, 32, 64)
    truth = clim + torch.randn(1, 2, 32, 64)
    torch.testing.assert_close(weighted_acc(truth, truth, clim, w), torch.ones(1, 2))
    opposite = clim - (truth - clim)
    torch.testing.assert_close(weighted_acc(opposite, truth, clim, w), -torch.ones(1, 2))
    scaled = clim + 3 * (truth - clim)  # ACC ignores the size of the anomaly
    torch.testing.assert_close(weighted_acc(scaled, truth, clim, w), torch.ones(1, 2))
