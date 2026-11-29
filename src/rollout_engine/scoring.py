"""Forecast scores, following the WeatherBench 2 paper (Rasp et al. 2024), eqs. (1), (2), (5).

* latitude weight w(i): proportional to the area of grid row i (sin of upper edge minus
  sin of lower edge), normalized to mean 1.
* RMSE = sqrt( mean over time, latitude, longitude of w * (forecast - truth)^2 )
  -> the square root is taken AFTER averaging over time. So we keep per-sample
     weighted MSE and combine with `rmse_from_mse`.
* ACC = mean over time of the per-time anomaly correlation (anomaly = value - climatology).

All functions take tensors shaped (batch, channel, lat, lon) and return (batch, channel).
"""

from __future__ import annotations

import numpy as np
import torch


def latitude_weights(latitude_deg: np.ndarray) -> torch.Tensor:
    """Area weight per latitude row, mean 1. Rows must be equally spaced."""
    lat = np.asarray(latitude_deg, dtype=np.float64)
    spacing = abs(lat[1] - lat[0]) if lat.size > 1 else 180.0
    upper = np.clip(lat + spacing / 2, -90, 90)
    lower = np.clip(lat - spacing / 2, -90, 90)
    area = np.abs(np.sin(np.deg2rad(upper)) - np.sin(np.deg2rad(lower)))
    return torch.tensor(area / area.mean(), dtype=torch.float32)


def _weights(w_lat: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return w_lat.to(device=like.device, dtype=like.dtype).view(1, 1, -1, 1)


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, w_lat: torch.Tensor) -> torch.Tensor:
    """Latitude-weighted mean squared error per sample and channel -> (B, C)."""
    return ((pred - target) ** 2 * _weights(w_lat, pred)).mean(dim=(-2, -1))


def rmse_from_mse(mse: torch.Tensor) -> torch.Tensor:
    """Combine per-sample weighted MSE (N, C) into one RMSE per channel (C,)."""
    return mse.mean(dim=0).sqrt()


def weighted_acc(
    pred: torch.Tensor, target: torch.Tensor, climatology: torch.Tensor, w_lat: torch.Tensor
) -> torch.Tensor:
    """Anomaly correlation per sample and channel -> (B, C). Average over samples afterwards."""
    w = _weights(w_lat, pred)
    a_pred = pred - climatology
    a_true = target - climatology
    top = (w * a_pred * a_true).sum(dim=(-2, -1))
    bottom = ((w * a_pred**2).sum(dim=(-2, -1)) * (w * a_true**2).sum(dim=(-2, -1))).sqrt()
    return top / bottom


def weighted_mse_loss(
    pred: torch.Tensor, target: torch.Tensor, w_lat: torch.Tensor
) -> torch.Tensor:
    """Training loss: one number, latitude-weighted MSE over everything."""
    return weighted_mse(pred, target, w_lat).mean()
