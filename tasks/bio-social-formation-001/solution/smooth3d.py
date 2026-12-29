"""Approximate anatomical paths from calibrated image tracks and confidence."""

import numpy as np
from scipy.linalg import solveh_banded


def projectors(uv, cameras):
    matrices = []
    centers = []
    for j, camera in enumerate(cameras):
        R = np.array(camera["R"])
        p = (uv[..., j, :] - [camera["cx"], camera["cy"]]) / camera["f"]
        z = p
        for _ in range(12):
            z = p / (1 + camera["k"] * (z * z).sum(-1, keepdims=True))
        rays = np.concatenate((z, np.ones_like(z[..., :1])), axis=-1) @ R
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        matrices.append(np.eye(3) - rays[..., None] * rays[..., None, :])
        centers.append(-R.T @ np.array(camera["T"]))
    return np.stack(matrices, -3), np.array(centers)


def solve_timeseries(lhs, rhs, step, weight=1.0):
    n = lhs.shape[0]
    band = np.zeros((7, 3 * n))
    for k in range(3):
        for j in range(k + 1):
            band[k - j, j::3] = lhs[:, k, j]
    v = 0.19 * weight * (2 / step) ** 2
    a = 3.8 * weight * (2 / step) ** 3
    band[0, :-3] += v
    band[0, 3:] += v
    band[3, :-3] -= v
    band[0, :-6] += a
    band[0, 3:-3] += 4 * a
    band[0, 6:] += a
    band[3, :-6] -= 2 * a
    band[3, 3:-3] -= 2 * a
    band[6, :-6] += a
    band[0, :] += 1e-6
    return solveh_banded(band, rhs.ravel(), lower=True, check_finite=False).reshape(
        n, 3
    )


def smooth3d(y, cameras, step=2, sigma=16.0, weight=1.0):
    mat, origins = projectors(y[..., :2], cameras)
    ref = (mat @ origins[..., None])[..., 0]
    n = len(y)
    output = np.empty((n, 4, 2, 3))
    for j in range(4):
        for k in range(2):
            proj = mat[:, j, k]
            c = ref[:, j, k]
            prob = np.clip(y[:, j, k, :, 2], 0.06, 1.0)
            w0 = (prob / 0.7) ** 2.0
            w = w0
            for i in range(12):
                lhs = (w[..., None, None] * proj).sum(1)
                rhs = (w[..., None] * c).sum(1)
                pts = solve_timeseries(lhs, rhs, step, weight)
                err = (proj @ pts[:, None, :, None])[..., 0] - c
                var = np.sum(err**2, axis=-1)
                scale = max(sigma, 75 * 0.67**i)
                w = w0 / (1 + var / scale**2) ** 1.25
            output[:, j, k] = pts
    return output
