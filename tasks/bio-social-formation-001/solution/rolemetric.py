"""Determine the best rigid rotation and role assignment of four postures."""

from itertools import permutations

import numpy as np

PERMS = np.array(list(permutations(range(4))))


def tracks_to_features(p, strength=1.5, height=3):
    center = p.mean(-2)
    center = center - center.mean(-2, keepdims=True)
    axis = p[..., 0, :] - p[..., 1, :]
    return np.stack([center, strength * axis], -2) * [1, 1, height]


def costs(A, B):
    # shapes batch, frame, 4 mice, 2 vectors, 3 coordinates
    # score = C - max_theta 2*(D cos(theta)+E sin(theta)+Z)
    n, l = A.shape[:2]
    const = (np.sum(A * A, axis=(1, 2, 3, 4)) + np.sum(B * B, axis=(1, 2, 3, 4)))[
        :, None
    ]
    row = np.arange(4)[None, :]
    results = []

    def pairwise(a, b):
        x = a.transpose(0, 2, 1, 3).reshape(n, 4, -1)
        y = b.transpose(0, 2, 1, 3).reshape(n, 4, -1)
        return (x @ y.transpose(0, 2, 1))[:, row, PERMS].sum(axis=-1)

    ax, ay, az = A.transpose(4, 0, 1, 2, 3)
    for other in (B, B[:, ::-1]):
        bx, by, bz = other.transpose(4, 0, 1, 2, 3)
        dot = pairwise(ax, bx) + pairwise(ay, by)
        cross = pairwise(ay, bx) - pairwise(ax, by)
        z = pairwise(az, bz)
        results.append(
            np.sqrt(np.maximum(0.0, const - 2 * (np.hypot(dot, cross) + z)) / (4 * l))
        )
    return np.stack(results, axis=-1).reshape(n, 48)


def answer(k):
    return list(map(int, PERMS[k // 2] + 1)) + [1 - 2 * int(k % 2)]


def compare(p, qs):
    x = tracks_to_features(p)
    orders = []
    gaps = []
    for i, j, l in qs:
        d = costs(x[None, i : i + l], x[None, j : j + l])[0]
        orders.append(answer(d.argmin()))
        gaps.append(np.sort(d)[1] - d.min())
    return orders, np.array(gaps)
