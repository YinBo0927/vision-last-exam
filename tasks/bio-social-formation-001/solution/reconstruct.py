"""Offline solution. All tracking measurements are inferred from the video."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from vision import cpu, estimate2

from rolemetric import compare
from smooth3d import smooth3d

HERE = Path(__file__).resolve().parent
# Mice in the order listed in the question, top left, H then B.
ANCHORS = np.array(
    [
        [146, 158, 186, 163],
        [129, 140, 117, 192],
        [162, 126, 196, 101],
        [221, 155, 166, 143],
    ]
)


def solve(path):
    q = json.loads((HERE / "parameters.json").read_text())
    model = cpu(HERE / "posture.onnx")
    # First three panels suffice for this replay. The fourth panel is an
    # additional observation for occlusions and for independent checking.
    y = estimate2(model, path, step=2)
    cost = cdist(ANCHORS, y[0, :, :2, 0, :2].reshape(4, 4))
    order = linear_sum_assignment(cost)[1]
    p = smooth3d(y[:, order, :2], q["cameras"][:3], step=2)
    points = np.empty((9128, 4, 2, 3))
    points[::2] = p
    points[1:-1:2] = 0.5 * (p[1:] + p[:-1])
    points[-1] = p[-1]
    rows, gaps = compare(points, q["queries"])
    print("Minimum gap in weighted RMS error, mm", float(gaps.min()))
    return {"assignments": rows}


if __name__ == "__main__":
    data = solve(Path("input.mp4"))
    Path("answer.json").write_text(json.dumps(data) + "\n")
