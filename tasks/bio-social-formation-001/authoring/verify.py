"""Author-only verification using the cited public dataset outside the task."""

import argparse
import hashlib
import itertools
import json
import tomllib
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

TASK = Path(__file__).resolve().parents[1]
HERE = TASK / "authoring"
ORDER = [2, 0, 3, 1]
VIEWS = [
    ("top", 176, 160),
    ("midL", 240, 208),
    ("backL", 216, 72),
    ("mid", 258, 224),
    ("topL", 222, 154),
    ("back", 436, 190),
]


def verify(root, training=False):
    sources = json.loads((HERE / "sources.json").read_text())
    for rel, source in sources["files"].items():
        if rel.startswith("71/") == training:
            continue
        path = root / rel
        with path.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest() == source["sha256"]
            ), rel


def read(path):
    with h5py.File(path) as h5:
        return h5["tracks"][::2]


def cameras(base):
    rig = tomllib.loads((base / "calibration.toml").read_text())
    entries = {
        x["name"]: x for x in rig.values() if isinstance(x, dict) and "name" in x
    }
    alignment = tomllib.loads((base / "alignment.toml").read_text())
    U = np.array(alignment["rotation"], float)
    t = np.array(alignment["translation"], float)
    cams = []
    for key, x, y in VIEWS:
        raw = entries[key]
        C = cv2.Rodrigues(np.array(raw["rotation"]))[0]
        r = C @ U.T
        v = C @ t + np.array(raw["translation"])
        cams.append(
            {
                "R": r.round(9).tolist(),
                "T": v.round(6).tolist(),
                "f": round(raw["matrix"][0][0] * 0.4, 8),
                "cx": round((640 - x) * 0.4 - 0.5, 4),
                "cy": round((512 - y) * 0.4 - 0.5, 4),
                "k": round(raw["distortions"][0], 9),
            }
        )
    return cams


def recorded(base, proxy=True):
    pts = []
    for key, x, y in VIEWS:
        with h5py.File(base / (key + "_inference_h5.h5")) as h5:
            v = h5["tracks"][:].transpose(3, 0, 2, 1)[::2, ORDER]
        h = v[:, :, 1:3].mean(2)
        # Use the proofread head node as a proxy when an ear is missing.
        if proxy:
            h = np.where(np.isnan(h), v[:, :, 5], h)
        pts.append((np.stack([h, v[:, :, 3]], axis=2) - [x - 0.5, y - 0.5]) * 0.4 - 0.5)
    return np.stack(pts, axis=-2)


def project(p, cam):
    w = p @ np.array(cam["R"]).T + cam["T"]
    a = w[..., :2] / w[..., 2, None]
    return [cam["cx"], cam["cy"]] + a * cam["f"] * (
        1 + cam["k"] * (a * a).sum(-1, keepdims=True)
    )


def visibility(p, x, cams, queries):
    # The head proxy is compared against the midpoint reprojected from 3D.
    uv = np.stack([project(p, c) for c in cams[:4]], axis=-2)
    support = (np.linalg.norm(x[..., :4, :] - uv, axis=-1) < 6).sum(-1)
    counts = []
    longest = 0
    for a, b, n in queries:
        for i in (a, b):
            s = support[i : i + n]
            counts.extend(s.ravel().tolist())
            run = np.zeros_like(s[0])
            for row in s:
                run = np.where(row < 2, run + 1, 0)
                longest = max(longest, int(run.max()))
    print(
        "Landmark samples by supporting view count 0..4",
        np.bincount(counts, minlength=5),
    )
    print("Max consecutive samples with <2 views within a window", longest)
    assert min(counts) >= 1 and longest <= 2
    return np.rint(uv[0, :, :, 0]).astype(int).tolist()


def reference(p, queries):
    # Direct enumeration by orthogonal Procrustes independent implementation.
    result = []
    gaps = []
    for a, b, L in queries:

        def tensors(t, L=L):
            y = p[t : t + L]
            mid = (y[:, :, 0] + y[:, :, 1]) / 2
            return np.stack(
                (
                    mid - np.mean(mid, axis=1, keepdims=True),
                    1.5 * (y[:, :, 0] - y[:, :, 1]),
                ),
                2,
            ) * [1, 1, 3]

        x = tensors(a).reshape(-1, 3)
        y = tensors(b)
        costs = []
        for perm in itertools.permutations(range(4)):
            for sign in (1, -1):
                z = y[::sign, perm].reshape(-1, 3)
                u, _, v = np.linalg.svd(z[:, :2].T @ x[:, :2])
                rot = np.eye(3)
                rot[:2, :2] = u @ np.diag([1, np.sign(np.linalg.det(u @ v))]) @ v
                loss = float(np.sqrt(np.sum((z @ rot - x) ** 2) / (L * 4)))
                costs.append((loss, [q + 1 for q in perm] + [sign]))
        costs.sort()
        result.append(costs[0][1])
        gaps.append([a, b, L, costs[0][0], costs[1][0], costs[1][0] - costs[0][0]])
    return result, gaps


def triangulate(uv, cameras):
    # Fit the point at smallest summed squared distance to valid camera rays.
    # A single view cannot constrain depth, so leave those samples for interpolation.
    left = np.zeros((*uv.shape[:-2], 3, 3))
    right = np.zeros_like(left[..., 0])
    for j, camera in enumerate(cameras):
        R, t = np.array(camera["R"]), np.array(camera["T"])
        p = (uv[..., j, :] - [camera["cx"], camera["cy"]]) / camera["f"]
        valid = np.isfinite(p).all(-1)
        z = p = np.where(valid[..., None], p, 0)
        for _ in range(10):
            z = p / (1 + camera["k"] * (z * z).sum(-1, keepdims=True))
        rays = np.concatenate([z, np.ones_like(z[..., :1])], -1) @ R
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        matrix = (np.eye(3) - rays[..., :, None] * rays[..., None, :]) * valid[
            ..., None, None
        ]
        left += matrix
        right += matrix @ (-R.T @ t)
    ok = np.linalg.det(left) > 0.02
    xyz = np.full_like(right, np.nan)
    xyz[ok] = np.linalg.solve(left[ok], right[ok, :, None])[..., 0]
    return xyz


def fill(tracks, sampled_at, times):
    cols = tracks.reshape(len(sampled_at), -1)
    a = np.zeros((len(times), cols.shape[1]))
    for k, col in enumerate(cols.T):
        keep = np.isfinite(col)
        a[:, k] = np.interp(times, sampled_at[keep], col[keep])
    return a.reshape((len(times),) + tracks.shape[1:])


def estimate(uv, cameras, times, num_frames):
    points = triangulate(uv, cameras)
    points = fill(points, times, times)
    # Remove isolated bad detections; preserve rearing and genuine direction changes.
    local = median_filter(points, size=(5, 1, 1, 1), mode="nearest")
    points[np.linalg.norm(points - local, axis=-1) > 60] = np.nan
    points = fill(points, times, np.arange(num_frames))
    return gaussian_filter1d(points, 1.25, axis=0, mode="nearest")


def reduced_checks(points, gt, queries, kind):
    total = correct = 0
    gaps = []
    for (a, b, L), expected in zip(queries, gt):
        t = np.arange(L)
        if kind == "direct stereo":
            # Both directions must use exactly the same set of time indices.
            good = np.isfinite(points[a : a + L]).all((1, 2, 3)) & np.isfinite(
                points[b : b + L]
            ).all((1, 2, 3))
            t = t[good & good[::-1]]
        elif kind == "endpoints":
            t = t[[0, -1]]
        assert len(t)
        offset = {"early": -1, "late": 1}.get(kind, 0)
        data = np.vstack([points[t + a], points[t + b + offset]])
        rows, r = reference(data, [[0, len(t), len(t)]])
        correct += int(rows[0] == expected)
        gaps.append(r[0][-1])
        total += len(t)
    print(kind, "paired times", total, "correct", correct, "minimum gap", min(gaps))
    if kind != "endpoints":
        assert correct == len(gt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--check-training", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    verify(args.sources)
    if args.check_training:
        verify(args.sources, True)
    base = args.sources / "71"
    a = read(base / "aligned_points3d.h5")[:, ORDER]
    p = np.stack([a[:, :, 1:3].mean(2), a[:, :, 3]], 2)
    assert p.shape == (9128, 4, 2, 3) and np.isfinite(p).all()
    q = json.loads((TASK / "solution/parameters.json").read_text())
    cams = cameras(base)
    queries = q["queries"]
    assert q["cameras"] == cams[:4]
    x = recorded(base)
    initial = visibility(p, x, cams, queries)
    fields = (TASK / "instruction.md").read_text().split("```")
    assert initial == [json.loads(row) for row in fields[1].strip().splitlines()]
    assert cams[:4] == json.loads(fields[5].removeprefix("json"))
    assert queries == [json.loads(row) for row in fields[7].strip().splitlines()]
    # Independently recover every label by SVD from the original 3D tracks.
    gt, stats = reference(p, queries)
    assert gt == json.loads((TASK / "tests/gt.json").read_text())["assignments"]
    print("Reference rows and minimum gap", len(gt), min(s[-1] for s in stats))
    report = [
        ["a", "b", "L", "best", "second", "gap", "four_views_gap", "withheld_pair_gap"]
    ]
    controls = []
    for ids in [[0, 1, 2, 3], [4, 5]]:
        world = estimate(
            x[..., ids, :], [cams[i] for i in ids], np.arange(len(p)), len(p)
        )
        g, r = reference(world, queries)
        print(
            "Auxiliary camera subset",
            ids,
            "correct",
            sum(v == w for v, w in zip(g, gt)),
            "minimum gap",
            min(s[-1] for s in r),
        )
        assert g == gt
        controls.append(r)
    for t, s in enumerate(stats):
        report.append(s + [m[t][-1] for m in controls])
    if args.report:
        import csv

        with args.report.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(report)
    for label, y in [
        ("ignore elevation", p * [1, 1, 0]),
        ("omit posture", np.repeat(p.mean(2, keepdims=True), 2, axis=2)),
    ]:
        g, _ = reference(y, queries)
        print(label, "wrong rows", sum(v != w for v, w in zip(g, gt)))
    for kind in ("endpoints", "early", "late"):
        reduced_checks(p, gt, queries, kind)
    # Omit any time without direct stereo support for both ears' midpoint
    # and the tail root of all animals. No trimming against the answer or 3D GT.
    direct = recorded(base, proxy=False)
    reduced_checks(
        triangulate(direct[..., :4, :], cams[:4]), gt, queries, "direct stereo"
    )
    if args.video:
        from render import encode

        if args.video.exists():
            raise FileExistsError("Choose a new output path")
        encode(base, args.video, 2, 320, 25)


if __name__ == "__main__":
    main()
