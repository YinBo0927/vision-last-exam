"""Regrade sanitized frontier answers and reproduce the failed-window analysis."""

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from verify import HERE, ORDER, TASK, cameras, estimate, read, recorded, reference, verify


def check(run, label, root):
    result = json.loads((run / "result.json").read_text())
    assert (result["model"], result["effort"]) == ("gpt-6.3-astra", "xhigh")
    assert result["rc"] == 0 and result["input_intact"] and not result["solver_network"]
    assert result["web_search"] == 0 and result["working_inputs"] == ["input.mp4"]
    assert 0 < result["runtime_seconds"] < result["timeout_seconds"]
    answer = run / "answer.json"
    for key, asset in [
        ("instruction", TASK / "instruction.md"),
        ("input", TASK / "environment/assets/input.mp4"),
        ("gt", TASK / "tests/gt.json"),
        ("grader", TASK / "tests/evaluate.py"),
        ("answer", answer),
    ]:
        assert hashlib.sha256(asset.read_bytes()).hexdigest() == result[key + "_sha256"]
    prompt = result["prompt_prefix"] + (TASK / "instruction.md").read_text()
    assert hashlib.sha256(prompt.encode()).hexdigest() == result["prompt_sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, TASK / "tests/evaluate.py", answer, tmp], check=True
        )
        assert int((Path(tmp) / "reward.txt").read_text()) == result["reward"]
    pred = json.loads(answer.read_text())
    assert list(pred) == ["assignments"]
    rows = pred["assignments"]
    assert len(rows) == len(label) == 56
    assert all(
        len(r) == 5
        and all(type(v) is int for v in r)
        and sorted(r[:4]) == [1, 2, 3, 4]
        and r[4] in [-1, 1]
        for r in rows
    )
    misses = [i for i, pair in enumerate(zip(rows, label), 1) if pair[0] != pair[1]]
    assert misses == result["wrong_rows_one_based"]
    assert result["correct"] == 56 - len(misses)
    print(run.name, "reward", result["reward"], "incorrect rows", misses)
    saved = run / "failed_windows.csv"
    if not saved.exists():
        return
    x = np.loadtxt(saved, delimiter=",", skiprows=1)
    est = np.full((9128, 4, 2, 3), np.nan)
    indices = x[:, 0].astype(int)
    est[indices] = x[:, 1:].reshape(-1, 4, 2, 3)
    qs = json.loads((TASK / "solution/parameters.json").read_text())["queries"]
    clipped = [qs[j - 1] for j in misses]
    frames = np.unique(
        np.concatenate([np.arange(t, t + l) for a, b, l in clipped for t in (a, b)])
    )
    assert np.array_equal(indices, frames)
    reconstructed, stats = reference(est, clipped)
    assert reconstructed == [rows[j - 1] for j in misses]
    print("Reproduced submitted missed rows from estimated poses", len(misses))
    if root is None:
        return
    a = read(root / "71/aligned_points3d.h5")[:, ORDER]
    truth = np.stack([a[:, :, 1:3].mean(2), a[:, :, 3]], 2)
    exact, verified = reference(truth, clipped)
    assert exact == [label[j - 1] for j in misses]
    changed = est.copy()
    changed[..., 2] = truth[..., 2]
    height, _ = reference(changed, clipped)
    for i, (a, b, l) in enumerate(clipped):
        idx = np.r_[a : a + l, b : b + l]
        errors = np.sqrt(np.mean((truth[idx] - est[idx]) ** 2, axis=(0, 1, 2)))
        print(
            "row",
            misses[i],
            "XYZ RMSE (mm)",
            errors.round(2),
            "gap (mm)",
            round(verified[i][-1], 2),
            "estimate gap (mm)",
            round(stats[i][-1], 2),
            "height substitution recovers",
            height[i] == exact[i],
        )


def camera_subsets(root, truth, failures):
    """Sensitivity check on the released, proofread view tracks."""
    base = root / "71"
    uv, cams = recorded(base), cameras(base)
    queries = json.loads((TASK / "solution/parameters.json").read_text())["queries"]
    for n in (3, 2):
        for indices in itertools.combinations(range(4), n):
            est = estimate(
                uv[..., list(indices), :],
                [cams[j] for j in indices],
                np.arange(len(uv)),
                len(uv),
            )
            rows, gaps = reference(est, queries)
            bad = [i for i, (p, t) in enumerate(zip(rows, truth), 1) if p != t]
            assert not set(bad).intersection(failures)
            if n == 3:
                assert not bad
            print(
                "panels", [j + 1 for j in indices],
                "misses", bad,
                "min gap", round(min(g[-1] for g in gaps), 3),
                "min gap on blind misses",
                round(min(gaps[j - 1][-1] for j in failures), 3),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    args = parser.parse_args()
    if args.source:
        verify(args.source)
    label = json.loads((TASK / "tests/gt.json").read_text())["assignments"]
    failures, prompts = set(), set()
    for trial in sorted((HERE / "frontier").glob("trial-*")):
        check(trial, label, args.source)
        decision = json.loads((trial / "result.json").read_text())
        failures.update(decision["wrong_rows_one_based"])
        prompts.add(decision["prompt_sha256"])
    assert len(prompts) == 1
    if args.source:
        camera_subsets(args.source, label, failures)


if __name__ == "__main__":
    main()
