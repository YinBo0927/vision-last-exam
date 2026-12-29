"""Offline, exact grading of a single integer table."""
import json
from pathlib import Path
import sys


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def valid(pred, key, rows):
    if type(pred) is not dict or set(pred) != {key}:
        return False
    table = pred[key]
    if type(table) is not list or len(table) != len(rows):
        return False
    return all(type(row) is list and len(row) == len(ref)
               and all(type(x) is int for x in row) and row == ref
               for row, ref in zip(table, rows))


def main():
    path, logs = map(Path, sys.argv[1:])
    gt = json.loads(Path(__file__).with_name("gt.json").read_text())
    key, = gt
    try:
        with path.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("file too large")
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        reward = int(valid(data, key, gt[key]))
    except (OSError, ValueError, RecursionError):
        reward = 0
    (logs / "report.json").write_text(json.dumps({"reward": reward}) + "\n")
    (logs / "reward.txt").write_text(str(reward) + "\n")


if __name__ == "__main__":
    main()
