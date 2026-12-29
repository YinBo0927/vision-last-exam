"""Run in the task root. The oracle sees a temporary copy of the challenge inputs."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from text_only import guesses

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    work = folder / "workspace"
    shutil.copytree("environment/assets", work)
    answer = work / "answer.json"
    env = dict(os.environ, VLE_WORKSPACE_DIR=str(work), VLE_LOG_DIR=tmp)

    def check(label, expected):
        subprocess.run(["bash", "tests/test.sh"], check=True, env=env)
        assert int((folder / "reward.txt").read_text()) == expected, label
        assert json.loads((folder / "report.json").read_text())["reward"] == expected
        print(label, expected)

    check("missing", 0)
    subprocess.run(["bash", "solution/solve.sh"], check=True, env=env)
    check("reference replay", 1)
    correct = json.loads(answer.read_text())
    (key,) = correct
    rows = correct[key]
    for label, content in [
        ("blank", b""),
        ("malformed", b"{"),
        ("invalid encoding", b"\xff"),
        ("deep", b"[" * 1500 + b"]" * 1500),
        ("bad type", b"null"),
        ("duplicate", ('{"' + key + '":[],' + json.dumps(correct)[1:]).encode()),
        ("oversize", b" " * 65537 + json.dumps(correct).encode()),
        ("extra key", json.dumps(dict(correct, extra=True)).encode()),
        ("truncated", json.dumps({key: rows[:-1]}).encode()),
        ("extra row", json.dumps({key: rows + [rows[0]]}).encode()),
        ("reversed", json.dumps({key: rows[::-1]}).encode()),
        ("constant", json.dumps({key: [rows[0]] * len(rows)}).encode()),
        ("zeros", json.dumps({key: [[0] * len(r) for r in rows]}).encode()),
    ]:
        answer.write_bytes(content)
        check(label, 0)
    for j, value in enumerate(rows[0]):
        for bad in (True, float(value), str(value), None, value + 1, value - 1):
            row = rows[0].copy()
            row[j] = bad
            answer.write_text(json.dumps({key: [row] + rows[1:]}))
            check(f"column {j} altered to {bad!r}", 0)
    # The byte limit is inclusive. Reject ambiguous or non-integer JSON.
    correct_bytes = json.dumps(correct).encode()
    for size in [65536, 65537]:
        answer.write_bytes(correct_bytes.ljust(size))
        check("bytes " + str(size), int(size == 65536))
    for token in (
        "NaN",
        "Infinity",
        "-Infinity",
        "1e400",
        "0.0",
        "false",
        "null",
        "1" * 5500,
    ):
        # Start with a valid object and replace just the first integer.
        j = correct_bytes.index(b"[[") + 2
        k = min(
            i
            for i in [correct_bytes.find(b",", j), correct_bytes.find(b"]", j)]
            if i > j
        )
        answer.write_bytes(correct_bytes[:j] + token.encode() + correct_bytes[k:])
        check("invalid number " + token[:12], 0)
    distinct = next(i for i, row in enumerate(rows) if row != rows[0])
    shuffled = rows.copy()
    shuffled[0], shuffled[distinct] = shuffled[distinct], shuffled[0]
    for label, bad in [
        ("duplicate equal", b"{" + correct_bytes[1:-1] + b"," + correct_bytes[1:]),
        ("padded key", json.dumps({key: rows, " " + key + " ": rows}).encode()),
        ("missing key", b"{}"),
        ("object row", json.dumps({key: [{}] + rows[1:]}).encode()),
        ("array root", json.dumps(rows).encode()),
        ("short row", json.dumps({key: [rows[0][:-1]] + rows[1:]}).encode()),
        ("long row", json.dumps({key: [rows[0] + [0]] + rows[1:]}).encode()),
        ("trailing object", correct_bytes + b"{}"),
        ("duplicate item", json.dumps({key: [rows[distinct]] + rows[1:]}).encode()),
        ("swapped items", json.dumps({key: shuffled}).encode()),
    ]:
        answer.write_bytes(bad)
        check(label, 0)

    for label, baseline in guesses(Path("instruction.md").read_text()):
        assert all(
            sorted(row[:4]) == [1, 2, 3, 4] and row[4] in (1, -1) for row in baseline
        )
        assert len(baseline) == len(rows)
        answer.write_text(json.dumps({"assignments": baseline}))
        check(label, 0)
