# Author checks for social formations

## Why the video determines the answer

The upper left panel fixes four identities at frame 0, and all 9,128 frames have
three more synchronized views for checking the ears and tail roots through
contacts. Triangulate each animal's ear midpoint and tail root, subtract the
group mean from each midpoint of those two landmarks, and retain the directed
body vectors. For every pair of windows, minimize over a single yaw by planar
Procrustes analysis for each of 24 permutations in both time directions.
Every discrete minimum beats the runner-up by at least 22.00 weighted RMS mm
in the scientific reference and survives both a separate video-only replay and
a reconstruction from two cameras excluded from the video.

## Source and scope

The [SLAP-2M dataset](https://huggingface.co/datasets/talmolab/slap-2m)
released with [LUC3D](https://talmolab.github.io/luc3d-page/) provides
synchronized real recordings of mice, camera calibration, identity tracks
and proofread 3D poses. See `../NOTICE` and `sources.json` for credit, session
identifiers, revision, exact files and SHA-256 values. The benchmark uses the
published, proofread `aligned_points3d.h5` for one four-animal recording
(session directory ending in 145420). It does not use raw SLEAP predictions
or the reference solver's detections for labels. Author-side indices 71, 72
and 73 are local aliases. The captures come from the same apparatus and day.
The split is by recording, with no claim of disjoint animals.

This task introduces a comparison of *group roles* in separate time windows.
It requires a many-animal permutation, temporal direction and a shared yaw.
There is no frame synchronization to infer between cameras. The windows are
excerpted by index from the same unbroken recording. They start 106.2 to
502.7 seconds apart and last 39, 51, 65 or 82 frames. The 56 pairs cover
2,921 distinct frames, with repeated windows contributing repeated samples.
Instances were selected for multi-view support, stability of the decision
under measurement changes, a spread of time periods and assignments, and to
penalize flat or center-only shortcuts. The question, recording and answers
were frozen before the frontier attempt.

## Replaying the evidence

From the task directory, run `python3 authoring/check.py` with Python 3.11+,
NumPy, SciPy, OpenCV with DNN and H.264 support, and Bash. This needs no
dataset access. The oracle receives a temporary workspace containing the
delivered movie. It reads fixed anchors, calibration and query data copied
from the instruction. The test harness separately checks the verifier with
the resulting answer, missing, malformed and adversarial submissions and
three text-only guesses. The answer key stays out of the environment.

For source checks, obtain the public files at the revision in `sources.json`.
Place each file at its local key under a separate SOURCE directory. This
example uses the Hub client outside Harbor and will not overwrite files.

```python
from pathlib import Path
import json
import shutil
from huggingface_hub import hf_hub_download

manifest = json.loads(Path("authoring/sources.json").read_text())
for name, info in manifest["files"].items():
    path = Path("SOURCE") / name
    if path.exists():
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(manifest["dataset"], info["path"],
                          repo_type="dataset", revision=manifest["revision"])
    shutil.copyfile(src, path)
```

Install h5py for reading the scientific data. Rebuild the labels and margin
table without the neural detector or its code. The optional video rebuild
uses FFmpeg with libx264. Keep the outputs outside this task.

```sh
python3 authoring/verify.py SOURCE --check-training --report /tmp/formation.csv
python3 authoring/verify.py SOURCE --video /tmp/formation.mp4
```

The first script verifies file hashes and compares the four calibrations,
anchors and all windows with the question. The second command also crops
the same 800 by 800 regions, scales them to 320 by 320, keeps alternate
source frames, tiles them and removes audio and source metadata. Source
frames 0, 2, …, 18254 map to frames 0, 1, …, 9127. A rebuild with FFmpeg
8.0.1 and the same encoder produced an identical file. Different H.264
encoders can give different bytes.

## Quantitative checks

The error columns in `gaps.csv` report `sqrt(objective / (4 * L))`, a
weighted RMS error in millimeters. It preserves the minimizer. The gap is the
second-lowest value minus the lowest. There is no continuous value to grade.

| Reconstruction or change | Matching rows | Smallest gap in weighted RMS mm |
| --- | ---: | ---: |
| Released 3D, independent SVD implementation | 56/56 | 22.0095 |
| Four proofread 2D streams in the task, triangulated | 56/56 | 18.4480 |
| Only topL and back, both excluded from the task | 56/56 | 11.6385 |
| Only samples with direct stereo support, without filling | 56/56 | 10.0658 |
| Second window starts one frame earlier | 56/56 | 20.9111 |
| Second window starts one frame later | 56/56 | 21.6868 |
| Video-only oracle, three panels, every other frame | 56/56 | 10.6343 |
| Only endpoints of windows, even with reference 3D | 46/56 | |
| Ignore elevation, even with reference horizontal coordinates | 25/56 | |
| Remove body vectors and compare centers only | 8/56 | |

The 2D checks share the dataset's calibration and proofreading pipeline.
They test different camera inputs and do not constitute a second independent
ground truth. When ears are missing, the first two triangulation checks
allow the released head point as a proxy. Of 44,176 queried landmark samples
counted with repetitions, 239 agree with the reference projection to within
6 pixels in just one delivered view and none has zero supporting views.
No such run exceeds two consecutive frames inside a window. A separate
direct-stereo check omits the head proxy, gap filling, temporal smoothing
and filtering against the reference. It keeps only paired times with
multi-view measurements for all required landmarks on all four animals in
both directions, leaving 1,843 paired times across the queries.

## Solver provenance

The small fully convolutional detector is trained on two different recordings
(ending in 150448 and 151549). It consumes a grayscale image and a contrast
image for one panel and returns landmark heatmaps. It receives no frame
index, query, test pose file or answer. Hungarian matching uses the stated
frame-0 anchors. The solver fits 3D tracks to calibrated rays with temporal
regularization, interpolates intervening frames and optimizes yaw analytically
using dot and cross products. The fourth panel is redundant in this replay.

To regenerate the detector, install PyTorch and ONNX in the source-check
environment and run `python3 authoring/retrain.py SOURCE NEW_DIRECTORY` with
a new output path. The training loop reads only 72 and 73, samples every
fifth frame from the three used views, and optimizes for 8,800 steps with
24 samples per step. The shipped checkpoint is the ONNX export at step
8,800. A repeat on the same Apple silicon system with PyTorch 2.16.0 and
ONNX 1.24.0 reproduced SHA-256
`7513356efb6ebe805b609b0942d932e3e1b4773dc4499cf542ba0b98d8f7b01e`.
Training need not be bitwise deterministic across hardware or versions.

## Frontier failure

Two separate Codex CLI runs used GPT-6.3 Astra with reasoning effort xhigh.
Each started an empty ephemeral session in a fresh workspace containing only
the video. Both runs used byte-identical prompts, media, key and verifier. The
instruction followed the neutral path and tool prefix in the result file.
Web search, apps, plugins, memory and subagents were disabled. The solver's
tool sandbox disallowed network access and reads of the task, source and
other trial directories. A separate check of that policy denied a sibling
file read and a loopback connection. The client still used its model
provider. The isolation applies to solving tools, not to the host machine.

Trial 1 returned normally in 3,116 seconds, within 7,200. All 56 rows
were valid permutations with legal directions. The frozen verifier assigned
zero because two rows differed. At row 23, all four roles and the direction
were wrong. At row 25, the roles were right but the direction was reversed.
The published 3D tracks give best versus next-best gaps of 25.96 and 34.07
weighted RMS mm. The two withheld cameras independently reproduce both
assignments with gaps above 24 mm.

For attribution, the model's final pose estimates were replayed in a separate
copy after grading. Feeding these poses to the SVD implementation reproduces
all 56 submitted rows. Elevation RMSE was 19.56 and 18.74 mm for the two
failed comparisons. Substituting only the reference heights while holding
the estimated horizontal coordinates fixed recovers both decisions. This
locates a sufficient source of error in 3D pose recovery. It does not imply
that all other measurements were accurate.

`frontier/trial-1/` contains the settings and hashes, exact submitted answer
and numeric estimates for only the failed windows (mm rounded to 0.001).
No private reasoning traces are included. Run `python3 authoring/audit.py`
to regrade and recover the misses from the saved estimates. Add `SOURCE`
as an argument to repeat the height substitution against the scientific
reference. The checks above require no model API.

### Blind repeat and camera sensitivity

Trial 2 returned normally in 2,849 seconds. It scored 0 with 52 of 56
rows correct. All rows were valid. It repeated the exact two wrong
answers from the first run, also swapping all four roles on row 22
and reversing only the time direction on row 27. See `frontier/trial-2/`.
Only the submitted decisions were available for this repeat. The height
substitution above applies to the first run only.

| Query | Mistake in trial 2 | Reference gap | Four views | Withheld pair |
| --- | --- | ---: | ---: | ---: |
| 22 | Roles | 26.17 | 27.66 | 19.59 |
| 23 | Roles and time direction | 25.96 | 24.17 | 24.71 |
| 25 | Time direction | 34.07 | 35.35 | 25.07 |
| 27 | Time direction | 26.23 | 25.93 | 34.02 |

All gaps are in weighted RMS mm. Using the proofread 2D tracks, all four
subsets of three delivered views recover all 56 answers. All six pairs
recover the four rows in this table. Two pairs (panels 1+4 and 3+4,
numbered in reading order) each miss row 43 elsewhere in the task. This
test measures sensitivity to viewpoint removal after the identities have
been established. It is separate from the video-only replay. Run
`python3 authoring/audit.py SOURCE` to repeat it.
