"""Detect 2D keypoints in the video with an independently trained landmark model."""

import cv2
import numpy as np


def localize(scores):
    shape = scores.shape[:2]
    q = scores.reshape(-1, 48, 48)
    r = np.arange(len(q))
    a = q.reshape(len(q), -1).argmax(1)
    y, x = np.divmod(a, 48)
    z = q[r, y, x]
    # Local soft barycenter inside a 5x5 neighborhood.
    d = np.arange(-2, 3)
    rr, cc = np.meshgrid(d, d, indexing="ij")
    xx = np.clip(x[:, None] + cc.ravel(), 0, 47)
    yy = np.clip(y[:, None] + rr.ravel(), 0, 47)
    v = np.maximum(0, q[r[:, None], yy, xx] - 0.10 * z[:, None]) ** 2
    centers = np.stack([(v * xx).sum(1), (v * yy).sum(1)], axis=1) / (
        v.sum(1)[:, None] + 1e-8
    )
    centers = (centers + 0.5) * (320 / 48) - 0.5
    return np.c_[centers, z].reshape(shape[0] // 3, 3, 4, 3, 3).transpose(0, 2, 3, 1, 4)


def frames(path, step):
    cap = cv2.VideoCapture(str(path))
    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 9128:
        raise ValueError("Unexpected video length")
    for i in range(9128):
        if i % step:
            if not cap.grab():
                raise ValueError("Truncated video")
            continue
        ok, img = cap.read()
        if not ok:
            raise ValueError("Unreadable frame")
        im = cv2.resize(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
            (384, 384),
            interpolation=cv2.INTER_AREA,
        )
        yield (
            im.reshape(2, 192, 2, 192)
            .transpose(0, 2, 1, 3)
            .reshape(4, 1, 192, 192)[:3]
            .copy()
        )
    cap.release()


def estimate2(infer, path, step=2, batch=8):
    bg = np.median(np.stack(list(frames(path, 150))), axis=0).astype(np.float32)
    base = np.sqrt(bg)
    predictions = []
    buf = []

    def extract(buf):
        a = np.sqrt(np.stack(buf).astype(np.float32))
        x = np.stack([a - 6, a - base], axis=2).reshape(-1, 2, 192, 192) * 0.2
        return localize(infer(x))

    for im in frames(path, step):
        buf.append(im)
        if len(buf) == batch:
            predictions.append(extract(buf))
            buf = []
    if buf:
        predictions.append(extract(buf))
    return np.concatenate(predictions)


def cpu(model):
    cv2.setNumThreads(3)
    m = cv2.dnn.readNetFromONNX(str(model))

    def run(x):
        m.setInput(x)
        return m.forward()

    return run
