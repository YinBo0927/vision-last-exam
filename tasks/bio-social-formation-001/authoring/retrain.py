"""Make landmark training targets and train on two separate, proofread sessions."""

import argparse
import os
import subprocess as sp
import time
import tomllib
from pathlib import Path

import cv2
import h5py
import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F
from verify import verify

VIEWS = [("top", 176, 160), ("midL", 240, 208), ("backL", 216, 72)]
D = 192


def prepare(root, m, step):
    root = Path(root)
    with h5py.File(root / "points3d.h5") as f:
        p = f["tracks"][::step]
    p = np.stack((p[:, :, 1:3].mean(2), p[:, :, 3], p[:, :, 6]), axis=2)
    cams = {
        val["name"]: val
        for val in tomllib.loads((root / "calibration.toml").read_text()).values()
        if isinstance(val, dict) and "name" in val
    }
    cache = np.lib.format.open_memmap(
        f"inputs{m}.npy", mode="w+", dtype=np.uint8, shape=(3, len(p), D, D)
    )
    ys = []
    for j, (tag, x, y) in enumerate(VIEWS):
        src = root / (tag + ".mp4")
        assert src.exists(), src
        c = cams[tag]
        uv = cv2.projectPoints(
            p.reshape(-1, 3),
            np.array(c["rotation"]),
            np.array(c["translation"]),
            np.array(c["matrix"]),
            np.array(c["distortions"]),
        )[0].reshape(len(p), 12, 2)
        ys.append(((uv - [x - 0.5, y - 0.5]) / 800).astype("f"))
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "3",
            "-i",
            str(src),
            "-vf",
            f"select='not(mod(n,{step}))',crop=800:800:{x}:{y},scale={D}:{D}:flags=area",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ]
        proc = sp.Popen(args, stdout=sp.PIPE)
        for i in range(len(p)):
            raw = proc.stdout.read(D * D)
            cache[j, i] = np.frombuffer(raw, np.uint8).reshape(D, D)
        assert not proc.stdout.read(1) and proc.wait() == 0
        cache.flush()
        print(tag, len(p), np.nanpercentile(ys[-1], [0, 100]), flush=True)
    np.save(f"labels{m}.npy", np.array(ys))


def conv(i, o, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, k // 2, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class KeyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(conv(2, 16, 5, 2), conv(16, 24, 3, 2), conv(24, 32))
        self.local = nn.Sequential(conv(32, 48, 3, 2), conv(48, 48), conv(48, 64))
        self.context = nn.Sequential(
            conv(64, 80, 3, 2), conv(80, 96), conv(96, 80), conv(80, 64, 1)
        )
        self.merge = nn.Sequential(conv(128, 64), conv(64, 40))
        self.head = nn.Sequential(conv(72, 48), conv(48, 32), nn.Conv2d(32, 12, 1))

    def forward(self, x):
        a = self.first(x)
        b = self.local(a)
        c = self.context(b)
        d = self.merge(torch.cat([b, F.interpolate(c, scale_factor=2)], dim=1))
        return self.head(torch.cat([a, F.interpolate(d, scale_factor=2)], dim=1))


def train(steps=8800, batch=24):
    torch.set_num_threads(3)
    torch.manual_seed(7527)
    rng = np.random.default_rng(4757)
    dev = (
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    net = KeyNet().to(dev).to(memory_format=torch.channels_last)
    arrays = []
    labels = []
    backgrounds = []
    indices = []
    for index, m in enumerate((72, 73)):
        data = np.load(f"inputs{m}.npy")
        labels.append(np.load(f"labels{m}.npy").reshape(-1, 12, 2))
        backgrounds.append(np.load(f"background{m}.npy"))
        indices.extend(np.repeat(3 * index + np.arange(3), data.shape[1]))
        arrays.append(data.reshape(-1, 1, 192, 192))
    im = np.vstack(arrays)
    p = np.vstack(labels)
    bg = torch.from_numpy(np.vstack(backgrounds)[:, None]).to(dev)
    ind = torch.tensor(indices, dtype=torch.long, device=dev)
    del data, arrays
    p = np.nan_to_num(p, nan=-4.0)
    print(
        "training",
        dev,
        im.shape,
        p.shape,
        sum(k.numel() for k in net.parameters()),
        flush=True,
    )
    ix = np.where(np.arange(len(im)) % 17 != 0)[0]
    images = torch.from_numpy(im).to(dev)
    points = torch.from_numpy(p).to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.002, steps, pct_start=0.06
    )
    grid = torch.arange(48, device=dev, dtype=torch.float32).view(1, 1, 1, 48) + 0.5
    start = time.monotonic()
    for k in range(1, steps + 1):
        idx = torch.from_numpy(rng.choice(ix, batch, replace=False)).to(dev)
        x = images.index_select(0, idx).float()
        b = bg.index_select(0, ind.index_select(0, idx)).float()
        x = torch.cat([x, b], dim=1)
        y = points.index_select(0, idx)
        # Horizontal and vertical flips plus a small contrast jitter.
        if rng.random() < 0.5:
            x = x.flip(3)
            y = torch.stack([1 - y[:, :, 0], y[:, :, 1]], 2)
        if rng.random() < 0.5:
            x = x.flip(2)
            y = torch.stack([y[:, :, 0], 1 - y[:, :, 1]], 2)
        x = (x.sqrt() - 6) * 0.2
        x = x * rng.uniform(0.93, 1.07) + rng.uniform(-0.03, 0.03)
        x = torch.cat([x[:, :1], x[:, :1] - x[:, 1:]], dim=1)
        dx = grid - 48 * y[:, :, 0, None, None]
        dy = grid.transpose(2, 3) - 48 * y[:, :, 1, None, None]
        target = torch.exp(-(dx * dx + dy * dy) / (2 * 1.2**2))
        pred = net(x)
        loss = ((pred - target).square() * (1 + target * 4)).mean() * 100.0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if k in (1, 25, 75) or k % 250 == 0:
            val = loss.item()
            print(k, round(time.monotonic() - start, 1), round(val, 4), flush=True)
            if not np.isfinite(val):
                raise RuntimeError("Divergence")
        if k % 2000 == 0 or k == steps:
            torch.save(net.state_dict(), f"vbg-{k}.pt")
    print("finished", flush=True)


def export(k):
    model = KeyNet()
    model.load_state_dict(
        torch.load(f"vbg-{k}.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    x = torch.randn(3, 2, 192, 192)
    path = f"posture{k}.onnx"
    torch.onnx.export(
        model,
        x,
        path,
        input_names=["image"],
        output_names=["locations"],
        dynamic_axes={"image": {0: "N"}, "locations": {0: "N"}},
        dynamo=False,
        opset_version=15,
    )
    net = onnx.load(path)
    onnx.checker.check_model(net)
    net = cv2.dnn.readNetFromONNX(path)
    for n in (3, 12):
        z = torch.randn(n, 2, 192, 192)
        with torch.inference_mode():
            y = model(z).numpy()
        net.setInput(z.numpy())
        a = net.forward()
        err = float(np.max(np.abs(a - y)))
        assert err < 0.001
        print(n, a.shape, err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    src = args.sources.resolve()
    verify(src, training=True)
    args.out.mkdir(parents=True, exist_ok=False)
    os.chdir(args.out)
    for index in (72, 73):
        prepare(src / str(index), index, 5)
        x = np.load(f"inputs{index}.npy", mmap_mode="r")
        np.save(f"background{index}.npy", np.median(x[:, ::25], axis=1).astype("uint8"))
    train()
    export(8800)


if __name__ == "__main__":
    main()
