import subprocess as sp

views = [("top", 176, 160), ("midL", 240, 208), ("backL", 216, 72), ("mid", 258, 224)]


def encode(root, out, stride, size, crf, n=18255):
    cmd = ["ffmpeg", "-v", "error", "-y", "-filter_complex_threads", "3"]
    filters = []
    for j, (k, x, y) in enumerate(views):
        cmd += ["-threads", "2", "-i", str(root / (k + ".mp4"))]
        filters.append(
            f"[{j}:v]select='not(mod(n,{stride}))',setpts=N*{stride}/30/TB,crop=800:800:{x}:{y},scale={size}:{size}:flags=area,setsar=1[v{j}]"
        )
    filters.append(
        "[v0][v1]hstack=inputs=2:shortest=1[t];[v2][v3]hstack=inputs=2:shortest=1[b];[t][b]vstack=inputs=2:shortest=1[v]"
    )
    cmd += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[v]",
        "-frames:v",
        str((n + stride - 1) // stride),
        "-r",
        str(30 // stride),
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        "-map_metadata",
        "-1",
        "-an",
        str(out),
    ]
    sp.run(cmd, check=True)
    print(out, out.stat().st_size, flush=True)
