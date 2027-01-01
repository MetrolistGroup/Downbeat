"""Private offline vocal-share targets using the Open-Unmix HQ vocal mask. No waveform reconstruction."""

import hashlib
import os
import subprocess
import tarfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

os.umask(0o077)
torch.set_num_threads(2)
with open("vocals-b62c91ce.pth", "rb") as weights:
    if (
        hashlib.file_digest(weights, "sha256").hexdigest()
        != "b62c91cedbc7a066f1778ead5b5cecb377aa3a46a31af1cce7c5c8769339d083"
    ):
        raise ValueError("Unexpected Open-Unmix checkpoint")
state = torch.load("vocals-b62c91ce.pth", weights_only=True, map_location="cuda")
lstm = torch.nn.LSTM(512, 256, 3, bidirectional=True).cuda().eval()
lstm.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("lstm.")})
slope = np.log(6.4) / 27
mel = np.linspace(0.45, 15 + np.log(11.0) / slope, 130)
edges = np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * slope))
p = (np.arange(513)[:, None] * 22050 / 1024 - edges[:-1]) / np.diff(edges)
bank = torch.tensor(np.maximum(0, np.minimum(p[:, :-1], 1 - p[:, 1:])), dtype=torch.float32, device="cuda")
window = torch.hann_window(1024, device="cuda")


def layer(x, i):
    a = F.linear(x, state[f"fc{i}.weight"])
    return F.batch_norm(
        a, *[state[f"bn{i}.{key}"] for key in ["running_mean", "running_var", "weight", "bias"]]
    )


@torch.inference_mode()
def measure(raw):
    pcm = torch.from_numpy(raw.copy()).cuda().view(-1, 2).T.contiguous()
    n = pcm.shape[1]
    result = []
    for start in range(0, n, 44100 * 60):
        left = max(0, start - 44100 * 3)
        clip = pcm[:, left : start + 44100 * 63]
        if clip.size(1) <= 2048:
            continue
        mag = (
            torch.stft(clip, 4096, 1024, window=state["stft.window"], return_complex=True)
            .abs()
            .permute(2, 0, 1)
        )
        x = (mag[:, :, :1487] + state["input_mean"]) * state["input_scale"]
        x = layer(x.flatten(1), 1).tanh()
        z = lstm(x.unsqueeze(1))[0].squeeze(1)
        x = layer(torch.cat((x, z), 1), 2).relu()
        masks = (layer(x, 3).reshape(-1, 2, 2049) * state["output_scale"] + state["output_mean"]).clamp(0, 1)
        y = masks[:, :, 19:372].mean((1, 2))
        times = torch.arange(start, min(start + 44100 * 60, n), 882, device="cuda")
        u = (times - left) / 1024
        idx = u.long().clamp_max(len(y) - 1)
        frame = torch.lerp(y[idx], y[(idx + 1).clamp_max(len(y) - 1)], u - idx)
        result.append(frame)
    y = torch.cat(result)
    # Downsample the mono channel using a windowed low-pass kernel.
    a = torch.arange(-32, 33, device="cuda") / 2
    taps = torch.sinc(a) * torch.hann_window(65, periodic=False, device="cuda")
    mono = F.conv1d(
        pcm.mean(0).view(1, 1, -1), (taps / taps.sum()).view(1, 1, -1), stride=2, padding=32
    ).flatten()
    s = torch.stft(mono, 1024, 441, window=window, normalized=True, return_complex=True)
    spec = torch.log1p(1000 * (s.T.abs() @ bank))[: len(y)]
    assert spec.size(0) == len(y) and torch.isfinite(y).all() and torch.isfinite(spec).all()
    return torch.cat((spec * 25.5, y[:, None] * 255), dim=1).round().clamp(0, 255).byte().cpu().numpy()


def decode(raw):
    p = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-t",
            "600",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if p.returncode or p.stderr:
        return
    audio = np.frombuffer(p.stdout, "<f4")
    if 65 * 88200 <= len(audio) < 600 * 88200:
        return audio


def tracks():
    with tarfile.open("private/cache.tar") as tar, ThreadPoolExecutor(3) as pool:
        q = deque()
        for f in tar:
            if not f.isfile() or not f.name.endswith(".webm") or f.size > 40_000_000:
                continue
            q.append(pool.submit(decode, tar.extractfile(f).read()))
            if len(q) == 5:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


if __name__ == "__main__":
    t = time.monotonic()
    with open("private/features.u8", "wb") as out, open("private/lengths", "w") as lengths:
        n = 0
        for audio in tracks():
            if audio is None:
                continue
            a = measure(audio)
            a.tofile(out)
            print(len(a), file=lengths, flush=True)
            n += 1
            if n == 1 or n % 25 == 0:
                print(
                    n,
                    "tracks",
                    round(time.monotonic() - t, 1),
                    "s",
                    np.percentile(a[:, -1], [5, 50, 95]),
                    flush=True,
                )
        print(n, round(time.monotonic() - t, 1), flush=True)
