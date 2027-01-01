"""Balanced training crops with aligned beat, downbeat, and bar phase labels."""

import numpy as np
import torch


def collect(rows, rng, cross=False):
    x = np.zeros((len(rows), 1500, 128), "u1")
    context = np.zeros_like(x) if cross else None
    shifts = np.zeros(len(rows), dtype=np.int64)
    y = np.zeros((len(rows), 1500, 2), "f")
    mask = np.zeros_like(y)
    phase = np.full((len(rows), 375), -100, "i8")
    for j, r in enumerate(rows):
        n = r["n"]
        end = n - 1494
        if n <= 1488 or rng.random() < 0.30:
            s = -6 if rng.random() < 0.5 else end
        else:
            s = int(rng.integers(-6, end + 1))
        lo, hi = max(s, 0), min(s + 1500, n)
        x[j, lo - s : hi - s] = r["x"][lo:hi]
        if cross:
            # Give the frozen detector a different real crop, with no wrap-around.
            delta = rng.integers(-300, 301)
            view = max(-6, min(end, s + delta)) if n > 1488 else s
            shifts[j] = view - s
            left, right = max(view, 0), min(view + 1500, n)
            context[j, left - view : right - view] = r["x"][left:right]
        t = np.rint(r["t"]).astype(int) - s
        a = max(lo - s, 6, t[0] - 25)
        b = min(hi - s, 1494, t[-1] + 25)
        if b <= a:
            continue
        pos = r["num"]
        hit = (t >= a) & (t < b)
        y[j, t[hit], 0] = 1
        mask[j, a:b, 0] = 1
        if (pos == 1).any():
            mask[j, a:b, 1] = 1
            y[j, t[hit & (pos == 1)], 1] = 1
            valid = hit & (pos >= 1) & (pos <= 8)
            phase[j, t[valid] // 4] = pos[valid] - 1
    return (x, y, mask, phase, context, shifts) if cross else (x, y, mask, phase)


def sampling(tracks):
    from collections import Counter

    counts = Counter(variants[0]["ds"] for variants in tracks)
    w = np.array([min(12000, v[0]["n"]) ** 0.35 / counts[v[0]["ds"]] ** 0.45 for v in tracks])
    return w / w.sum()


def batch(tracks, p, seed, size, cross=False):
    rng = np.random.default_rng(seed)
    selected = []
    for i in rng.choice(len(tracks), size=size, p=p):
        variants = tracks[i]
        j = 0 if rng.random() < 0.12 else rng.integers(len(variants))
        selected.append(variants[j])
    return [torch.from_numpy(a).pin_memory() for a in collect(selected, rng, cross)]


def augment(x):
    # Apply level shifts in log amplitude. Never turn padding into signal.
    n = x.shape[0]
    dev = x.device
    x = torch.where(x > 0.05, (x + torch.rand(n, 1, 1, device=dev) * 1.1 - 0.6).clamp_min(0), x)
    freqs = torch.arange(128, device=dev)[None, :]
    gap = freqs - torch.randint(0, 125, (n, 1), device=dev)
    x = x.masked_fill(((gap >= 0) & (gap < torch.randint(-25, 20, (n, 1), device=dev)))[:, None, :], 0.0)
    # Shuffle short groups within local spans, preserving the rest of each track.
    t = torch.arange(1500, device=dev).expand(n, -1)
    for _ in range(2):
        chunk = torch.randint(3, 14, (n, 1), device=dev)
        start = torch.randint(0, 1410, (n, 1), device=dev)
        rel = t - start
        order = torch.rand(n, 6, device=dev).argsort(1)
        group = rel // chunk
        use = (rel >= 0) & (group < 6) & (torch.rand(n, 1, device=dev) < 0.5)
        new = start + order.gather(1, group.clamp(0, 5)) * chunk + rel % chunk
        t = torch.where(use, new, t)
    return x.gather(1, t[:, :, None].expand_as(x))
