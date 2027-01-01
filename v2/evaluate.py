"""BeatWeave window placement, peak rules and reference timing in 50 Hz frames."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .extract import observations, read_mbm
from .validate_data import get_data


def f1(truth, found):
    if not len(truth):
        return np.nan
    i = j = hit = 0
    while i < len(truth) and j < len(found):
        dt = truth[i] - found[j]
        if abs(dt) <= 3.50000001:
            hit += 1
            i += 1
            j += 1
        elif dt < 0:
            i += 1
        else:
            j += 1
    return 200 * hit / (len(truth) + len(found))


def stats(z, row):
    scores = []
    obs = observations(z)
    beats = obs[:, 0]
    bars = beats[obs[:, 3] > 0]
    truth = row["t"]
    refs = truth[row["num"] == 1]
    trim = lambda t: t[t >= 250]
    scores.append(f1(trim(truth), trim(beats)))
    scores.append(f1(trim(refs), trim(bars)))
    scores.append(
        100.0 * (len(beats) > 2 and abs(np.median(np.diff(truth)) / np.median(np.diff(beats)) - 1) < 0.04)
    )
    return scores


def blocks(row):
    x = row["x"]
    n = len(x)
    starts = list(range(-6, n - 6, 1488))
    if n > 1488:
        starts[-1] = n - 1494
    for start in starts:
        chunk = np.zeros((1500, 128), np.uint8)
        a, b = max(0, start), min(start + 1500, n)
        chunk[a - start : b - start] = x[a:b]
        yield start, chunk


@torch.inference_mode()
def evaluate(net, val):
    windows = []
    keys = []
    logits = defaultdict(list)

    def flush():
        if not windows:
            return
        y = net(torch.as_tensor(np.stack(windows), device="cuda").float() / 25.5).cpu().numpy()
        assert np.isfinite(y).all()
        for (i, s), z in zip(keys, y):
            logits[i].append((s, z))
        windows.clear()
        keys.clear()

    for i, r in enumerate(val):
        for start, x in blocks(r):
            windows.append(x)
            keys.append((i, start))
            if len(keys) == 32:
                flush()
    flush()
    result = []
    for i, r in enumerate(val):
        n = r["n"]
        parts = []
        edge = []
        prev = 0
        for start, y in logits[i]:
            end = min(start + 1494, n)
            parts.append(y[prev - start : end - start])
            prev = end
            if n > 3000 and start in (-6, n - 1494):
                t = r["t"]
                lo, hi = (150, 1450) if start == -6 else (n - 1450, n - 150)
                lo = max(lo, t[0] - 4)
                hi = min(hi, t[-1] + 4)
                trim = lambda a, lo=lo, hi=hi: a[(a >= lo) & (a <= hi)]
                refs = trim(t[r["num"] == 1])
                o = observations(y)
                beats = o[:, 0] + start
                if len(refs) >= 3:
                    edge.append([f1(trim(t), trim(beats)), f1(refs, trim(beats[o[:, 3] > 0]))])
        z = np.concatenate(parts)
        assert len(z) == n
        edge = np.mean(edge, axis=0).tolist() if edge else [np.nan] * 2
        result.append(stats(z, r) + edge)
    return np.array(result)


def summarize(val, results):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_ds = {
            name: np.nanmean(results[[r["ds"] == name for r in val]], axis=0)
            for name in sorted({r["ds"] for r in val})
        }
        balanced = np.nanmean(list(per_ds.values()), axis=0)
        return balanced, per_ds


if __name__ == "__main__":
    import sys

    train, val = get_data(sys.argv[2:], [0])
    model = read_mbm(sys.argv[1]).cuda()
    a = evaluate(model, val)
    print(summarize(val, a))
    np.save(Path(sys.argv[1]).stem + ".scores.npy", a)
