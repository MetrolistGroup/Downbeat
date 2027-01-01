"""Pack only approved training excerpts. Holdouts stay on the local host."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .split import ALL, load


def positions(r, rng):
    # Keep both real boundaries and one uniformly located interior excerpt.
    n = r["n"]
    if n <= 2000:
        yield -6 if n <= 1488 else int(rng.integers(-6, n - 1493))
        return
    yield -6
    yield n - 1494
    if n >= 4500:
        yield int(rng.integers(744, n - 2243))


def pack(rows, part):
    features = Path(f"train{part}.u8")
    ix = Path(f"train{part}.npz")
    labels = []
    sources = []
    limits = []
    with features.open("wb") as out:
        for i, s, r in rows:
            assert r["part"] == "train" and r["ds"] != "gtzan"
            x = np.zeros((1500, 128), "u1")
            lo, hi = max(0, s), min(s + 1500, r["n"])
            x[lo - s : hi - s] = r["x"][lo:hi]
            out.write(x.tobytes())
            t = np.rint(r["t"]).astype(int) - s
            valid = (t >= 6) & (t < 1494)
            y = np.zeros((1500, 2), "u1")
            y[t[valid], 0] = 1
            y[t[valid & (r["num"] == 1)], 1] = 1
            labels.append(y)
            sources.append(r["ds"])
            limits.append(
                (
                    max(lo - s, 6),
                    min(hi - s, 1494),
                    int(t[0] - 25),
                    int(t[-1] + 25),
                    int((r["num"] == 1).any()),
                )
            )
    np.savez_compressed(ix, labels=np.stack(labels), limits=limits, ds=sources)
    assert features.stat().st_size == len(rows) * 1500 * 128
    print(part, len(rows), features.stat().st_size, Counter(sources))


def main():
    registry = load(ALL)
    ids = json.loads(Path("split.json").read_text())["train"]
    rng = np.random.default_rng(34927)
    rows = [(i, s, registry[i]) for i in ids for s in positions(registry[i], rng)]
    rng.shuffle(rows)
    idx = (len(rows) + 2) // 3
    for part in range(3):
        pack(rows[part * idx : (part + 1) * idx], part)
    Path("windows.json").write_text(json.dumps([(i, s) for i, s, r in rows]) + "\n")
    with Path("payload.sha256").open("w") as f:
        for path in sorted(Path(".").glob("train[0-2].*")):
            with path.open("rb") as stream:
                print(hashlib.file_digest(stream, "sha256").hexdigest(), path, file=f)


if __name__ == "__main__":
    main()
