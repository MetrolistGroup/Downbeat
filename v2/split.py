"""Audit repeated feature excerpts before extracting any training windows."""

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

DEV = ["ballroom", "jaah", "hainsworth", "guitarset", "groove_midi", "filosax", "rwc", "harmonix"]
HOLD = ["hjdb", "candombe", "tapcorrect", "beatles", "gtzan"]
OTHER = ["smc", "simac"]

ALL = DEV + HOLD + OTHER


def key(r):
    return r["ds"] + "/" + r["id"]


def load(names):
    registry = {}
    manifest = {
        s.split()[1]: s.split()[0] for s in Path(__file__).with_name("data.sha256").read_text().splitlines()
    }
    with zipfile.ZipFile("ann.zip") as archive:
        for ds in names:
            by_id = {}
            if ds != "gtzan":
                split = archive.read(f"beat_this_annotations-1.0/{ds}/single.split")
                by_id = dict(k.split("\t") for k in split.decode().splitlines())
            path = Path(ds + ".0.u8")
            index = path.with_suffix(".json")
            for f in (index, path):
                with f.open("rb") as src:
                    assert hashlib.file_digest(src, "sha256").hexdigest() == manifest[f.name]
            x = np.memmap(path, mode="r", dtype="u1").reshape(-1, 128)
            pos = 0
            for r in json.loads(index.read_text()):
                assert r["part"] == ("test" if ds == "gtzan" else by_id[r["id"]])
                assert pos == r["pos"] and r["variant"] == ""
                r["x"] = x[pos : pos + r["n"]]
                pos += r["n"]
                r.update(ds=ds, t=np.array(r["t"]), num=np.array(r["num"]))
                assert key(r) not in registry
                registry[key(r)] = r
            assert pos == len(x)
    return registry


def signatures(x):
    # Compare changing band energy in 3.2-second excerpts, every 100 ms.
    n = len(x) // 5
    x = x[: n * 5].reshape(n, 5, 16, 8).mean((1, 3), dtype="f")
    windows = np.lib.stride_tricks.sliding_window_view(x, 32, axis=0)
    y = windows.reshape(len(windows), 16, 8, 4).mean(-1)
    y -= y.mean(2, keepdims=True)
    y -= y.mean(1, keepdims=True)
    y = y.reshape(len(y), 128)
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-6)


def verify(a, b, offset, center):
    # Verify the best lag on up to eight seconds of the original 128 channels.
    best = 0
    for lag in range(offset - 4, offset + 5):
        lo, hi = max(0, -lag, center - 200), min(len(a), len(b) - lag, center + 200)
        if hi - lo < 150:
            continue

        def normalized(z):
            z = z.astype("f")
            z -= z.mean(0)
            z -= z.mean(1, keepdims=True)
            return z / max(np.linalg.norm(z), 1e-6)

        best = max(best, float((normalized(a[lo:hi]) * normalized(b[lo + lag : hi + lag])).sum()))
    return best


def audit(registry):
    rows = list(registry.values())
    sig = []
    owners = []
    queries = []
    for i, r in enumerate(rows):
        if r["n"] < 160:
            continue
        s = signatures(r["x"])
        if r["part"] != "train":
            queries.extend((i, j, s[j]) for j in range(0, len(s), 40))
        sig.append(s)
        owners.append(np.full(len(s), i, "i"))
    print("queries", len(queries), "reference patches", sum(map(len, sig)), flush=True)
    pool = torch.as_tensor(np.concatenate(sig), device="cuda", dtype=torch.float16)
    owners = np.concatenate(owners)
    starts = np.searchsorted(owners, np.arange(len(rows)))
    query = torch.as_tensor(np.stack([v for i, j, v in queries]), device="cuda", dtype=torch.float16)
    candidates = {}
    for start in range(0, len(query), 128):
        scores = query[start : start + 128] @ pool.T
        idx = scores.topk(16, sorted=True).indices.cpu().numpy()
        values = scores.gather(1, torch.as_tensor(idx, device="cuda")).cpu().numpy()
        for (i, j, _), matches, vals in zip(queries[start : start + 128], idx, values):
            for m, score in zip(matches, vals):
                k = int(owners[m])
                if i == k:
                    continue
                if score < 0.815:
                    break
                pair = (i, k)
                if pair not in candidates or score > candidates[pair][0]:
                    candidates[pair] = (float(score), int(m - starts[k] - j) * 5, j * 5 + 80)
    print("pairs for verification", len(candidates), flush=True)
    hits = []
    for (i, k), (approx, offset, center) in candidates.items():
        a, b = rows[i], rows[k]
        corr = verify(a["x"], b["x"], offset, center)
        if corr >= 0.47:
            hits.append((key(a), key(b), round(corr, 4), offset, round(approx, 4)))
    hits.sort()
    Path("overlaps.json").write_text(json.dumps(hits, indent=1) + "\n")
    print("matching pairs", len(hits), Counter((registry[a]["ds"], registry[b]["ds"]) for a, b, *_ in hits))
    return hits


def group(r):
    if r["ds"] == "gtzan":
        return "test"
    if r["part"] == "train":
        return "train"
    return "dev" if r["ds"] in DEV else "secondary"


def separate(registry, hits):
    banned = set()
    related = {}
    # Keep one representative of each detected within-test repeat and quarantine
    # both sides of any possible cross-dataset match with held-out material.
    for a, b, *_ in hits:
        if group(registry[a]) == group(registry[b]) and a.split("/")[0] == b.split("/")[0]:
            related.setdefault(a, set()).add(b)
            related.setdefault(b, set()).add(a)
        else:
            banned.update((a, b))
    while related:
        group_ids = set()
        todo = [next(iter(related))]
        while todo:
            i = todo.pop()
            if i in group_ids:
                continue
            group_ids.add(i)
            todo.extend(related.pop(i))
        if not banned.intersection(group_ids):
            group_ids.remove(min(group_ids))
        banned.update(group_ids)
    result = {
        k: [i for i, r in registry.items() if group(r) == k and i not in banned]
        for k in ("train", "dev", "test", "secondary")
    }
    result["excluded"] = sorted(banned)
    entries = [i for ids in result.values() for i in ids]
    assert len(entries) == len(set(entries)) == len(registry)
    assert all(registry[i]["part"] == "train" and registry[i]["ds"] != "gtzan" for i in result["train"])
    assert all(registry[i]["part"] != "train" for k in ["dev", "test", "secondary"] for i in result[k])
    assert all(a in banned or b in banned for a, b, *_ in hits)
    for k, ids in result.items():
        print(k, len(ids), Counter(i.split("/")[0] for i in ids))
    Path("split.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    registry = load(ALL)
    separate(registry, audit(registry))
