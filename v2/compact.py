"""Pack fixed features into uint8 memory maps with variant-aligned annotations."""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from .validate_data import ALLOWED


def compact(ds):
    orig = zipfile.ZipFile(ds + ".npz")
    ann = zipfile.ZipFile("ann.zip")
    root = "beat_this_annotations-1.0/" + ds + "/"
    split = (
        {}
        if ds == "gtzan"
        else dict(x.split("\t") for x in ann.read(root + "single.split").decode().splitlines())
    )
    files = set(orig.namelist())
    entries = []

    variants = ["", "_ts-8", "_ts8", "_ps-3", "_ps3"]
    for ix in ALLOWED[ds]:
        v = variants[ix]
        tmp = Path(f"{ds}.{ix}.part")
        with tmp.open("wb") as out:
            for song in sorted(k.split("/")[0] for k in files if k.endswith("/track.npy")):
                if ds != "gtzan" and song not in split:
                    continue
                kind = split.get(song, "test")
                if kind != "train" and ix:
                    continue
                k = song + "/track" + v + ".npy"
                if k not in files:
                    continue
                p = root + "annotations/beats/" + song + ".beats"
                if p not in ann.NameToInfo:
                    continue
                raw = ann.read(p)
                if not raw.strip():
                    continue
                a = np.loadtxt(io.BytesIO(raw), ndmin=2)
                if len(a) < 4:
                    continue
                x = np.load(io.BytesIO(orig.read(k))).astype("f")
                assert x.shape[1] == 128 and np.isfinite(x).all()
                speed = 1 + int(v[3:]) / 100 if v.startswith("_ts") else 1
                t = a[:, 0] * 50 / speed
                num = a[:, 1].astype(int) if a.shape[1] > 1 else np.zeros(len(a), int)
                ok = (t >= 0) & (t < len(x))
                if ok.sum() < 4:
                    continue
                entries.append(
                    {
                        "id": song,
                        "part": kind,
                        "variant": v,
                        "ix": ix,
                        "pos": out.tell() // 128,
                        "n": len(x),
                        "t": t[ok].round(4).tolist(),
                        "num": num[ok].tolist(),
                    }
                )
                out.write(np.rint(x * 25.5).clip(0, 255).astype("u1").tobytes())
        if not tmp.stat().st_size:
            tmp.unlink()
            continue
        tmp.rename(f"{ds}.{ix}.u8")
        Path(f"{ds}.{ix}.json").write_text(
            json.dumps([e for e in entries if e["ix"] == ix], separators=(",", ":"))
        )
        print(ds, ix, len(entries), flush=True)


if __name__ == "__main__":
    compact(sys.argv[1])
