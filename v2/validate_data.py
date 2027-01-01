import json
import os
import sys

import numpy as np

ALLOWED = {
    "ballroom": [0, 2, 3, 4],
    "jaah": [0, 2, 3, 4],
    "hainsworth": [0, 2, 3, 4],
    "guitarset": [0, 2, 3, 4],
    "groove_midi": [0],
    "filosax": [0],
    "rwc": [0, 1, 2],
    "harmonix": [0],
    "gtzan": [0],
    "hjdb": [0],
    "candombe": [0],
    "tapcorrect": [0],
    "beatles": [0],
    "smc": [0],
    "simac": [0],
}


def get_data(names, variants):
    train = {}
    val = []
    for name in names:
        for i in variants:
            if i not in ALLOWED[name]:
                continue
            path = f"{name}.{i}.u8"
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            x = np.memmap(path, dtype="u1", mode="r").reshape(-1, 128)
            with open(f"{name}.{i}.json") as source:
                entries = json.load(source)
            for rec in entries:
                y = rec["pos"]
                rec["x"] = x[y : y + rec["n"]]
                assert len(rec["x"]) == rec["n"]
                rec["t"] = np.asarray(rec["t"])
                rec["num"] = np.asarray(rec["num"])
                rec["ds"] = name
                if rec["part"] == "train":
                    train.setdefault((name, rec["id"]), []).append(rec)
                elif not i:
                    val.append(rec)
    assert not {(r["ds"], r["id"]) for r in val}.intersection(train)
    return list(train.values()), val


if __name__ == "__main__":
    train, val = get_data(sys.argv[1:], range(11))
    print(len(train), "training tracks", len(val), "validation tracks")
