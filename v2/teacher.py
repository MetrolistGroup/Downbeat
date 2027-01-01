"""Generate clean targets on training windows only, once on the L4."""

import hashlib
import inspect
import time
from pathlib import Path

import numpy as np
import torch
from beat_this.model.beat_tracker import BeatThis

CHECKPOINT = "single_final0.ckpt"
DIGEST = "38b96e499575734e71f66fa27538ecc5a24f057bdd67e5228b4efff219ac95dc"


def teacher():
    assert hashlib.sha256(Path(CHECKPOINT).read_bytes()).hexdigest() == DIGEST
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    params = inspect.signature(BeatThis).parameters
    model = BeatThis(**{k: v for k, v in ck["hyper_parameters"].items() if k in params})
    model.load_state_dict({k.removeprefix("model."): v for k, v in ck["state_dict"].items()})
    return model.eval().cuda()


@torch.inference_mode()
def predict(net, x):
    # FP16 represents every rotary position through frame 1499.
    with torch.autocast("cuda", torch.float16):
        ans = net(x.float() / 25.5)
    return torch.stack([ans["beat"], ans["downbeat"]], -1).float()


def distill(net, index, batch=6):
    source = np.memmap(f"train{index}.u8", dtype="u1", mode="c").reshape(-1, 1500, 128)
    t0 = time.monotonic()
    out = []
    for j in range(0, len(source), batch):
        out.append(predict(net, torch.as_tensor(source[j : j + batch], device="cuda")).cpu().numpy())
        if j % (batch * 50) == 0:
            print("teacher", index, j, len(source), round(time.monotonic() - t0, 1), flush=True)
    logits = np.concatenate(out).astype("f2")
    assert np.isfinite(logits).all() and logits.shape == (len(source), 1500, 2)
    np.save(f"target{index}.npy", logits)
    print("teacher complete", index, len(source), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    import sys

    net = teacher()
    for shard in sys.argv[1:]:
        distill(net, int(shard))
