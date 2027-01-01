"""Train an MBM with row-wise fake quantization and within-bar ranking."""

import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

from export import export

from .extract import read_mbm


class Int8Rows(nn.Module):
    def forward(self, w):
        rows = w.detach().flatten(1)
        scales = (rows.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
        q = (torch.round(rows / scales) * scales).reshape_as(w)
        return w + (q - w.detach())


def init():
    model = read_mbm("baseline.mbm").cuda()
    # Frozen running statistics. Multiplying an entire row by the BN gain
    # commutes with symmetric per-row quantization.
    model.dropout = 0.035
    for block in model.blocks:
        block.dropout = 0.035
    model.train()
    for layer in list(model.modules()):
        if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
            layer.eval()
            if isinstance(layer, nn.BatchNorm2d):
                layer.weight.requires_grad_(False)
        elif isinstance(layer, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            parametrize.register_parametrization(layer, "weight", Int8Rows())
    return model


def save(model, path):
    state = {
        name.replace(".parametrizations.weight.original", ".weight"): w.detach().cpu()
        for name, w in model.state_dict().items()
    }
    assert len(state) == len(model.state_dict())
    ckpt = path.with_suffix(".pt")
    torch.save({"config": model.config, "weights": state, "folded": True}, ckpt)
    path.write_bytes(export(ckpt))
    ckpt.unlink()
    assert path.stat().st_size == Path("baseline.mbm").stat().st_size


def read(part):
    x = np.memmap(f"train{part}.u8", dtype="u1", mode="c").reshape(-1, 1500, 128)
    z = np.load(f"train{part}.npz")
    teacher = np.load(f"target{part}.npy")
    y = z["labels"]
    assert teacher.shape == y.shape == (len(x), 1500, 2)
    assert np.isfinite(teacher).all() and (y[:, :, 1] <= y[:, :, 0]).all()
    return x, y, z["limits"], teacher, z["ds"]


def data(parts):
    *arrays, ds = [np.concatenate(group) for group in zip(*(read(part) for part in parts))]
    counts = Counter(ds)
    # Sublinear sampling by collection keeps rare rhythms in the stream.
    p = np.asarray([counts[k] ** (-0.42) for k in ds])
    print(
        "windows",
        len(ds),
        "probabilities",
        {str(k): round(v**0.58 / p.sum(), 4) for k, v in counts.items()},
        flush=True,
    )
    return [torch.as_tensor(a, device="cuda") for a in arrays], p / p.sum()


def augment(x, y, limits, teacher):
    n = len(x)
    t = torch.arange(1500, device=x.device)[None, :]
    f = torch.arange(128, device=x.device)[None, :]

    def rand():
        return torch.rand(n, 1, device=x.device)

    speed = torch.where(rand() < 0.55, 1 + 0.24 * (rand() - 0.5), 1.0)
    # Center each time stretch on a random point. Don't wrap the recording.
    center = rand() * 1499
    offset = center * (1 - speed) + torch.round(rand() * 14 - 7)
    src = t * speed + offset
    left = src.floor().long().clamp(0, 1499)
    right = (left + 1).clamp_max(1499)

    def warp(a):
        l = a.gather(1, left[:, :, None].expand(-1, -1, a.size(2)))
        r = a.gather(1, right[:, :, None].expand(-1, -1, a.size(2)))
        return torch.lerp(l, r, (src - src.floor())[:, :, None])

    low, high, first, last, bars = limits.split(1, 1)
    valid = (src >= low) & (src < high)
    labelled = valid & (src >= first) & (src < last)
    mask = torch.stack([labelled, labelled & (bars > 0)], 2).float()
    # Map each label exactly once even when resampling skips a frame.
    dest = ((t - offset) / speed).round().long()
    mapped = torch.zeros_like(y).scatter_reduce_(
        1, dest.clamp(0, 1499)[:, :, None].expand_as(y), y * ((dest >= 0) & (dest < 1500))[:, :, None], "amax"
    )
    target = warp(teacher.sigmoid())
    x = warp(x.float() / 25.5)
    gain = (rand() - 0.55) * 1.1 + (rand() - 0.5) * (f - 64) / 75.0
    x = torch.where(x > 0.05, (x + gain[:, None]).clamp_min(0.0), x)
    start = (rand() * 120).floor()
    width = torch.where(rand() < 0.35, 6 + rand() * 15, 0.0)
    blank = (f >= start) & (f < start + width)
    time = (rand() * 1420).floor()
    mute = (t >= time) & (t < time + rand() * 65 * (rand() < 0.25))
    x = x.masked_fill((~valid | mute)[:, :, None] | blank[:, None, :], 0.0)
    return x, mapped.float() * mask, mask, target, valid.float()[:, :, None]


def spread(x, r):
    return F.max_pool1d(x.transpose(1, 2), 1 + 2 * r, 1, r).transpose(1, 2)


def bar_loss(peaks, y):
    # At annotated beats, ask which beat starts this bar. Grouping by the
    # next annotated downbeat handles changes in meter without assuming 4/4.
    beat, bar = y.unbind(-1)
    groups = bar.long().cumsum(1)
    valid = (groups > 0) & (beat > 0)
    logits = (peaks[:, :, 1] * 0.5).clamp(-12.0, 12.0)
    sums = torch.zeros_like(logits).scatter_add_(1, groups, logits.exp() * valid)
    relative = sums.gather(1, groups).clamp_min(1e-12).log() - logits
    return (relative * bar).sum() / bar.sum().clamp_min(1)


def losses(out, y, mask, soft, known, weights):
    peaks = spread(out, 3)
    judged = (y + 1 - spread(y, 6)).clamp(0, 1) * mask
    hard = F.binary_cross_entropy_with_logits(peaks, y, weight=judged, pos_weight=weights, reduction="none")
    hard = hard.sum((0, 1)) / mask.sum((0, 1)).clamp_min(1)
    targets = F.binary_cross_entropy_with_logits(
        out, soft, weight=known * (1 + 2 * weights * soft), reduction="none"
    )
    targets = targets.sum((0, 1)) / known.sum().clamp_min(1)
    phase = bar_loss(peaks, y)
    return hard.sum() + targets.sum() + 0.12 * phase, phase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2401)
    parser.add_argument("--parts", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    print(args, torch.__version__, torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = init()
    arrays, p = data(args.parts)
    weights = torch.tensor([9.5, 39.5], device="cuda")
    opt = torch.optim.AdamW(model.parameters(), fused=True, weight_decay=0.002)
    steps = args.steps
    samples = rng.choice(len(p), size=(steps, args.batch), p=p)
    batches = torch.as_tensor(samples, device="cuda").unbind()
    started = time.monotonic()
    history = []
    for step, ids in enumerate(batches, 1):
        rate = 5e-5 * (0.05 + 0.95 * (1 + math.cos(math.pi * step / steps)) / 2) * min(1, step / 180)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        x, y, mask, soft, known = augment(*(a.index_select(0, ids).float() for a in arrays))
        with torch.autocast("cuda", torch.bfloat16):
            out = model(x)
        loss, phase = losses(out.float(), y, mask, soft, known, weights)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(torch.stack([loss.detach(), phase.detach()]))
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                "step",
                step,
                "sec",
                round(time.monotonic() - started, 1),
                "loss,rank",
                torch.stack(history).mean(0).cpu().numpy().round(5),
                flush=True,
            )
            history.clear()
        if step in {steps // 3, 2 * steps // 3, steps}:
            save(model, Path(f"qat-{step}.mbm"))


if __name__ == "__main__":
    main()
