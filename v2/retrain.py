"""Supervised, shift-tolerant updates of the deployed beat network. Export MBM at every validation."""

import argparse
import copy
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from export import export

from .batch import augment, batch, sampling
from .evaluate import evaluate, summarize
from .extract import read_mbm
from .validate_data import get_data


def spread(x, r):
    return F.max_pool1d(x.transpose(1, 2), 1 + 2 * r, 1, r).transpose(1, 2)


def objectives(out, aux, y, mask, phase, ref, weight, shifts=None):
    local = spread(out, 3)
    judge = (y + 1 - spread(y, 6)).clamp(0, 1) * mask
    hard = F.binary_cross_entropy_with_logits(local, y, weight=judge, pos_weight=weight, reduction="none")
    loss = hard.sum((0, 1)) / mask.sum((0, 1)).clamp_min(1)
    # Anchor to the shipped model on clean inputs, with timing tolerance for distorted inputs.
    known = (mask[:, :, 0:1] > 0).float()
    smooth = spread(ref, 2).sigmoid()
    if shifts is not None:
        index = torch.arange(out.size(1), device=out.device)[None, :] - shifts[:, None]
        known = known * ((index >= 6) & (index < 1494))[:, :, None]
        smooth = smooth.gather(1, index.clamp(0, 1499)[:, :, None].expand_as(smooth))
    student = spread(out, 2)
    soft = F.binary_cross_entropy_with_logits(
        student, smooth, weight=known * (1 + smooth * weight * 0.35), reduction="none"
    )
    penalty = soft.sum((0, 1)) / known.sum().clamp_min(1)
    # The auxiliary bar-position head is used only in training.
    pos = F.cross_entropy(aux.flatten(0, 1), phase.flatten(), ignore_index=-100, reduction="sum")
    pos = pos / (phase != -100).sum().clamp_min(1)
    return loss, penalty, pos


def batches(tracks, start, end, size, seed, cross):
    dist = sampling(tracks)
    with ThreadPoolExecutor(3) as pool:
        q = deque()
        for step in range(start, end):
            q.append(pool.submit(batch, tracks, dist, seed + step, size, cross))
            if len(q) == 5:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


def save(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--run", required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--every", type=int, default=750)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--phase", type=float, default=0.05)
    parser.add_argument("--anchor", type=float, default=0.20)
    parser.add_argument("--initial", default="baseline.mbm")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    run = Path(args.run)
    run.mkdir(exist_ok=True)
    print(torch.__version__, torch.cuda.get_device_name(), args, flush=True)
    train, val = get_data(args.sets, range(11))
    print(len(train), "songs", sum(map(len, train)), "versions", len(val), "validation", flush=True)
    assert train and val and all(v[0]["part"] == "train" for v in train)
    model = read_mbm(args.initial).cuda()
    ref = read_mbm("baseline.mbm").cuda().eval().requires_grad_(False)
    model.dropout = 0.035
    for block in model.blocks:
        block.dropout = 0.035
    model.train()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.eval()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    head = nn.Linear(160, 8).cuda()
    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [{"params": params, "weight_decay": 0.002}, {"params": head.parameters(), "weight_decay": 0.01}],
        fused=True,
    )
    weights = torch.tensor([10.0, 40.0], device="cuda")
    start = 0
    checkpoint = run / "latest.pt"
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for k, m in [("student", model), ("average", ema), ("head", head), ("optimizer", opt)]:
            m.load_state_dict(saved[k])
        start = saved["step"]
        torch.cuda.set_rng_state(saved["rng"])
    elif checkpoint.exists():
        raise FileExistsError(checkpoint)

    def score(net, step):
        results = evaluate(net, val)
        np.save(run / f"{step}.npy", results)
        overall, each = summarize(val, results)
        print("score", step, overall.round(3), {k: v.round(2).tolist() for k, v in each.items()}, flush=True)

    if start == 0:
        score(ref, 0)
    t0 = time.monotonic()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    for step, items in enumerate(
        batches(train, start, args.steps, args.size, args.seed, args.cross), start + 1
    ):
        x, y, mask, phase, *extra = [a.cuda(non_blocking=True) for a in items]
        x = x.float() / 25.5
        context, shifts = (extra[0].float() / 25.5, extra[1]) if args.cross else (x, None)
        rate = (
            args.lr
            * (0.1 + 0.9 * (1 + math.cos(math.pi * step / args.steps)) / 2)
            * min(1, step / min(250, args.steps * 0.08))
        )
        opt.param_groups[0]["lr"] = rate
        opt.param_groups[1]["lr"] = rate * 30
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype):
            with torch.no_grad():
                target = ref(context)
            out, aux = model(augment(x), head)
        hard, soft, pos = objectives(
            out.float(), aux.float(), y, mask, phase, target.float(), weights, shifts
        )
        loss = hard[0] + hard[1] * 1.3 + args.anchor * (soft[0] * 2 + soft[1]) + args.phase * pos
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), params, max(1 / (step + 1), 0.01))
        if step == 1 or step % 100 == 0:
            print(
                "step",
                step,
                "sec",
                round(time.monotonic() - t0, 1),
                "loss",
                round(loss.item(), 5),
                "phase",
                round(pos.item(), 4),
                flush=True,
            )
        if step % args.every == 0 or step == args.steps:
            save(
                checkpoint,
                {
                    "student": model.state_dict(),
                    "average": ema.state_dict(),
                    "head": head.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "rng": torch.cuda.get_rng_state(),
                },
            )
            path = run / f"{step}.mbm"
            save(run / "average.pt", {"config": ema.config, "weights": ema.state_dict(), "folded": True})
            path.write_bytes(export(run / "average.pt"))
            score(read_mbm(path).cuda(), step)


if __name__ == "__main__":
    main()
