"""Small temporal detector for the existing 50 Hz BeatWeave mel frontend."""

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DILATIONS = (1, 2, 4, 8, 1, 2, 4, 8)


class Voice(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 12, (3, 7), stride=(1, 3), padding=(1, 1)), nn.BatchNorm2d(12)
        )
        self.second = nn.Sequential(
            nn.Conv2d(12, 24, (3, 5), stride=(1, 3), padding=(1, 1)), nn.BatchNorm2d(24)
        )
        self.stem = nn.Sequential(nn.Conv1d(24 * 14, width, 1), nn.BatchNorm1d(width))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.BatchNorm1d(width))
            for d in DILATIONS
        )
        self.head = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        x = F.relu(self.first(x[:, None]))
        x = F.max_pool2d(x, (5, 1))
        x = F.relu(self.second(x))
        x = x.permute(0, 1, 3, 2).flatten(1, 2)
        h = F.relu(self.stem(x))
        for layer in self.blocks:
            residual = layer(F.dropout(h, 0.24, self.training))
            h = F.relu(h + residual)
        return self.head(h).squeeze(1)


@torch.no_grad()
def export(net, path):
    import copy

    new = copy.deepcopy(net).eval()
    blob = bytearray(struct.pack("<4sii", b"MVV1", new.stem[0].out_channels, len(new.blocks)))

    def put(layer):
        w = layer.weight.flatten(1)
        s = w.abs().amax(1).clamp_min(1e-10) / 127
        q = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
        blob.extend(s.cpu().numpy().astype("<f4").tobytes())
        blob.extend(layer.bias.cpu().numpy().astype("<f4").tobytes())
        blob.extend(q.cpu().numpy().tobytes())
        w.copy_(q * s[:, None])

    for seq in [new.first, new.second, new.stem, *new.blocks]:
        seq[0] = nn.utils.fuse_conv_bn_eval(seq[0], seq[1])
        seq[1] = nn.Identity()
        put(seq[0])
    put(new.head)
    Path(path).write_bytes(blob)
    return new


def load_private():
    lengths = np.loadtxt("private/lengths", dtype="i8")
    if lengths.size <= 48:
        raise ValueError("Need more than 48 usable tracks for the training split")
    data = np.memmap("private/features.u8", dtype="u1", mode="r").reshape(-1, 129)
    assert sum(lengths) == len(data)
    ids = np.random.default_rng(1083).permutation(len(lengths))
    views = np.split(data, np.cumsum(lengths)[:-1])
    return [[views[i] for i in idx] for idx in (ids[48:], ids[:24], ids[24:48])]


def packed(rows):
    a = torch.tensor(np.concatenate(rows), device="cuda")
    start = torch.tensor(np.r_[0, np.cumsum([len(x) for x in rows])[:-1]], device="cuda")
    count = torch.tensor([len(x) for x in rows], device="cuda")
    return a, start, count


def sample(data, b=48, n=600):
    a, start, count = data
    i = torch.randint(len(count), (b,), device="cuda")
    offsets = (torch.rand(b, device="cuda") * (count[i] - n)).long() + start[i]
    z = a[offsets[:, None] + torch.arange(n, device="cuda")[None]]
    x = z[:, :, :128].float() / 25.5
    y = z[:, :, 128].reshape(b, -1, 5).float().mean(-1) / 255
    return x, y


def augment(x):
    dev = x.device
    b = len(x)
    slope = torch.arange(128, device=dev)[None, None] / 64 - 1
    gain = torch.rand(b, 1, 1, device=dev) * 1.6 - 0.8
    tilt = torch.rand(b, 1, 1, device=dev) * 1.8 - 0.9
    x = torch.log1p(torch.expm1(x) * torch.exp(gain + tilt * slope))
    # Small pitch changes and masked bands.
    f = torch.arange(128, device=dev)[None, :]
    j = f + torch.randint(-2, 3, (b, 1), device=dev)
    x = x.gather(2, j.clamp(0, 127)[:, None].expand_as(x))
    # Keep the original training run's random draw sequence.
    torch.randint(0, 128, (b, 1), device=dev)
    return x


@torch.no_grad()
def predictions(model, x):
    n = len(x)
    x = np.pad(x, ((0, (-n) % 1500), (0, 0)))
    z = torch.tensor(x, device="cuda").view(-1, 1500, 128).float() / 25.5
    return model(z).sigmoid().reshape(-1).repeat_interleave(5)[:n].cpu().numpy()


@torch.no_grad()
def score(net, rows):
    return np.mean([np.mean(abs(predictions(net, row[:, :128]) - row[:, -1] / 255)) for row in rows])


if __name__ == "__main__":
    import copy
    import sys
    import time

    steps = int(sys.argv[1])
    name = sys.argv[2]
    torch.manual_seed(9184)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    train, dev, test = load_private()
    data = packed(train)
    net = Voice().cuda()
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.05, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, total_steps=steps, pct_start=0.1)
    best = 1
    print(len(train), len(dev), len(test), "params", sum(p.numel() for p in net.parameters()), flush=True)
    t = time.monotonic()
    for step in range(1, steps + 1):
        x, y = sample(data, b=48, n=600)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = net(augment(x))
        logits = logits.float()
        loss = F.binary_cross_entropy_with_logits(logits, y) + 0.35 * F.smooth_l1_loss(
            logits.sigmoid(), y, beta=0.1
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), max(0.03, 1 / step))
            for a, b in zip(avg.buffers(), net.buffers()):
                a.copy_(b)
        if step % 300 == 0 or step == steps:
            student = export(avg, "trial.mbm")
            mae = score(student, dev)
            print(step, round(time.monotonic() - t, 1), round(loss.item(), 5), round(mae, 5), flush=True)
            if mae < best:
                best = mae
                torch.save(avg.state_dict(), name + ".pt")
                Path(name + ".mbm").write_bytes(Path("trial.mbm").read_bytes())
