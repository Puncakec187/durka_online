"""Train two small independent CNNs for the rank and the suit of a visible corner."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .corners import CARDS

DIR = Path(__file__).resolve().parent


def read_labels(path):
    return dict(line.split() for line in path.read_text().splitlines())


def splits(path):
    with np.load(path, allow_pickle=False) as ds:
        # Never pass the benchmark labels or pixels to the optimiser or selector.
        fold, key, game = ds["fold"], ds["key"], ds["game"]
        mapping = read_labels(DIR / "games.tsv")
        held = set(read_labels(DIR / "review.tsv"))
        corrections = read_labels(DIR / "corrections.tsv")
        if len(set(key)) != len(key) or not np.isin(fold, [0, 1, 2]).all():
            raise ValueError("Invalid folds or duplicate corner")
        for g in set(game):
            assignments = np.unique(fold[game == g])
            if (
                len(assignments) != 1
                or int(mapping.get(g, assignments[0])) != assignments[0]
            ):
                raise ValueError("Invalid game split")
        if held.intersection(key[fold != 0]) or held.intersection(corrections):
            raise ValueError("Reserved corner")
        labels = np.array([corrections.get(k, c) for k, c in zip(key, ds["y"])])
        data = ds["X"]

        def get(f):
            m = (fold == f) & np.isin(labels, CARDS)
            if set(labels[m]) != set(CARDS):
                raise ValueError("Expected 36 classes in each development split")
            return data[m], np.array(
                [CARDS.index(c) for c in labels[m]], dtype=np.int64
            )

        return get(2), get(1)


def head(ch, height, classes):
    layers = []
    for nxt in [12, 24, 40]:
        layers.extend(
            [
                nn.Conv2d(ch, nxt, 3, padding=1, bias=False),
                nn.BatchNorm2d(nxt),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
        ch = nxt
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(40 * 4 * (height // 8), 64),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(64, classes),
    )


class Net(nn.Module):
    def __init__(self, wide=False):
        super().__init__()
        self.rank = head(1, 48, 9)
        self.start = 32 if wide else 40
        self.suit = head(2, 72 - self.start, 4)

    def forward(self, x):
        # Rank evidence is independent of ink colour. Retain the colour for suits.
        mono = torch.amax(x[:, :, :48, :], dim=1, keepdim=True)
        return self.rank(mono), self.suit(x[:, :, self.start :, :])


def augment(x, level):
    def rand():
        return torch.rand(len(x), 1, 1, 1, device=x.device)

    if level:
        # Simulate the right-hand neighbour. Never change the target's left edge.
        col = torch.arange(32, device=x.device).view(1, 1, 1, 32)
        row = torch.arange(72, device=x.device).view(1, 1, 72, 1)
        edge = 21 + rand() * 9 + (row - 36) * (0.18 * rand() - 0.09)
        neighbour = torch.roll(x, 1, 0)[:, :, :, :16]
        replacement = F.pad(neighbour, (16, 0, 0, 0))
        replacement = torch.where(rand() < 0.25, 0.0, replacement)
        x = torch.where((rand() < 0.48) & (col >= edge), replacement, x)
    a, b, c, d, e = torch.rand(5, len(x), device=x.device) * 2 - 1
    mat = torch.stack(
        (1 + 0.10 * a, -0.185 * b, 0.18 * c, 0.036 * b, 1 + 0.065 * d, 0.075 * e), dim=1
    ).view(-1, 2, 3)
    if level >= 3:
        # A smaller viewport can shrink the whole card relative to screen width.
        # Keep the origin near the upper left rank when scaling both glyphs.
        zoom = (rand().flatten() * 0.30 - 0.02) * (rand().flatten() < 0.6)
        mat[:, 0, 0] += zoom
        mat[:, 1, 1] += zoom
        mat[:, 0, 2] += zoom * 0.45
        mat[:, 1, 2] += zoom * 0.86
    x = F.grid_sample(
        x, F.affine_grid(mat, x.shape, align_corners=False), align_corners=False
    )
    if level:
        # Thinner, thicker and low resolution glyphs from compressed phone images.
        blurred = F.avg_pool2d(x, 3, 1, 1)
        x = torch.where(rand() < 0.35, blurred, x)
        x = ((x - (rand() - 0.5) * 0.24) * (rand() * 0.65 + 0.8)).clamp(0, 1)
        if level >= 2:
            x = torch.where(
                rand() < 0.2,
                F.interpolate(
                    F.avg_pool2d(x, 2),
                    scale_factor=2,
                    mode="bilinear",
                    align_corners=False,
                ),
                x,
            )
        if level >= 3:
            low = F.interpolate(x, size=(44, 20), mode="bilinear", align_corners=False)
            low = ((low - 0.5) * 3 + 0.50 + (rand() - 0.5) * 0.8).clamp(0, 1)
            x = torch.where(
                rand() < 0.26,
                F.interpolate(low, size=(72, 32), mode="bilinear", align_corners=False),
                x,
            )
    return x


def shifted(x, dx, dy):
    return F.pad(x, (max(0, dx), max(0, -dx), max(0, dy), max(0, -dy)))[
        :, :, max(0, -dy) : max(0, -dy) + 72, max(0, -dx) : max(0, -dx) + 32
    ]


@torch.no_grad()
def challenge(x, small):
    variants = [
        x,
        shifted(x, -3, -2),
        shifted(x, 3, 2),
        F.avg_pool2d(x, 3, 1, 1),
        torch.cat((x[:, :, :, :23], torch.roll(x, 1, 0)[:, :, :, 7:16]), 3),
    ]
    if small:
        for size in [(62, 28), (58, 26)]:
            tile = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            tile = F.pad(tile, (1, 31 - size[1], 1, 71 - size[0]))
            variants.append(tile)
            variants.append(
                F.interpolate(
                    (
                        F.interpolate(
                            tile, size=(50, 22), mode="bilinear", align_corners=False
                        )
                        > 0.55
                    ).float(),
                    size=(72, 32),
                    mode="bilinear",
                    align_corners=False,
                )
            )
    return torch.cat(variants)


@torch.no_grad()
def metrics(model, x, y, n):
    a, b = model(x)
    hit = a.argmax(1) * 4 + b.argmax(1) == y
    sure = a.softmax(1).amax(1) * b.softmax(1).amax(1) >= 0.90
    totals = (
        torch.stack([hit, hit & sure, ~hit & sure]).view(3, -1, n).sum(2).cpu().numpy()
    )
    main = totals[:, 0]
    extra = totals[:, 1:].sum(1)

    def score(row):
        ok, accepted, wrong = row
        return float(ok + accepted - 20 * wrong)

    return (
        (score(main) * (len(y) // n - 1) + score(extra), score(main)),
        main.tolist(),
        extra.tolist(),
    )


def train(path, out, seed, level, epochs):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensors(pair):
        data, ids = pair
        return torch.as_tensor(data, device=device).float() / 255, torch.as_tensor(
            ids, device=device
        )

    (x, y), (vx, vy) = map(tensors, splits(path))
    print("development", device, len(x), len(vx), seed, level)
    valid = challenge(vx, level >= 3)
    target = vy.repeat(len(valid) // len(vx))
    net = Net(wide=level >= 4).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.00008
    )
    best = None
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(x), device=device).split(96):
            a, b = net(augment(x[ids], level))
            loss = F.cross_entropy(a, y[ids] // 4) + F.cross_entropy(b, y[ids] % 4)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        if epoch < 10 or epoch % 2 and epoch != epochs:
            continue
        net.eval()
        score, clean, stress = metrics(net, valid, target, len(vx))
        if best is None or score > best:
            best = score
            chosen = epoch, clean, stress
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    print("validation (epoch, clean, stress):", chosen, "score", best)
    net.cpu().load_state_dict(weights)
    net.eval()
    with torch.no_grad():
        batch = vx[:32].cpu()
        a, b = net(batch)
        torch.onnx.export(
            net,
            batch,
            out,
            dynamo=False,
            input_names=["corners"],
            output_names=["rank", "suit"],
            dynamic_axes={k: {0: "batch"} for k in ("corners", "rank", "suit")},
            opset_version=17,
        )
        np.savez(
            out.with_suffix(".check.npz"),
            x=batch.numpy(),
            rank=a.numpy(),
            suit=b.numpy(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=321)
    p.add_argument("--level", type=int, choices=(0, 1, 2, 3, 4), default=4)
    p.add_argument("--epochs", type=int, default=60)
    args = p.parse_args()
    if (
        args.epochs < 10
        or args.out.exists()
        or args.out.with_suffix(".check.npz").exists()
    ):
        p.error("Use a new output name and at least 10 epochs")
    train(args.data, args.out, args.seed, args.level, args.epochs)
