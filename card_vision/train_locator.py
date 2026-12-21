"""Train an offline landmark detector. Each target is a rank's top-left corner."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Landmarks(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = [1, 8, 16, 24, 32, 32, 24]
        for j, (i, o) in enumerate(itertools.pairwise(channels)):
            kernel = 3 if j != 3 else (5, 3)
            layers.extend(
                [
                    nn.Conv2d(i, o, kernel, padding="same", bias=False),
                    nn.BatchNorm2d(o),
                    nn.ReLU(),
                ]
            )
            if j < 2:
                layers.append(nn.MaxPool2d(2))
        self.map = nn.Sequential(*layers, nn.Conv2d(channels[-1], 1, 1))

    def forward(self, x):
        return torch.sigmoid(self.map(x) - 3.0)


def grid(h, w, device):
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    return torch.stack((xx, yy), 2).float()


def patches(data, coords, steps):
    size = 112
    device = data.device
    pixels = grid(size, size, device)
    sites = grid(size // 4, size // 4, device) * 4 + 1.5
    scale = torch.tensor([data.shape[3] - 1, data.shape[2] - 1], device=device)
    num = (coords[:, :, 0] > -90).sum(1)
    count = int(num.max())
    batch = 48
    for _ in range(steps):

        def rand(*shape):
            return torch.rand(batch, *shape, device=device)

        idx = torch.randint(len(data), (batch,), device=device)
        points = coords[idx, :count]
        focus = points[torch.arange(batch, device=device), (num[idx] * rand()).long()]
        fallback = (num[idx] == 0) | (rand() < 0.16)
        focus = torch.where(fallback[:, None], rand(2) * scale, focus)
        zoom = rand(1) * 0.34 + 0.77
        anchor = rand(2) * 68 + 12
        start = focus - anchor / zoom
        src = pixels[None] / zoom[:, None, None] + start[:, None, None]
        samples = F.grid_sample(
            data[idx], src * (2 / scale) - 1, mode="bilinear", align_corners=True
        )
        samples = torch.where(
            rand(1, 1, 1) < 0.25, F.avg_pool2d(samples, 3, 1, 1), samples
        )
        samples = (
            (samples - 0.22 * rand(1, 1, 1)) * (0.85 + 0.9 * rand(1, 1, 1))
        ).clamp(0, 1)
        coarse = F.interpolate(
            samples, size=(74, 74), mode="bilinear", align_corners=False
        )
        coarse = ((coarse - 0.5) * 3 + 0.50 + (rand(1, 1, 1) - 0.5) * 0.8).clamp(0, 1)
        samples = torch.where(
            rand(1, 1, 1) < 0.22,
            F.interpolate(
                coarse, size=(size, size), mode="bilinear", align_corners=False
            ),
            samples,
        )
        shifted = (points - start[:, None]) * zoom[:, None]
        # Include the receptive centre of the rank, even on smaller cards.
        centre = shifted + torch.tensor([6.0, 14.0], device=device)
        source_valid = (
            (points[:, :, 0] > -90)
            & (shifted[:, :, 0] >= -2)
            & (shifted[:, :, 1] >= -4)
        )
        delta = (sites[None, None] - centre[:, :, None, None]) / 3.25
        distance = delta.square().sum(-1)
        truth = torch.exp(
            -0.5
            * distance.masked_fill(~source_valid[:, :, None, None], 1000.0).amin(
                1, keepdim=True
            )
        )
        # A card also has a rotated corner at the opposite end. Do not count it twice.
        reverse = rand(1, 1, 1) < 0.19
        yield (
            torch.where(reverse, samples.flip((2, 3)), samples),
            torch.where(reverse, 0.0, truth),
        )


@torch.no_grad()
def validate(net, valid):
    stats = []
    for data, points in valid:
        heat = torch.cat([net(x) for x in data.split(8)])
        peaks = (heat == F.max_pool2d(heat, (5, 3), 1, (2, 1))) & (heat > 0.35)
        frame, _, row, col = peaks.nonzero(as_tuple=True)
        pred = torch.stack((col * 4 + 1.5 - 6, row * 4 + 1.5 - 14), 1)
        hits = ((points[frame] - pred[:, None]).abs() <= 4).all(2)
        matched = torch.unique(
            frame[hits.any(1)] * points.shape[1] + hits[hits.any(1)].float().argmax(1)
        )
        stats.append((len(matched), int((points[:, :, 0] > -90).sum()), len(frame)))
    return stats


def train(path, out, seed, epochs):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_sets = []
    valid = []
    fixed = dict(
        line.split()
        for line in Path(__file__).with_name("games.tsv").read_text().splitlines()
    )
    with np.load(path, allow_pickle=False) as d:
        for zone in ("board", "fan"):
            assignments = d[zone + "_fold"]
            for g, f in zip(d[zone + "_game"], assignments):
                if int(fixed[g]) != f:
                    raise ValueError("Invalid game split")
            if len(set(d[zone + "_key"])) != len(assignments):
                raise ValueError("Duplicate region")
            for fold, dst in [(2, train_sets), (1, valid)]:
                mask = assignments == fold
                dst.append(
                    (
                        torch.tensor(
                            d[zone + "_ink"][mask, None], device=device
                        ).float()
                        / 255,
                        torch.tensor(d[zone + "_marks"][mask], device=device),
                    )
                )
    for data, points in list(valid):
        size = tuple(int(n * 0.84) // 4 * 4 for n in data.shape[-2:])
        smaller = F.interpolate(data, size=size, mode="bilinear", align_corners=False)
        factors = torch.tensor(
            [size[1] / data.shape[3], size[0] / data.shape[2]], device=device
        )
        valid.append((smaller, torch.where(points < -90, points, points * factors)))
        valid.append((data.flip((2, 3)), torch.full_like(points, -100.0)))
    net = Landmarks().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0001)
    best = None
    for epoch in range(1, epochs + 1):
        net.train()
        for pair in zip(*(patches(*ds, 12) for ds in train_sets)):
            x, y = [torch.cat(items) for items in zip(*pair)]
            pred = net(x)
            loss = (pred - y).square().mul(1 + y * 3).mean() * 100
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        lr.step()
        if epoch % 4 and epoch != epochs:
            continue
        net.eval()
        stats = validate(net, valid)
        score = sum(2 * tp - actual - found for tp, actual, found in stats)
        if best is None or score > best:
            chosen = epoch, stats
            best = score
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch % 12 == 0:
            print("validation", epoch, stats)
    print("chosen", chosen)
    net.cpu().load_state_dict(state)
    net.eval()
    with torch.no_grad():
        batch = valid[1][0][:1].cpu()
        torch.onnx.export(
            net,
            batch,
            out,
            dynamo=False,
            input_names=["ink"],
            output_names=["heat"],
            dynamic_axes={
                "ink": {0: "batch", 2: "height", 3: "width"},
                "heat": {0: "batch", 2: "rows", 3: "cols"},
            },
            opset_version=17,
        )
        np.savez(
            out.with_suffix(".check.npz"), x=batch.numpy(), heat=net(batch).numpy()
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=403)
    p.add_argument("--epochs", type=int, default=48)
    args = p.parse_args()
    if (
        args.epochs < 4
        or args.out.exists()
        or args.out.with_suffix(".check.npz").exists()
    ):
        p.error("Use a new name and at least 4 epochs")
    train(args.data, args.out, args.seed, args.epochs)
