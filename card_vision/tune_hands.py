"""Adapt fused V2 models only on development folds. Never read test annotations."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .pretrained import export, restore


def load_data(path):
    with np.load(path, allow_pickle=False) as ds:
        return dict(ds)


def jitter(x, level=1.0):
    # The upper-left point comes from a heatmap with a 4-pixel stride.
    a, b, c, d, e = torch.rand(5, len(x), device=x.device) * 2 - 1
    mat = torch.stack(
        (1 + 0.05 * a, -0.09 * b, 0.155 * c, 0.016 * b, 1 + 0.03 * d, 0.065 * e), dim=1
    ).view(-1, 2, 3)
    x = F.grid_sample(
        x, F.affine_grid(mat, x.shape, align_corners=False), align_corners=False
    )
    noise = torch.rand(len(x), 1, 1, 1, device=x.device)
    return ((x - 0.1 * noise) * (0.95 + 0.22 * noise)).clamp(0, 1)


@torch.no_grad()
def corners(model, groups):
    results = []
    score = 0
    for x, y, weight in groups:
        a, b = model(x)
        right = a.argmax(1) * 4 + b.argmax(1) == y
        sure = a.softmax(1).amax(1) * b.softmax(1).amax(1) >= 0.90
        totals = [
            int((right & sure).sum()),
            int((~right & sure).sum()),
            int((~sure).sum()),
        ]
        results.append(totals)
        score -= weight * (totals[1] * 12 + totals[2])
    return score, results


def fit_corner(data, extra, net, opt, scheduler, args, device):
    def group(x, y):
        return torch.as_tensor(x, device=device).float() / 255, torch.as_tensor(
            y, device=device
        ).long()

    def real(f, dense):
        mask = (data["fold"] == f) & ((data["n"] >= 9) == dense)
        return group(data["X"][mask], data["y"][mask])

    def overlaps(f):
        return group(extra[f]["X"], extra[f]["y"])

    original = real(2, False)
    large = real(2, True)
    overlap = overlaps(2)
    vx, vy = real(1, False)
    dx, dy = real(1, True)
    valid = [(vx, vy, 4), (dx, dy, 8), (*overlaps(1), 1)]
    for shift in (-2, 2):
        valid.append((torch.roll(dx, (shift, shift), (2, 3)), dy, 2))

    def take(pair, count):
        x, y = pair
        idx = torch.randint(len(x), (count,), device=device)
        return x[idx], y[idx]

    net.eval()
    best, stats = corners(net, valid)
    print("before", best, stats)
    weights = None
    for epoch in range(1, args.epochs + 1):
        net.train()
        for _ in range(38):
            x, y = [
                torch.cat(items)
                for items in zip(take(original, 40), take(large, 24), take(overlap, 64))
            ]
            a, b = net(jitter(x))
            loss = F.cross_entropy(a, y // 4) + F.cross_entropy(b, y % 4)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        net.eval()
        score, stats = corners(net, valid)
        if score > best:
            chosen = (epoch, score, stats)
            best = score
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch % 6 == 0:
            print("validation", epoch, score, stats)
    if weights is None:
        raise RuntimeError("No validation gain")
    print("selected", chosen)
    net.load_state_dict(weights)
    export(net, dx[:24], args.out, "corner")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kind", choices=("corner", "locator"), default="corner")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=915)
    args = p.parse_args()
    if args.out.exists() or args.out.with_suffix(".check.npz").exists():
        p.error("Use a new checkpoint path")
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, args.kind)
    data = load_data(args.folder / "fans.npz")
    if set(data["game"][data["fold"] == 2]) & set(data["game"][data["fold"] == 1]):
        raise ValueError("Mixed folds")
    extra = {f: load_data(args.folder / f"overlap{f}.npz") for f in [1, 2]}
    net = restore(args.kind).to(device)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.00022 if args.kind == "corner" else 0.00015,
        weight_decay=0.002,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=0.00001
    )
    if args.kind == "corner":
        fit_corner(data, extra, net, opt, schedule, args, device)
    else:
        from .tune_locations import fit_locator

        fit_locator(data, extra, net, opt, schedule, args, device)


if __name__ == "__main__":
    main()
