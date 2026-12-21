"""Adapt the hand heatmap from V2 without changing the table detector."""

import torch

from .pretrained import export
from .train_locator import patches, validate


def fit_locator(data, extra, net, opt, scheduler, args, device):
    def group(ink, xy):
        return torch.as_tensor(
            ink[:, None], device=device
        ).float() / 255, torch.as_tensor(xy, device=device)

    def real(f, dense):
        mask = (data["region_fold"] == f) & ((data["region_size"] >= 8) == dense)
        return group(data["ink"][mask], data["xy"][mask])

    def overlaps(f):
        return group(extra[f]["ink"], extra[f]["xy"])

    sources = [real(2, False), real(2, True), overlaps(2)]
    valid = [real(1, False), real(1, True), overlaps(1)]

    def check():
        net.eval()
        counts = validate(net, valid)
        score = sum(w * (2 * tp - n - p) for w, (tp, n, p) in zip((6, 12, 1), counts))
        return score, counts

    best, stats = check()
    print("before", best, stats)
    weights = None
    for epoch in range(1, args.epochs + 1):
        net.train()
        for real_fan, large, art in zip(*(patches(*ds, 14) for ds in sources)):
            # Mix real regions with overlaps. Preserve the native landmarks on wide hands.
            x, y = [torch.cat(items) for items in zip(real_fan, large, art)]
            pred = net(x)
            loss = (pred - y).square().mul(1 + y * 3).mean() * 100
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        score, stats = check()
        if score > best:
            chosen = (epoch, score, stats)
            best = score
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch % 4 == 0:
            print("validation", epoch, score, stats)
    if weights is None:
        raise RuntimeError("No validation gain")
    print("selected", chosen)
    net.load_state_dict(weights)
    export(net, valid[1][0][:1], args.out, "locator")
