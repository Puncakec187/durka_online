"""Train only on fold 2 and select the checkpoint on fold 1."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .corners import CARDS


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, j in [(2, 16), (16, 32), (32, 48)]:
            layers.extend(
                [
                    nn.Conv2d(i, j, 3, padding=1, bias=False),
                    nn.BatchNorm2d(j),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        self.conv = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(48 * 9 * 4, 96),
            nn.ReLU(),
            nn.Dropout(0.15),
        )
        self.rank = nn.Linear(96, 9)
        self.suit = nn.Linear(96, 4)

    def forward(self, x):
        h = self.conv(x)
        return self.rank(h), self.suit(h)


def augment(x):
    a, b, c, d, e = torch.rand(5, len(x), device=x.device) * 2 - 1
    mat = torch.stack(
        (1 + 0.09 * a, -0.19 * b, 0.13 * c, 0.034 * b, 1 + 0.06 * d, 0.07 * e), 1
    ).view(-1, 2, 3)
    grid = F.affine_grid(mat, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def train(path, out):
    torch.manual_seed(321)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    data = np.load(path)

    def split(fold):
        mask = (data["fold"] == fold) & (data["y"] != "??")
        return torch.tensor(data["X"][mask], device=device).float() / 255, torch.tensor(
            [CARDS.index(c) for c in data["y"][mask]], device=device
        )

    if any(len(set(data["fold"][data["game"] == g])) != 1 for g in set(data["game"])):
        raise ValueError("Split game")
    x, y = split(2)
    vx, vy = split(1)
    if not len(vx) or len(set(y.tolist())) != len(CARDS):
        raise ValueError("Need validation data and all training classes")
    model = Net().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    best = (-1, float("-inf"))
    for epoch in range(50):
        model.train()
        for ids in torch.randperm(len(x), device=device).split(96):
            a, b = model(augment(x[ids]))
            loss = F.cross_entropy(a, y[ids] // 4) + F.cross_entropy(b, y[ids] % 4)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        lr.step()
        model.eval()
        with torch.no_grad():
            a, b = model(vx)
            n = int((a.argmax(1) * 4 + b.argmax(1) == vy).sum())
            metric = (
                n,
                -float(F.cross_entropy(a, vy // 4) + F.cross_entropy(b, vy % 4)),
            )
            if metric > best:
                best = metric
                chosen = epoch + 1
                state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            if epoch % 10 == 9:
                print(epoch + 1, n, len(vy))
    print("best", chosen, best)
    model.cpu().load_state_dict(state)
    with torch.no_grad():
        batch = vx[:32].cpu()
        a, b = model(batch)
        np.savez(
            Path(out).with_suffix(".check.npz"),
            x=batch.numpy(),
            rank=a.numpy(),
            suit=b.numpy(),
        )
        torch.onnx.export(
            model,
            batch,
            out,
            dynamo=False,
            input_names=["corners"],
            output_names=["rank", "suit"],
            dynamic_axes={k: {0: "batch"} for k in ("corners", "rank", "suit")},
            opset_version=17,
        )


if __name__ == "__main__":
    train(*sys.argv[1:])
