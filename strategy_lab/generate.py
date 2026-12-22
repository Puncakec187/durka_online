"""Generate independent training, validation and test deals, without network traffic."""
import argparse
from pathlib import Path
from time import perf_counter

import numba as nb
import numpy as np

from .simulate import generate
from .solver import labels

OFFSETS = {"train": 121_000_000, "val": 141_000_000, "test": 161_000_000}


def player_labels(positions, cap):
    result = np.zeros(len(positions), dtype=np.int64)
    valid = np.flatnonzero(positions[:, 0] != 0)
    if len(valid):
        result[valid] = labels(positions[valid].copy(), cap)[:, 0]
    return result


def examples(rows, seeds, cap):
    # Solve once at stock exhaustion. Y is always from the point of view
    # of the next leader, not the player who started the whole game.
    last = player_labels(rows[:, 4:6], cap)
    first = np.where(rows[:, 4] != 0, last * rows[:, 6], rows[:, 9])
    draw_result = first * rows[:, 3]
    alternate = np.any(rows[:, 7:9] != rows[:, 4:6], axis=1)
    ending = last.copy()
    ending[alternate] = player_labels(rows[alternate, 7:9], cap)
    # A cutoff is unknown, never a draw, loss or negative training label.
    draw = np.column_stack((rows[:, :3], draw_result, seeds))
    late = np.column_stack((rows[:, 7:9], np.zeros_like(ending), ending, seeds))
    return np.concatenate((draw[draw_result != 0], late[ending != 0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dataset"))
    parser.add_argument("--train", type=int, default=1000000)
    parser.add_argument("--val", type=int, default=50000)
    parser.add_argument("--test", type=int, default=60000)
    parser.add_argument("--cap", type=int, default=60000)
    parser.add_argument("--threads", type=int, default=7)
    args = parser.parse_args()
    nb.set_num_threads(args.threads)
    args.out.mkdir(exist_ok=True, parents=True)
    t = perf_counter()
    for split in ("val", "test", "train"):
        n = getattr(args, split)
        if not 0 <= n <= 20000000:
            raise ValueError("Disjoint seed range exceeded")
        for i in range(0, n, 50000):
            size = min(n - i, 50000)
            start = OFFSETS[split] + i
            path = args.out / f"{split}-{start}-{size}-{args.cap}.npz"
            if path.exists():
                continue
            rows = generate(size, start)
            xy = examples(rows, np.arange(start, start + size), args.cap)
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, examples=xy)
            temp.replace(path)
            print(split, i + size, "deals", len(xy), "examples in batch",
                  round(perf_counter() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main()
