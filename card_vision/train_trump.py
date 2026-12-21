"""Prepare with Pillow + OpenCV, then fit with NumPy + ONNX in a separate environment."""

import argparse
from pathlib import Path

import numpy as np


def prepare(folder, index, output):
    import hashlib
    import json
    from collections import Counter, defaultdict
    from concurrent.futures import ThreadPoolExecutor

    import cv2 as cv
    from PIL import Image

    import table_view as tv

    from .full_dataset import manifest, read_image
    from .trump import indicator

    rows = manifest(index)
    cv.setNumThreads(1)

    def collect(row):
        with read_image(folder, row) as image:
            if image.size != (1080, 2220):
                image = image.resize((1080, 2220), Image.Resampling.BILINEAR)
            # Same scale as 1080 x 2220 -> 486 x 999. Read only the left margin.
            patch = cv.resize(
                np.asarray(image.crop((0, 720, 180, 1200))),
                (81, 216),
                interpolation=cv.INTER_AREA,
            )
        frame = np.zeros((999, 486, 3), np.uint8)
        frame[324:540, :81] = patch[:, :, ::-1]
        local = frame[:, :81]
        suit, empty = tv._trump_and_stock(local, tv._masks(local))
        recorded = json.loads((folder / row["file"]).read_text(encoding="utf-8"))[
            "trump"
        ]
        return row["game"], row["fold"], recorded, suit, empty, indicator(frame)

    with ThreadPoolExecutor(4) as pool:
        samples = list(pool.map(collect, rows))
    counts = defaultdict(Counter)
    for game, _, logged, *_ in samples:
        counts[game][logged] += 1
    seen = set()
    X, Y, F = [], [], []
    for game, fold, logged, suit, empty, sample in samples:
        if (
            not sample
            or suit == "?"
            or suit != logged
            or 2 * counts[game][suit] <= counts[game].total()
        ):
            continue
        ink, on_screen, amount, (low, high) = sample
        if on_screen != empty or not low <= amount[int(suit in "DH")] <= high:
            continue
        digest = hashlib.sha256(ink.tobytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        X.append(ink)
        Y.append("CDHS".index(suit) + 4 * int(empty))
        F.append(fold)
    if {y for y, f in zip(Y, F) if f == 2} != set(range(8)):
        raise ValueError("Missing classes in the training split")
    with output.open("xb") as stream:
        np.savez(stream, X=np.stack(X), Y=np.array(Y), F=np.array(F))
    print("Distinct inputs by fold", Counter(F))


def fit(data, output):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(625)
    D = np.load(data, allow_pickle=False)
    F = D["F"]
    x = D["X"].astype(np.float32) / 255
    y = D["Y"]
    train = x[F == 2]
    target = y[F == 2]

    def pool(x):
        return x.reshape(-1, 2, 16, 2, 16, 2).mean((3, 5)).reshape(-1, 512)

    def softmax(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def forward(X, P):
        w, b, u, c = P
        a = np.maximum(X @ w + b, 0)
        return a, softmax(a @ u + c)

    variants = []
    labels = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            variants.append(
                np.pad(train, ((0, 0), (0, 0), (2, 2), (2, 2)))[
                    :, :, 2 + dy : 34 + dy, 2 + dx : 34 + dx
                ]
            )
            labels.append(target)
    X = pool(np.concatenate(variants))
    Y = np.concatenate(labels)
    bal = 1 / np.bincount(Y)[Y]
    params = [
        (rng.standard_normal((512, 40)) * 0.060).astype("f"),
        np.zeros(40, "f"),
        (rng.standard_normal((40, 8)) * 0.22).astype("f"),
        np.zeros(8, "f"),
    ]
    m = [np.zeros_like(p) for p in params]
    v = [a.copy() for a in m]
    best = 999
    for step in range(1, 901):
        idx = rng.choice(len(X), 64, p=bal / bal.sum())
        inputs = X[idx] + rng.standard_normal((64, 512), dtype=np.float32) * 0.025
        inputs *= rng.random((64, 512)) > 0.1
        a, p = forward(inputs, params)
        err = p.copy()
        err[np.arange(len(idx)), Y[idx]] -= 1
        err /= len(idx)
        dh = (err @ params[2].T) * (a > 0)
        for j, grad in enumerate([inputs.T @ dh, dh.sum(0), a.T @ err, err.sum(0)]):
            m[j] = 0.9 * m[j] + 0.1 * grad
            v[j] = 0.999 * v[j] + 0.001 * grad**2
            params[j] -= (
                0.006
                * m[j]
                / (1 - 0.9**step)
                / (np.sqrt(v[j] / (1 - 0.999**step)) + 1.0e-8)
            )
        if step % 30 == 0:
            val = forward(pool(x[F == 1]), params)[1]
            score = float(-np.log(val[np.arange(len(val)), y[F == 1]]).mean())
            if score < best:
                best = score
                checkpoint = [p.copy() for p in params]
                chosen = step
    print(chosen)
    for i in [2, 1, 0]:
        logits = forward(pool(x[F == i]), checkpoint)[1]
        print(
            i, len(logits), logits.max(1).min(), np.sum(logits.argmax(1) != y[F == i])
        )
    nodes = [
        helper.make_node(
            "AveragePool", ["ink"], ["pool"], kernel_shape=[2, 2], strides=[2, 2]
        ),
        helper.make_node("Flatten", ["pool"], ["pixels"], axis=1),
        helper.make_node("Gemm", ["pixels", "w", "b"], ["sum"]),
        helper.make_node("Relu", ["sum"], ["hidden"]),
        helper.make_node("Gemm", ["hidden", "u", "c"], ["logits"]),
    ]
    X = helper.make_tensor_value_info("ink", TensorProto.FLOAT, [1, 2, 32, 32])
    Y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8])
    graph = helper.make_graph(
        nodes,
        "TrumpV3",
        [X],
        [Y],
        [numpy_helper.from_array(a, n) for a, n in zip(checkpoint, "wbuc")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="mode", required=True)
    p = subs.add_parser("prepare")
    p.add_argument("folder", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("output", type=Path)
    p = subs.add_parser("fit")
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    if args.mode == "prepare":
        prepare(args.folder, args.index, args.output)
    else:
        fit(args.data, args.output)
