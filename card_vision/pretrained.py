"""Restore fused convolutional and linear layers from the packaged V2 graphs."""

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn

from .train_locator import Landmarks
from .train_v2 import Net

HERE = Path(__file__).parent


def restore(kind):
    if kind == "corner":
        model = Net()
        source = HERE / "corner_v2.onnx"
    elif kind == "locator":
        model = Landmarks()
        source = HERE / "locator.onnx"
    else:
        raise ValueError("Unknown network")
    graph = onnx.load(source).graph
    params = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
    layers = [n for n in graph.node if n.op_type in ("Conv", "Gemm")]
    offset = 0
    for parent in model.children():
        for i, layer in enumerate(parent):
            if isinstance(layer, nn.BatchNorm2d):
                parent[i] = nn.Identity()
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                node = layers[offset]
                offset += 1
                w, b = [torch.from_numpy(params[k].copy()) for k in node.input[1:]]
                if w.shape != layer.weight.shape or b.shape != (w.size(0),):
                    raise ValueError("Layout mismatch")
                layer.weight = nn.Parameter(w)
                layer.bias = nn.Parameter(b)
    if offset != len(layers):
        raise ValueError("Incomplete checkpoint")
    return model.eval()


def export(model, batch, path, kind):
    model = model.cpu().eval()
    batch = batch.cpu()
    if kind == "corner":
        names = ["corners", "rank", "suit"]
        axes = {k: {0: "batch"} for k in names}
    else:
        names = ["ink", "heat"]
        axes = {
            "ink": {0: "batch", 2: "height", 3: "width"},
            "heat": {0: "batch", 2: "rows", 3: "cols"},
        }
    with torch.no_grad():
        outputs = model(batch)
        tensors = outputs if isinstance(outputs, tuple) else (outputs,)
        torch.onnx.export(
            model,
            batch,
            path,
            dynamo=False,
            input_names=names[:1],
            output_names=names[1:],
            dynamic_axes=axes,
            opset_version=17,
        )
        onnx.checker.check_model(str(path))
        np.savez(
            path.with_suffix(".check.npz"),
            x=batch.numpy(),
            **{k: v.numpy() for k, v in zip(names[1:], tensors)},
        )
