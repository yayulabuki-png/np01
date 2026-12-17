"""Generates tiny ONNX models and a matching manifest for the InferenceEngine tests.

Usage: python make_test_models.py <output_dir>

Every model computes (frame size 64, 1 channel):
    audio_out = audio_in * gain + state_in + ctrl
    state_out = state_in + 1
so the output of frame k is  gain * input + k + ctrl,  which lets the tests verify latency, state feedback,
control inputs and head swapping exactly.
"""
import hashlib
import json
import pathlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

FRAME = 64
YEAR = 2001
GAINS = {0: 2.0, 1: 3.0}


def build_model(gain: float, path: pathlib.Path) -> None:
    audio_in = helper.make_tensor_value_info("audio_in", TensorProto.FLOAT, [1, 1, FRAME])
    ctrl = helper.make_tensor_value_info("ctrl", TensorProto.FLOAT, [1, 1, 1])
    state_in = helper.make_tensor_value_info("state_in", TensorProto.FLOAT, [1, 1, 1])
    audio_out = helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [1, 1, FRAME])
    state_out = helper.make_tensor_value_info("state_out", TensorProto.FLOAT, [1, 1, 1])

    gain_t = numpy_helper.from_array(np.array([gain], dtype=np.float32), name="gain")
    one_t = numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="one")

    nodes = [
        helper.make_node("Mul", ["audio_in", "gain"], ["scaled"]),
        helper.make_node("Add", ["scaled", "state_in"], ["with_state"]),
        helper.make_node("Add", ["with_state", "ctrl"], ["audio_out"]),
        helper.make_node("Add", ["state_in", "one"], ["state_out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "pssm_test",
        [audio_in, ctrl, state_in],
        [audio_out, state_out],
        initializer=[gain_t, one_t],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # understood by every ONNX Runtime 1.x release we use
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out = pathlib.Path(sys.argv[1]).resolve()
    (out / str(YEAR)).mkdir(parents=True, exist_ok=True)

    heads = []
    for head_id, gain in GAINS.items():
        rel = f"{YEAR}/head_{head_id}.onnx"
        path = out / rel
        build_model(gain, path)
        heads.append(
            {
                "id": head_id,
                "name": f"Test head {head_id}",
                "file": rel,
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )

    manifest = {
        "schema_version": 1,
        "model_family": "PSSM test models",
        "sample_rate": 44100,
        "default": {"year": YEAR, "head": 0},
        "io": {
            "frame_size": FRAME,
            "channels": 1,
            "audio_layout": "channels_first",
            "audio_input": {"name": "audio_in", "shape": [1, 1, FRAME]},
            "audio_output": {"name": "audio_out", "shape": [1, 1, FRAME]},
            "control_inputs": [{"name": "ctrl", "shape": [1, 1, 1]}],
            "states": [{"input": "state_in", "output": "state_out", "shape": [1, 1, 1]}],
        },
        "years": [{"year": YEAR, "heads": heads}],
    }
    (out / "test_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote test models to {out}")


if __name__ == "__main__":
    main()
