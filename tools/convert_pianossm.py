#!/usr/bin/env python3
"""Convert the Piano-SSM XL multi-head (44.1 kHz) PyTorch weights into stateful, fixed-frame ONNX models.

One ONNX model is written per MAESTRO recording year (the "heads" of the multi-head model share one backbone and
differ only in the final Linear(20, 1)).  Every model processes one frame of `steps_per_frame` MIDI steps
(1764 Hz) = `steps_per_frame * 25` audio samples (44.1 kHz) per call:

    inputs : midi        [1, S, 88]    velocity / 127 of MIDI notes 21..108, one row per MIDI step
             state{i}_in [1, 2, 256]   real / imaginary part of the SSM state of layer i (i = 0..3)
    outputs: audio_out   [1, 1, T]     de-normalised mono audio, T = S * 25
             state{i}_out[1, 2, 256]   state after the frame, to be fed back as state{i}_in

The diagonal SSM recurrence  x_t = L * x_{t-1} + Bu_t  is evaluated per 25-sample chunk with a CumSum (scaled by
the powers of L, folded into batched MatMul weights) plus a small scan over the chunk end states.  The graph has no
Loop / Scan operator and no complex tensors, so it runs efficiently in ONNX Runtime.

Usage (from anywhere):
    python tools/convert_pianossm.py --upstream <piano-ssm checkout with S-Edge_PianoSSM> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
import types

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# ---------------------------------------------------------------------------------------------------------------
# Constants of the published 44.1 kHz XL multi-head model (domdal/piano-ssm, synth_midi.py)
# ---------------------------------------------------------------------------------------------------------------
WEIGHTS_FILE = "pretrained_models/PianoSSM_XL_MH_maestro_all_44100_model.pth"
WEIGHTS_SHA256 = "66ce7d41b360a8056c3f8a4edd9f3866210d611615b16caf290a8bf545e9cb40"
YEARS = [2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018]
SAMPLE_RATE = 44100
MIDI_RATE = 1764
HOP = SAMPLE_RATE // MIDI_RATE  # 25 audio samples per MIDI step
NUM_NOTES = 88
FIRST_NOTE = 21
STATE_SIZE = 256
AUDIO_MEAN = -2.1367119188653305e-05
AUDIO_STD = 0.060498714447021484
OPSET = 17
IR_VERSION = 8

# (state-space module path, skip layer path or None) for the four SSM layers of the backbone
LAYER_PATHS = [
    ("seq_midi.1.seq.0.seq", None),
    ("seq_midi.2.s5.seq", "seq_midi.2.skipLayer"),
    ("seq_midi.3.s5.seq", "seq_midi.3.skipLayer"),
    ("seq_midi.4.s5.seq", "seq_midi.4.skipLayer"),
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Upstream model (reference implementation, only used to extract parameters and to verify the conversion)
# ---------------------------------------------------------------------------------------------------------------
def load_upstream(upstream: pathlib.Path):
    import torch

    if not (upstream / "S-Edge_PianoSSM" / "src" / "model" / "ssm.py").is_file():
        raise SystemExit(f"S-Edge_PianoSSM sources not found in {upstream}/S-Edge_PianoSSM")

    weights = upstream / WEIGHTS_FILE
    if not weights.is_file():
        raise SystemExit(f"Weights not found: {weights}")

    actual = sha256_file(weights)
    if actual != WEIGHTS_SHA256:
        raise SystemExit(f"Weights SHA-256 mismatch.\n  expected {WEIGHTS_SHA256}\n  actual   {actual}")

    try:
        import torchaudio  # noqa: F401  (imported but unused by the model classes)
    except Exception:
        sys.modules["torchaudio"] = types.ModuleType("torchaudio")

    sys.path.insert(0, str(upstream))
    os.chdir(upstream)  # src/s_edge.py resolves S-Edge_PianoSSM relative to the working directory

    from src.models.PianoSSM import PianoSSM_XL_MH
    import src.s_edge as s_edge

    model = PianoSSM_XL_MH(
        sample_rate=SAMPLE_RATE,
        midi_rate=MIDI_RATE,
        activation=torch.nn.Tanh(),
        model_base=s_edge,
        n_instruments=len(YEARS),
        step_scale=1.0,
    )
    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_module(model, path: str):
    m = model
    for part in path.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def extract_layers(model):
    """Returns the discretised parameters of every SSM layer, exactly as the upstream forward() computes them."""
    import torch

    layers = []
    for ssm_path, skip_path in LAYER_PATHS:
        ssm = get_module(model, ssm_path)
        with torch.no_grad():
            # SSM.forward(): force the real part of the eigenvalues to be negative ("abs" stability) ...
            ev = torch.exp(ssm.norm.data + 1j * ssm.angle.data)
            ev = torch.complex(-torch.abs(ev.real), ev.imag)
            angle = torch.angle(ev)
            norm_angle = torch.complex(ssm.norm.data, angle)
            # ... then the zero-order-hold discretisation with the (fixed) step scale.
            lam, b_bars = ssm.discretize(norm_angle, ssm.B2.data, ssm.B2_bias.data, ssm.step_scale, ssm.input_bias)
            assert ssm.input_bias and not ssm.complex_output

            c = torch.complex(ssm.C.data[..., 0], ssm.C.data[..., 1])
            c_bias = ssm.C_bias.data[:, 0]  # only the real part of the output bias survives .real

            layer = {
                "lam": lam.cpu().numpy().astype(np.complex64),
                "b": b_bars[:, :-1].cpu().numpy().astype(np.complex64),
                "b_bias": b_bars[:, -1].cpu().numpy().astype(np.complex64),
                "c": c.cpu().numpy().astype(np.complex64),
                "c_bias": c_bias.cpu().numpy().astype(np.float32),
                "skip": None,
            }
            if skip_path is not None:
                layer["skip"] = get_module(model, skip_path).weight.data.cpu().numpy().astype(np.float32)
        layers.append(layer)

    heads = []
    for i in range(len(YEARS)):
        lin = model.year_linear[i]
        heads.append(
            (
                lin.weight.data.cpu().numpy().astype(np.float32).reshape(1, 20),
                lin.bias.data.cpu().numpy().astype(np.float32).reshape(1),
            )
        )
    return layers, heads


# ---------------------------------------------------------------------------------------------------------------
# ONNX graph construction
# ---------------------------------------------------------------------------------------------------------------
class GraphBuilder:
    def __init__(self):
        self.nodes = []
        self.initializers = []
        self._n = 0

    def _name(self, base: str) -> str:
        self._n += 1
        return f"{base}_{self._n}"

    def const(self, base: str, array: np.ndarray) -> str:
        name = self._name(base)
        self.initializers.append(numpy_helper.from_array(array, name))
        return name

    def ints(self, base: str, values) -> str:
        return self.const(base, np.asarray(values, dtype=np.int64))

    def op(self, op_type: str, inputs, **attrs) -> str:
        out = self._name(op_type.lower())
        self.nodes.append(helper.make_node(op_type, list(inputs), [out], **attrs))
        return out

    def op_named(self, op_type: str, inputs, out_name: str, **attrs) -> str:
        self.nodes.append(helper.make_node(op_type, list(inputs), [out_name], **attrs))
        return out_name

    def reshape(self, x: str, shape) -> str:
        return self.op("Reshape", [x, self.ints("shape", shape)])

    def cmul_const(self, v: str, lam: np.ndarray) -> str:
        """Multiplies v [..., 2, N] (axis 1 holds re / im) by the complex constant `lam` (N,)."""
        a = np.stack([lam.real, lam.real]).astype(np.float32)   # [2, N]
        b = np.stack([-lam.imag, lam.imag]).astype(np.float32)  # [2, N]
        swapped = self.op("Gather", [v, self.ints("swap", [1, 0])], axis=1)
        return self.op(
            "Add",
            [self.op("Mul", [v, self.const("lam_a", a)]), self.op("Mul", [swapped, self.const("lam_b", b)])],
        )

    def cmul_table(self, v: str, table: np.ndarray, axis: int = 2) -> str:
        """Multiplies v [..., c, 2, N] by a complex table [c, N] (broadcast over the leading dims)."""
        a = np.stack([table.real, table.real], axis=1).astype(np.float32)   # [c, 2, N]
        b = np.stack([-table.imag, table.imag], axis=1).astype(np.float32)  # [c, 2, N]
        swapped = self.op("Gather", [v, self.ints("swap", [1, 0])], axis=axis)
        return self.op(
            "Add",
            [self.op("Mul", [v, self.const("tab_a", a)]), self.op("Mul", [swapped, self.const("tab_b", b)])],
        )

    def chunk_carry_scan(self, e: str, x_prev: str, lam_c: np.ndarray, chunks: int) -> str:
        """s_k = lam_c * s_{k-1} + e_k for k = 0..chunks-1 with s_{-1} = x_prev.  e: [K, 2, N], x_prev: [1, 2, N].

        Hillis-Steele scan on the (small) tensor of chunk end states.
        """
        # Fold the carried state into row 0: row 0 of `carry` is lam_c * x_prev, all other rows are zero.
        # (Slicing `e` into two pieces instead would trigger a duplicate-node-name bug in the GatherSliceToSplit
        # optimiser of ONNX Runtime 1.20.)
        carry = self.op("Pad", [self.cmul_const(x_prev, lam_c), self.ints("pads", [0, 0, 0, chunks - 1, 0, 0])])
        b = self.op("Add", [e, carry])
        lam128 = lam_c.astype(np.complex128)
        d = 1
        while d < chunks:
            shifted = self.op("Pad", [b, self.ints("pads", [d, 0, 0, -d, 0, 0])])
            b = self.op("Add", [b, self.cmul_const(shifted, (lam128 ** d).astype(np.complex64))])
            d *= 2
        return b


def build_model(layers, head, steps: int) -> onnx.ModelProto:
    """Builds the step model.  The frame is processed as K = `steps` chunks of c = HOP samples (chunk k = MIDI step k),
    time index t = k * c + j.  Inside a chunk, with s_{k-1} the state before the chunk,

        x[k, j] = L^(j+1) * (s_{k-1} + sum_{i<=j} L^-(i+1) * bu[k, i])

    i.e. a CumSum over j between two multiplications with position dependent tables, plus a small scan over the K
    chunk end states s_k = L^c s_{k-1} + (chunk local end state).  All |L| of the trained model are >= 0.76, so the
    powers L^-(j+1) for j < 25 stay below ~800 and float32 is accurate.
    """
    chunks, c = steps, HOP
    frame = chunks * c
    n = STATE_SIZE
    g = GraphBuilder()
    inv_sqrt2 = np.array(1.0 / np.sqrt(2.0), dtype=np.float32)

    midi = helper.make_tensor_value_info("midi", TensorProto.FLOAT, [1, steps, NUM_NOTES])
    state_in = [helper.make_tensor_value_info(f"state{i}_in", TensorProto.FLOAT, [1, 2, n]) for i in range(4)]
    audio_out = helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [1, 1, frame])
    state_out = [helper.make_tensor_value_info(f"state{i}_out", TensorProto.FLOAT, [1, 2, n]) for i in range(4)]

    j_plus_1 = np.arange(1, c + 1, dtype=np.float64)[:, None]  # [c, 1]
    h = None
    for i, layer in enumerate(layers):
        lam = layer["lam"].astype(np.complex128)                  # [N]
        pw = lam[None, :] ** j_plus_1                             # [c, N]   L^(j+1)
        pinv = lam[None, :] ** (-j_plus_1)                        # [c, N]   L^-(j+1)
        lam_c = (lam ** c).astype(np.complex64)                   # L^c
        b_mat = layer["b"].astype(np.complex128)                  # [N, d_in]
        b_bias = layer["b_bias"].astype(np.complex128)            # [N]
        w_b = np.concatenate([b_mat.real.T, b_mat.imag.T], axis=1).astype(np.float32)   # [d_in, 2N]
        bias_b = np.concatenate([b_bias.real, b_bias.imag]).astype(np.float32)          # [2N]
        state_prev = f"state{i}_in"

        if i == 0:
            # MIDI input: constant over a chunk, so  cs[k, j] = G_j * bu_k  with G_j = sum_{i<=j} L^-(i+1), and
            # x[k, j] = H_j * bu_k + L^(j+1) * s_{k-1}  with H_j = L^(j+1) * G_j.
            u = g.reshape("midi", [chunks, NUM_NOTES])
            bu = g.reshape(g.op("Gemm", [u, g.const("w_b", w_b), g.const("b_b", bias_b)]), [chunks, 2, n])
            hj = pw * np.cumsum(pinv, axis=0)                     # [c, N]
            end_local = g.cmul_const(bu, hj[c - 1].astype(np.complex64))
        else:
            bu = g.reshape(g.op("Gemm", [h, g.const("w_b", w_b), g.const("b_b", bias_b)]), [chunks, c, 2, n])
            z = g.cmul_table(bu, pinv)
            cs = g.op("CumSum", [z, g.ints("axis", [1])])
            last = g.op("Slice", [cs, g.ints("starts", [c - 1]), g.ints("ends", [c]), g.ints("axes", [1])])
            end_local = g.cmul_const(g.reshape(last, [chunks, 2, n]), lam_c)

        # chunk end states s_k and the carry into every chunk (s_{-1} = incoming state)
        s = g.chunk_carry_scan(end_local, state_prev, lam_c, chunks)
        g.op_named("Slice", [s, g.ints("starts", [chunks - 1]), g.ints("ends", [chunks]), g.ints("axes", [0])],
                   f"state{i}_out")
        cin = g.op("Pad", [state_prev, g.ints("pads", [0, 0, 0, chunks - 1, 0, 0])])
        if chunks > 1:
            cin = g.op("Add", [cin, g.op("Pad", [s, g.ints("pads", [1, 0, 0, -1, 0, 0])])])  # s shifted by one chunk

        if i == 0:
            def outer(v: str, table: np.ndarray) -> str:
                """[K, 2, N] x [c, N] -> [K, c, 2, N]  (complex product of every chunk value with every position)"""
                a = np.stack([table.real, table.real], axis=1).astype(np.float32)[None]      # [1, c, 2, N]
                b = np.stack([-table.imag, table.imag], axis=1).astype(np.float32)[None]
                swapped = g.op("Gather", [v, g.ints("swap", [1, 0])], axis=1)
                return g.op(
                    "Add",
                    [
                        g.op("Mul", [g.reshape(v, [chunks, 1, 2, n]), g.const("outer_a", a)]),
                        g.op("Mul", [g.reshape(swapped, [chunks, 1, 2, n]), g.const("outer_b", b)]),
                    ],
                )

            x = g.op("Add", [outer(bu, hj), outer(cin, pw)])
        else:
            w = g.op("Add", [cs, g.reshape(cin, [chunks, 1, 2, n])])
            x = g.cmul_table(w, pw)

        # y = Re(C x) + Re(C_bias) as a single GEMM over [x_re | x_im]
        c_mat = layer["c"]
        w_c = np.concatenate([c_mat.real.T, -c_mat.imag.T], axis=0).astype(np.float32)   # [2N, d_out]
        y = g.op("Gemm", [g.reshape(x, [frame, 2 * n]), g.const("w_c", w_c), g.const("b_c", layer["c_bias"])])
        y = g.op("Tanh", [y])

        if layer["skip"] is None:
            h = g.op("Mul", [y, g.const("inv_sqrt2", inv_sqrt2)])
        else:
            res = g.op("MatMul", [h, g.const("w_skip", np.ascontiguousarray(layer["skip"].T))])
            h = g.op("Mul", [g.op("Add", [y, res]), g.const("inv_sqrt2", inv_sqrt2)])

    weight, bias = head
    out = g.op("Gemm", [h, g.const("w_head", np.ascontiguousarray(weight.T)), g.const("b_head", bias)])
    out = g.op("Add", [g.op("Mul", [out, g.const("std", np.array(AUDIO_STD, dtype=np.float32))]),
                       g.const("mean", np.array(AUDIO_MEAN, dtype=np.float32))])
    g.op_named("Reshape", [out, g.ints("shape", [1, 1, frame])], "audio_out")

    graph = helper.make_graph(
        g.nodes,
        "piano_ssm_xl_step",
        [midi] + state_in,
        [audio_out] + state_out,
        initializer=g.initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="np01")
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    return model


# ---------------------------------------------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------------------------------------------
def make_test_midi(num_steps: int, seed: int = 0) -> np.ndarray:
    """A deterministic sparse piano roll (values are velocity / 127, like the upstream data pipeline)."""
    rng = np.random.RandomState(seed)
    roll = np.zeros((num_steps, NUM_NOTES), dtype=np.float32)
    for _ in range(max(6, num_steps // 12)):
        note = rng.randint(0, NUM_NOTES)
        start = rng.randint(0, max(1, num_steps - 5))
        length = rng.randint(20, 400)
        velocity = rng.randint(20, 127)
        roll[start : start + length, note] = np.float32(velocity) / np.float32(127)
    return roll


def run_reference(model, midi: np.ndarray, year_index: int) -> np.ndarray:
    import torch

    with torch.no_grad():
        out = model({"midi": torch.from_numpy(midi).unsqueeze(0), "year": torch.tensor([year_index])})["audio"]
    audio = out.squeeze(0).squeeze(-1).numpy().astype(np.float64)
    return (audio * AUDIO_STD + AUDIO_MEAN).astype(np.float32)


def run_onnx(path: pathlib.Path, midi: np.ndarray, steps: int, threads: int = 1) -> np.ndarray:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    states = [np.zeros((1, 2, STATE_SIZE), dtype=np.float32) for _ in range(4)]
    chunks = []
    for k in range(midi.shape[0] // steps):
        feed = {"midi": midi[k * steps : (k + 1) * steps][None, :, :]}
        feed.update({f"state{i}_in": states[i] for i in range(4)})
        outputs = session.run(None, feed)
        chunks.append(outputs[0].reshape(-1))
        states = list(outputs[1:])
    return np.concatenate(chunks)


def benchmark(path: pathlib.Path, steps: int, seconds: float, threads: int = 1) -> float:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    frame = steps * HOP
    frames = max(10, int(seconds * SAMPLE_RATE / frame))
    midi = make_test_midi(frames * steps, seed=1)
    states = [np.zeros((1, 2, STATE_SIZE), dtype=np.float32) for _ in range(4)]

    def one(k):
        nonlocal states
        feed = {"midi": midi[k * steps : (k + 1) * steps][None, :, :]}
        feed.update({f"state{i}_in": states[i] for i in range(4)})
        outputs = session.run(None, feed)
        states = list(outputs[1:])

    for k in range(5):
        one(k)
    start = time.perf_counter()
    for k in range(5, frames):
        one(k)
    elapsed = time.perf_counter() - start
    audio_seconds = (frames - 5) * frame / SAMPLE_RATE
    return elapsed / audio_seconds  # real-time factor, < 1 means faster than real time


# ---------------------------------------------------------------------------------------------------------------
def write_manifest(out_dir: pathlib.Path, steps: int, entries) -> None:
    frame = steps * HOP
    states = [
        {"input": f"state{i}_in", "output": f"state{i}_out", "shape": [1, 2, STATE_SIZE]} for i in range(4)
    ]
    manifest = {
        "_readme": "Generated by tools/convert_pianossm.py from domdal/piano-ssm (CC BY-NC-SA 4.0). Do not edit by hand.",
        "schema_version": 1,
        "model_family": "Piano-SSM XL (MAESTRO multi-head)",
        "sample_rate": SAMPLE_RATE,
        "default": {"year": 2009, "head": 0},
        "midi": {
            "rate": MIDI_RATE,
            "samples_per_step": HOP,
            "first_note": FIRST_NOTE,
            "num_notes": NUM_NOTES,
            "velocity_divisor": 127,
        },
        "io": {
            "frame_size": frame,
            "channels": 1,
            "audio_layout": "channels_first",
            "audio_output": {"name": "audio_out", "shape": [1, 1, frame]},
            "control_inputs": [{"name": "midi", "shape": [1, steps, NUM_NOTES]}],
            "states": states,
        },
        "years": [
            {
                "year": year,
                "heads": [
                    {
                        "id": 0,
                        "name": f"MAESTRO {year}",
                        "file": f"{year}/head_0.onnx",
                        "sha256": digest,
                        "size_bytes": size,
                    }
                ],
            }
            for year, digest, size in entries
        ],
    }
    (out_dir / "models_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", required=True, help="checkout of domdal/piano-ssm incl. S-Edge_PianoSSM")
    parser.add_argument("--out", required=True, help="output directory (becomes the Models folder)")
    parser.add_argument("--steps-per-frame", type=int, default=8, help="MIDI steps per inference call (25 samples each)")
    parser.add_argument("--verify-frames", type=int, default=6, help="frames compared against the PyTorch model")
    parser.add_argument("--parity-year", type=int, default=2009)
    parser.add_argument("--parity-dir", help="where to write the PyTorch reference MIDI/audio used by the C++ tests")
    parser.add_argument("--tolerance", type=float, default=1.0e-3, help="max |error| relative to the reference RMS")
    parser.add_argument("--bench-seconds", type=float, default=6.0)
    parser.add_argument("--bench-threads", type=int, default=1)
    args = parser.parse_args()

    upstream = pathlib.Path(args.upstream).resolve()
    out_dir = pathlib.Path(args.out).resolve()
    if args.parity_dir:
        args.parity_dir = str(pathlib.Path(args.parity_dir).resolve())
    steps = args.steps_per_frame
    if steps < 1:
        raise SystemExit("--steps-per-frame must be >= 1")

    model = load_upstream(upstream)
    layers, heads = extract_layers(model)

    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, year in enumerate(YEARS):
        onnx_model = build_model(layers, heads[index], steps)
        path = out_dir / str(year) / "head_0.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(onnx_model, str(path))
        entries.append((year, sha256_file(path), path.stat().st_size))
        print(f"wrote {path} ({path.stat().st_size} bytes, {len(onnx_model.graph.node)} nodes)")
    write_manifest(out_dir, steps, entries)

    # --- numerical verification against the original PyTorch model (all heads are checked) -------------------
    frame = steps * HOP
    num_steps = steps * args.verify_frames
    midi = make_test_midi(num_steps)
    worst = 0.0
    for index, year in enumerate(YEARS):
        reference = run_reference(model, midi, index)
        converted = run_onnx(out_dir / str(year) / "head_0.onnx", midi, steps)
        rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
        err = float(np.max(np.abs(reference - converted)))
        rel = err / max(rms, 1e-12)
        worst = max(worst, rel)
        print(f"year {year}: reference rms {rms:.6f}, max abs error {err:.3e}, relative {rel:.3e}")
        if year == args.parity_year and args.parity_dir:
            parity_dir = pathlib.Path(args.parity_dir).resolve()
            parity_dir.mkdir(parents=True, exist_ok=True)
            midi.astype("<f4").tofile(parity_dir / "midi.f32")
            reference.astype("<f4").tofile(parity_dir / "audio.f32")
            (parity_dir / "parity.json").write_text(
                json.dumps(
                    {"year": year, "head": 0, "steps_per_frame": steps, "frames": args.verify_frames,
                     "reference_rms": rms, "onnx_max_abs_error": err},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        if rms < 1e-4:
            raise SystemExit(f"year {year}: reference output is silent, the parity test would prove nothing")

    print(f"worst relative error over all heads: {worst:.3e} (tolerance {args.tolerance:.1e})")
    if worst > args.tolerance:
        raise SystemExit("Converted models do not match the PyTorch reference.")

    rtf = benchmark(out_dir / str(args.parity_year) / "head_0.onnx", steps, args.bench_seconds, args.bench_threads)
    print(
        f"onnxruntime {__import__('onnxruntime').__version__}: frame {frame} samples "
        f"({1000.0 * frame / SAMPLE_RATE:.2f} ms), real-time factor {rtf:.3f} "
        f"({'OK' if rtf < 1.0 else 'TOO SLOW'}) with {args.bench_threads} thread(s)"
    )


if __name__ == "__main__":
    main()
