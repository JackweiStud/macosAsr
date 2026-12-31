"""Pure-NumPy CPU runtime for Silero VAD v5/v6 ONNX models (zero onnxruntime).

设计目标（P0-2 运行环境瘦身）：
1. 直接解析内置的 ``asr/assets/silero_vad.onnx``（标准 ONNX protobuf 线格式，仅用
   Python 标准库解码），在纯 CPU + NumPy（Apple Accelerate BLAS）上执行与 ONNX Runtime
   数学等价的前向推理，彻底消除 81 MB 的 ``onnxruntime`` 运行时依赖及其启动遥测告警。
2. 严格保留 100% CPU 执行边界，绝不碰 MLX Metal GPU，与 Qwen3-ASR / Qwen3-1.7B 零显存、
   零算力队列竞争。
3. 暴露与 ``onnxruntime.InferenceSession`` 兼容的最小 ``run(None, inputs)`` 接口，
   ``SileroVadDetector`` 无需感知底层差异，且支持 16 kHz（``then_branch``）与 8 kHz
   （``else_branch``）两个分支。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
from typing import Any, Iterator

import numpy as np

# ONNX TensorProto.DataType constants
_ONNX_FLOAT = 1
_ONNX_INT64 = 7

# Verified SHA-256 content digests for Silero VAD v5/v6 ONNX graphs supported by this
# fixed-graph pure-NumPy runtime (built-in asr/assets/silero_vad.onnx).
# Unknown or modified ONNX graphs are rejected here so callers can route them to
# optional CPU onnxruntime or fall back cleanly to RMS VAD instead of computing wrong ops.
SUPPORTED_SILERO_ONNX_SHA256: frozenset[str] = frozenset({
    "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808",
})
_MAX_SILERO_ONNX_BYTES = 16 * 1024 * 1024
_EXPECTED_BRANCH_OPS: dict[str, int] = {
    "Add": 1,
    "Concat": 1,
    "Conv": 6,
    "Equal": 3,
    "Gather": 4,
    "Identity": 2,
    "If": 5,
    "LSTM": 1,
    "Not": 1,
    "Pad": 1,
    "Pow": 2,
    "ReduceMean": 1,
    "Relu": 5,
    "Shape": 3,
    "Sigmoid": 1,
    "Size": 1,
    "Slice": 5,
    "Sqrt": 1,
    "Squeeze": 2,
    "Unsqueeze": 8,
}


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    end = len(buf)
    while True:
        if pos >= end or shift > 63:
            raise ValueError("Truncated or invalid protobuf varint")
        b = buf[pos]
        pos += 1
        if shift == 63 and b > 1:
            raise ValueError("Protobuf varint exceeds uint64 range")
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_proto_fields(buf: memoryview) -> Iterator[tuple[int, int, Any]]:
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_no = tag >> 3
        wire_type = tag & 7
        if field_no == 0:
            raise ValueError("Invalid protobuf field number 0")
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_no, wire_type, val
        elif wire_type == 1:
            if pos + 8 > end:
                raise ValueError("Truncated protobuf fixed64 field")
            yield field_no, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if length < 0 or pos + length > end:
                raise ValueError("Truncated protobuf length-delimited field")
            yield field_no, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            if pos + 4 > end:
                raise ValueError("Truncated protobuf fixed32 field")
            yield field_no, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _to_signed_i64(val: int) -> int:
    return val - (1 << 64) if val >= (1 << 63) else val


def _parse_packed_varints(buf: memoryview) -> list[int]:
    out: list[int] = []
    pos = 0
    end = len(buf)
    while pos < end:
        val, pos = _read_varint(buf, pos)
        out.append(_to_signed_i64(val))
    return out


def _parse_tensor_proto(buf: memoryview) -> tuple[str, np.ndarray]:
    name = ""
    dims: list[int] = []
    data_type = 0
    raw_data: memoryview | None = None
    float_data: list[float] = []
    int64_data: list[int] = []

    for field_no, wire_type, val in _iter_proto_fields(buf):
        if field_no == 1:  # repeated int64 dims
            if wire_type == 2:
                dims.extend(_parse_packed_varints(val))
            elif wire_type == 0:
                dims.append(_to_signed_i64(val))
            else:
                raise ValueError(f"Unexpected wire type {wire_type} for TensorProto.dims")
        elif field_no == 2:  # int32 data_type
            if wire_type != 0:
                raise ValueError(f"Unexpected wire type {wire_type} for TensorProto.data_type")
            data_type = int(val)
        elif field_no == 4:  # repeated float float_data
            if wire_type == 2:
                if len(val) % 4 != 0:
                    raise ValueError("Misaligned packed float_data in TensorProto")
                float_data.extend(struct.unpack(f"<{len(val) // 4}f", val))
            elif wire_type == 5:
                float_data.append(struct.unpack("<f", val)[0])
            else:
                raise ValueError(f"Unexpected wire type {wire_type} for TensorProto.float_data")
        elif field_no == 7:  # repeated int64 int64_data
            if wire_type == 2:
                int64_data.extend(_parse_packed_varints(val))
            elif wire_type == 0:
                int64_data.append(_to_signed_i64(val))
            else:
                raise ValueError(f"Unexpected wire type {wire_type} for TensorProto.int64_data")
        elif field_no == 8:  # string name
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for TensorProto.name")
            name = bytes(val).decode("utf-8")
        elif field_no == 9:  # bytes raw_data
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for TensorProto.raw_data")
            raw_data = val

    if any(d < 0 for d in dims):
        raise ValueError(f"Negative dimension in TensorProto {name!r}: {dims}")
    shape = tuple(dims)
    expected_elems = 1
    for d in shape:
        expected_elems *= d
    if data_type == _ONNX_FLOAT:
        if raw_data is not None:
            if len(raw_data) != expected_elems * 4:
                raise ValueError(f"TensorProto {name!r} raw float byte length mismatch")
            arr = np.frombuffer(raw_data, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
        else:
            if len(float_data) != expected_elems:
                raise ValueError(f"TensorProto {name!r} float_data length mismatch")
            arr = np.asarray(float_data, dtype=np.float32).reshape(shape)
        return name, arr
    if data_type == _ONNX_INT64:
        if raw_data is not None:
            if len(raw_data) != expected_elems * 8:
                raise ValueError(f"TensorProto {name!r} raw int64 byte length mismatch")
            arr = np.frombuffer(raw_data, dtype="<i8").reshape(shape).astype(np.int64, copy=True)
        else:
            if len(int64_data) != expected_elems:
                raise ValueError(f"TensorProto {name!r} int64_data length mismatch")
            arr = np.asarray(int64_data, dtype=np.int64).reshape(shape)
        return name, arr
    return name, np.empty(0, dtype=np.float32)


def _parse_attribute_proto(buf: memoryview) -> tuple[str, dict[str, Any]]:
    name = ""
    info: dict[str, Any] = {}
    ints: list[int] = []
    for field_no, wire_type, val in _iter_proto_fields(buf):
        if field_no == 1:  # name
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for AttributeProto.name")
            name = bytes(val).decode("utf-8")
        elif field_no == 3:  # i
            if wire_type != 0:
                raise ValueError(f"Unexpected wire type {wire_type} for AttributeProto.i")
            info["i"] = _to_signed_i64(val)
        elif field_no == 4:  # s
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for AttributeProto.s")
            info["s"] = bytes(val)
        elif field_no == 6:  # g (GraphProto)
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for AttributeProto.g")
            info["g"] = val
        elif field_no == 8:  # ints
            if wire_type == 2:
                ints.extend(_parse_packed_varints(val))
            elif wire_type == 0:
                ints.append(_to_signed_i64(val))
            else:
                raise ValueError(f"Unexpected wire type {wire_type} for AttributeProto.ints")
    if ints:
        info["ints"] = ints
    return name, info


@dataclass(frozen=True)
class _ConvLayer:
    # Pre-transposed weights: (K, C_in, C_out) flattened to (K * C_in, C_out)
    weight_col: np.ndarray
    bias: np.ndarray
    kernel_size: int
    stride: int
    pad_left: int
    pad_right: int


@dataclass(frozen=True)
class _SileroBranchWeights:
    pad_right: int
    stft_basis_t: np.ndarray  # (filter_len, 2 * n_bins)
    stft_window: int
    stft_stride: int
    n_bins: int
    encoder_convs: tuple[_ConvLayer, ...]
    lstm_w_t: np.ndarray  # (in_dim, 4 * hidden)
    lstm_r_t: np.ndarray  # (hidden, 4 * hidden)
    lstm_bias: np.ndarray  # (4 * hidden,)
    hidden_size: int
    dec_weight: np.ndarray  # (hidden,)
    dec_bias: float


def _parse_branch_graph(graph_buf: memoryview) -> _SileroBranchWeights:
    inits: dict[str, np.ndarray] = {}
    conv_nodes: list[tuple[list[str], dict[str, Any]]] = []
    op_counts: dict[str, int] = {}
    pad_right: int | None = None
    lstm_inputs: list[str] | None = None
    lstm_hidden = 128

    for field_no, wire_type, val in _iter_proto_fields(graph_buf):
        if field_no == 5:  # initializer TensorProto
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for GraphProto.initializer")
            t_name, t_arr = _parse_tensor_proto(val)
            if t_name:
                inits[t_name] = t_arr
        elif field_no == 1:  # node NodeProto
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for GraphProto.node")
            op_type = ""
            inputs: list[str] = []
            attrs: dict[str, Any] = {}
            for n_fn, n_wt, n_val in _iter_proto_fields(val):
                if n_fn == 1:
                    if n_wt != 2:
                        raise ValueError(f"Unexpected wire type {n_wt} for NodeProto.input")
                    inputs.append(bytes(n_val).decode("utf-8"))
                elif n_fn == 4:
                    if n_wt != 2:
                        raise ValueError(f"Unexpected wire type {n_wt} for NodeProto.op_type")
                    op_type = bytes(n_val).decode("utf-8")
                elif n_fn == 5:
                    if n_wt != 2:
                        raise ValueError(f"Unexpected wire type {n_wt} for NodeProto.attribute")
                    a_name, a_info = _parse_attribute_proto(n_val)
                    attrs[a_name] = a_info
            if op_type:
                op_counts[op_type] = op_counts.get(op_type, 0) + 1
            if op_type == "Conv":
                conv_nodes.append((inputs, attrs))
            elif op_type == "Pad" and len(inputs) >= 2:
                # Resolve reflect pad right-width from initializer once all initializers are read.
                pad_name = inputs[1]
                attrs["_pad_input"] = pad_name
                conv_nodes.append((["__PAD__", pad_name], attrs))
            elif op_type == "LSTM":
                lstm_inputs = inputs
                if "hidden_size" in attrs and "i" in attrs["hidden_size"]:
                    lstm_hidden = int(attrs["hidden_size"]["i"])

    if op_counts != _EXPECTED_BRANCH_OPS:
        raise ValueError(
            "ONNX branch operators do not match supported Silero VAD v5/v6 graph"
        )

    # Resolve Pad node right-padding width
    real_convs: list[tuple[list[str], dict[str, Any]]] = []
    for inputs, attrs in conv_nodes:
        if inputs and inputs[0] == "__PAD__":
            pad_arr = inits.get(inputs[1])
            if pad_arr is None or pad_arr.size < 4:
                raise ValueError("Silero ONNX reflect pad tensor missing")
            pad_right = int(pad_arr.reshape(-1)[3])
        else:
            real_convs.append((inputs, attrs))

    if pad_right is None or pad_right < 0:
        raise ValueError(f"Silero ONNX Pad node missing or invalid: {pad_right}")

    # Classify Conv nodes: STFT, encoder.0..3, decoder.decoder.2
    stft_basis: np.ndarray | None = None
    stft_stride = 0
    encoder_map: dict[int, tuple[_ConvLayer, int, int]] = {}
    dec_weight: np.ndarray | None = None
    dec_bias: float | None = None

    for inputs, attrs in real_convs:
        if len(inputs) < 2:
            raise ValueError("Conv node missing weight input")
        w_name = inputs[1]
        w = inits.get(w_name)
        if w is None:
            raise ValueError(f"Missing Conv weight initializer: {w_name}")
        strides = attrs.get("strides", {}).get("ints", [1])
        pads = attrs.get("pads", {}).get("ints", [0, 0])
        dilations = attrs.get("dilations", {}).get("ints", [1])
        group = int(attrs.get("group", {}).get("i", 1))
        if group != 1 or dilations != [1] or not strides:
            raise ValueError(f"Unsupported Conv attrs on {w_name}: group={group} dilations={dilations}")
        stride = int(strides[0])
        pad_left = int(pads[0]) if pads else 0
        pad_r = int(pads[1]) if len(pads) > 1 else pad_left
        if stride <= 0 or pad_left < 0 or pad_r < 0:
            raise ValueError(
                f"Invalid Conv stride/pad on {w_name}: stride={stride} pads=({pad_left},{pad_r})"
            )

        if w_name.endswith("stft.forward_basis_buffer"):
            if w.ndim != 3 or w.shape[1] != 1 or w.shape[0] <= 0 or w.shape[0] % 2 != 0 or w.shape[2] <= 0:
                raise ValueError(f"Unexpected STFT basis shape: {w.shape}")
            stft_basis = w[:, 0, :]  # (2*n_bins, window)
            stft_stride = stride
        elif "encoder." in w_name and w_name.endswith(".reparam_conv.weight"):
            # Extract encoder stage index (0..3)
            after = w_name.split("encoder.", 1)[1]
            idx = int(after.split(".", 1)[0])
            if idx < 0 or idx >= 4 or idx in encoder_map:
                raise ValueError(f"Unexpected encoder conv stage {idx} in {w_name}")
            b = inits.get(inputs[2]) if len(inputs) >= 3 else np.zeros(w.shape[0], dtype=np.float32)
            if b is None or w.ndim != 3 or w.shape[0] <= 0 or w.shape[1] <= 0 or w.shape[2] <= 0:
                raise ValueError(f"Invalid encoder conv {w_name}")
            c_out, c_in, k = w.shape
            # Map (C_out, C_in, K) -> (K, C_in, C_out) -> (K * C_in, C_out) for channel-last GEMM
            w_col = np.ascontiguousarray(w.transpose(2, 1, 0).reshape(k * c_in, c_out))
            encoder_map[idx] = (
                _ConvLayer(
                    weight_col=w_col,
                    bias=np.ascontiguousarray(b.reshape(-1), dtype=np.float32),
                    kernel_size=k,
                    stride=stride,
                    pad_left=pad_left,
                    pad_right=pad_r,
                ),
                c_in,
                c_out,
            )
        elif w_name.endswith("decoder.decoder.2.weight"):
            b = inits.get(inputs[2]) if len(inputs) >= 3 else np.zeros(1, dtype=np.float32)
            if b is None or w.shape != (1, lstm_hidden, 1) or stride != 1 or pad_left != 0 or pad_r != 0:
                raise ValueError(f"Unexpected decoder head shape/attrs: {w.shape}")
            dec_weight = np.ascontiguousarray(w.reshape(lstm_hidden), dtype=np.float32)
            dec_bias = float(b.reshape(-1)[0])
        else:
            raise ValueError(f"Unexpected Conv weight in Silero graph: {w_name}")

    if stft_basis is None or stft_stride <= 0 or len(encoder_map) != 4 or dec_weight is None or dec_bias is None:
        raise ValueError("ONNX graph does not match Silero VAD v5/v6 architecture")
    if lstm_hidden <= 0 or lstm_inputs is None or len(lstm_inputs) < 4:
        raise ValueError("Silero ONNX LSTM node missing or invalid")

    n_bins = stft_basis.shape[0] // 2
    stft_window = stft_basis.shape[1]
    expected_c_in = n_bins
    ordered_convs: list[_ConvLayer] = []
    for i in range(4):
        layer, c_in, c_out = encoder_map[i]
        if c_in != expected_c_in:
            raise ValueError(f"Encoder stage {i} channel mismatch: expected {expected_c_in}, got {c_in}")
        expected_c_in = c_out
        ordered_convs.append(layer)
    if expected_c_in != lstm_hidden:
        raise ValueError(f"Encoder output channels {expected_c_in} != LSTM hidden size {lstm_hidden}")

    lstm_w = inits.get(lstm_inputs[1])
    lstm_r = inits.get(lstm_inputs[2])
    lstm_b = inits.get(lstm_inputs[3])
    if lstm_w is None or lstm_r is None or lstm_b is None:
        raise ValueError("Silero ONNX LSTM initializers missing")
    if lstm_w.shape != (1, 4 * lstm_hidden, lstm_hidden) or lstm_r.shape != (1, 4 * lstm_hidden, lstm_hidden):
        raise ValueError(f"Unexpected LSTM weight shapes: W={lstm_w.shape}, R={lstm_r.shape}")
    if lstm_b.shape != (1, 8 * lstm_hidden):
        raise ValueError(f"Unexpected LSTM bias shape: {lstm_b.shape}")

    encoder_convs = tuple(ordered_convs)

    return _SileroBranchWeights(
        pad_right=pad_right,
        stft_basis_t=np.ascontiguousarray(stft_basis.T, dtype=np.float32),
        stft_window=stft_window,
        stft_stride=stft_stride,
        n_bins=n_bins,
        encoder_convs=encoder_convs,
        lstm_w_t=np.ascontiguousarray(lstm_w[0].T, dtype=np.float32),
        lstm_r_t=np.ascontiguousarray(lstm_r[0].T, dtype=np.float32),
        lstm_bias=np.ascontiguousarray(
            lstm_b[0, : 4 * lstm_hidden] + lstm_b[0, 4 * lstm_hidden :],
            dtype=np.float32,
        ),
        hidden_size=lstm_hidden,
        dec_weight=dec_weight,
        dec_bias=dec_bias,
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _conv1d_relu(x: np.ndarray, layer: _ConvLayer) -> np.ndarray:
    """1D convolution + ReLU on channel-last tensor ``x`` of shape ``(B, T, C_in)``."""
    bsz, t_in, c_in = x.shape
    pl = layer.pad_left
    pr = layer.pad_right
    k = layer.kernel_size
    s = layer.stride
    if k <= 0 or s <= 0 or pl < 0 or pr < 0:
        raise ValueError(f"Invalid Conv1D parameters: k={k} s={s} pad=({pl},{pr})")

    if pl or pr:
        xp = np.zeros((bsz, t_in + pl + pr, c_in), dtype=np.float32)
        xp[:, pl : pl + t_in, :] = x
    else:
        xp = x

    t_pad = xp.shape[1]
    if t_pad < k:
        raise ValueError(f"Conv1D input length {t_pad} smaller than kernel {k}")
    t_out = (t_pad - k) // s + 1
    end = (t_out - 1) * s + 1

    if k == 3:
        # Fast-path for Silero's 3-tap encoder convolutions (avoids generic stride view copy overhead).
        cols = np.concatenate(
            (xp[:, 0:end:s, :], xp[:, 1 : end + 1 : s, :], xp[:, 2 : end + 2 : s, :]),
            axis=-1,
        )
    else:
        cols = np.concatenate(
            tuple(xp[:, offset : end + offset : s, :] for offset in range(k)),
            axis=-1,
        )

    out = cols @ layer.weight_col + layer.bias
    np.maximum(out, 0.0, out=out)
    return out


def _run_branch(
    branch: _SileroBranchWeights,
    x: np.ndarray,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one Silero VAD branch (16 kHz or 8 kHz) on pure CPU NumPy."""
    x_2d = np.asarray(x, dtype=np.float32)
    if x_2d.ndim == 1:
        x_2d = x_2d[None, :]
    if x_2d.ndim != 2 or x_2d.shape[0] <= 0 or x_2d.shape[1] <= 0:
        raise ValueError(f"Invalid Silero input shape: {x_2d.shape}")
    bsz, seq_len = x_2d.shape

    # 1. Right reflect-padding (ONNX Pad mode="reflect" does not repeat the boundary sample).
    pr = branch.pad_right
    if pr > 0:
        if seq_len < 2:
            raise ValueError(f"Input length {seq_len} too short for reflect padding")
        if seq_len > pr + 1:
            padded = np.concatenate((x_2d, x_2d[:, -2 : -2 - pr : -1]), axis=1)
        else:
            padded = np.pad(x_2d, ((0, 0), (0, pr)), mode="reflect")
    else:
        padded = x_2d

    # 2. STFT magnitude via 1D strided dot-product against forward_basis_buffer.
    win = branch.stft_window
    hop = branch.stft_stride
    if win <= 0 or hop <= 0 or padded.shape[1] < win:
        raise ValueError(
            f"Invalid STFT frame geometry: padded={padded.shape[1]} win={win} hop={hop}"
        )
    n_frames = (padded.shape[1] - win) // hop + 1
    # Build contiguous (B, n_frames, win) view with zero-copy strides before BLAS GEMM.
    s_b, s_t = padded.strides
    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=(bsz, n_frames, win),
        strides=(s_b, s_t * hop, s_t),
    )
    spec = windows @ branch.stft_basis_t  # (B, n_frames, 2 * n_bins)
    nb = branch.n_bins
    real = spec[:, :, :nb]
    imag = spec[:, :, nb:]
    feat = np.sqrt(real * real + imag * imag)  # (B, n_frames, n_bins)

    # 3. 4-stage Conv1D + ReLU encoder
    for layer in branch.encoder_convs:
        feat = _conv1d_relu(feat, layer)

    # 4. Single-layer unidirectional LSTM (ONNX IOFC gate ordering)
    st = np.asarray(state, dtype=np.float32)
    hdim = branch.hidden_size
    if st.shape != (2, bsz, hdim):
        raise ValueError(f"Unexpected Silero LSTM state shape: {st.shape}, expected {(2, bsz, hdim)}")
    h = st[0].copy()  # (B, hidden)
    c = st[1].copy()  # (B, hidden)
    t_steps = feat.shape[1]
    if t_steps <= 0:
        raise ValueError(f"Unexpected empty encoder output length: {t_steps}")

    if t_steps == 1:
        gates = feat[:, 0, :] @ branch.lstm_w_t + h @ branch.lstm_r_t + branch.lstm_bias
        i_gate = _sigmoid(gates[:, :hdim])
        o_gate = _sigmoid(gates[:, hdim : 2 * hdim])
        f_gate = _sigmoid(gates[:, 2 * hdim : 3 * hdim])
        g_gate = np.tanh(gates[:, 3 * hdim :])
        c = f_gate * c + i_gate * g_gate
        h = o_gate * np.tanh(c)

        # 5. ReLU -> 1x1 Conv -> Sigmoid
        logit = np.maximum(h, 0.0) @ branch.dec_weight + branch.dec_bias
        prob = _sigmoid(logit).reshape(bsz, 1).astype(np.float32, copy=False)
    else:
        h_steps = np.empty((bsz, t_steps, hdim), dtype=np.float32)
        for t in range(t_steps):
            gates = feat[:, t, :] @ branch.lstm_w_t + h @ branch.lstm_r_t + branch.lstm_bias
            i_gate = _sigmoid(gates[:, :hdim])
            o_gate = _sigmoid(gates[:, hdim : 2 * hdim])
            f_gate = _sigmoid(gates[:, 2 * hdim : 3 * hdim])
            g_gate = np.tanh(gates[:, 3 * hdim :])
            c = f_gate * c + i_gate * g_gate
            h = o_gate * np.tanh(c)
            h_steps[:, t, :] = h
        logits = np.maximum(h_steps, 0.0) @ branch.dec_weight + branch.dec_bias  # (B, T)
        prob = _sigmoid(logits).mean(axis=1, keepdims=True).astype(np.float32, copy=False)

    next_state = np.stack((h, c), axis=0).astype(np.float32, copy=False)
    return prob, next_state


class SileroNumpySession:
    """Drop-in CPU-only NumPy inference session for verified Silero VAD v5/v6 ``.onnx`` files."""

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        size = path.stat().st_size
        if size <= 0 or size > _MAX_SILERO_ONNX_BYTES:
            raise ValueError(
                f"ONNX model {path.name} size {size} exceeds supported Silero VAD bounds"
            )
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in SUPPORTED_SILERO_ONNX_SHA256:
            raise ValueError(
                f"Unverified Silero ONNX model {path.name} (sha256={digest[:16]}...) "
                "is not supported by the fixed pure-NumPy runtime"
            )
        view = memoryview(raw)

        top_graph: memoryview | None = None
        for field_no, wire_type, val in _iter_proto_fields(view):
            if field_no == 7:  # ModelProto.graph
                if wire_type != 2:
                    raise ValueError(f"Unexpected wire type {wire_type} for ModelProto.graph")
                top_graph = val
        if top_graph is None:
            raise ValueError(f"ONNX ModelProto graph missing in {path}")

        then_buf: memoryview | None = None
        else_buf: memoryview | None = None
        for field_no, wire_type, val in _iter_proto_fields(top_graph):
            if field_no != 1:  # GraphProto.node
                continue
            if wire_type != 2:
                raise ValueError(f"Unexpected wire type {wire_type} for GraphProto.node")
            op_type = ""
            branch_attrs: dict[str, memoryview] = {}
            for n_fn, n_wt, n_val in _iter_proto_fields(val):
                if n_fn == 4:
                    if n_wt != 2:
                        raise ValueError(f"Unexpected wire type {n_wt} for NodeProto.op_type")
                    op_type = bytes(n_val).decode("utf-8")
                elif n_fn == 5:
                    if n_wt != 2:
                        raise ValueError(f"Unexpected wire type {n_wt} for NodeProto.attribute")
                    a_name, a_info = _parse_attribute_proto(n_val)
                    if "g" in a_info:
                        branch_attrs[a_name] = a_info["g"]
            if op_type == "If" and "then_branch" in branch_attrs and "else_branch" in branch_attrs:
                then_buf = branch_attrs["then_branch"]
                else_buf = branch_attrs["else_branch"]
                break

        if then_buf is None or else_buf is None:
            raise ValueError(f"Top-level 16k/8k If branches missing in {path}")

        self._branch_16k = _parse_branch_graph(then_buf)
        self._branch_8k = _parse_branch_graph(else_buf)

    def run(
        self,
        _output_names: Any,
        inputs: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        sr = int(np.asarray(inputs["sr"]).reshape(-1)[0])
        if sr == 16_000:
            branch = self._branch_16k
        elif sr == 8_000:
            branch = self._branch_8k
        else:
            raise ValueError(f"SileroNumpySession only supports 8000/16000 Hz, got {sr}")
        return _run_branch(branch, inputs["input"], inputs["state"])
