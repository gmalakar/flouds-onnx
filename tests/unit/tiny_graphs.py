# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""Tiny real ONNX graphs for the task tests, written as protobuf bytes so the tests
need neither the ``onnx`` package nor torch (CI installs only ``.[dev]``)."""
from __future__ import annotations

import struct
from typing import Any, Iterable, List

FLOAT, INT64 = 1, 7
SCALE = [1.0, 2.0, 3.0, 4.0]


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _bytes(field: int, value: bytes) -> bytes:
    return _key(field, 2) + _varint(len(value)) + value


def _str(field: int, value: str) -> bytes:
    return _bytes(field, value.encode("utf-8"))


def _int_attr(name: str, value: int) -> bytes:
    return _bytes(5, _str(1, name) + _int(3, value) + _int(20, 2))  # AttributeProto INT


def _node(op: str, inputs: Iterable[str], outputs: Iterable[str], attrs: bytes = b"") -> bytes:
    name = f"{op}_{'_'.join(outputs)}"
    body = b"".join(_str(1, i) for i in inputs) + b"".join(_str(2, o) for o in outputs)
    return _bytes(1, body + _str(3, name) + _str(4, op) + attrs)


def _int64s(name: str, dims: List[int], values: List[int]) -> bytes:
    raw = struct.pack(f"<{len(values)}q", *values)
    return _bytes(5, b"".join(_int(1, d) for d in dims) + _int(2, INT64) + _str(8, name) + _bytes(9, raw))


def _floats(name: str, dims: List[int], values: List[float]) -> bytes:
    raw = struct.pack(f"<{len(values)}f", *values)
    return _bytes(5, b"".join(_int(1, d) for d in dims) + _int(2, FLOAT) + _str(8, name) + _bytes(9, raw))


def _value_info(field: int, name: str, elem_type: int, dims: Iterable[Any]) -> bytes:
    shape = b"".join(_bytes(1, _int(1, d) if isinstance(d, int) else _str(2, str(d))) for d in dims)
    tensor_type = _int(1, elem_type) + _bytes(2, shape)
    return _bytes(field, _str(1, name) + _bytes(2, _bytes(1, tensor_type)))


def _model(graph_body: bytes) -> bytes:
    opset = _str(1, "") + _int(2, 13)
    return _int(1, 8) + _str(2, "flouds-tests") + _bytes(7, graph_body + _str(2, "tiny")) + _bytes(8, opset)


_IDS = _value_info(11, "input_ids", INT64, ["b", "s"])
_MASK = _value_info(11, "attention_mask", INT64, ["b", "s"])


def encoder(use_mask: bool = True) -> bytes:
    """last_hidden_state[b, s, 4] = (ids + mask) * [1, 2, 3, 4] (or ids * scale when
    *use_mask* is false; the mask input is still declared)."""
    nodes = _node("Cast", ["input_ids"], ["ids_f"], _int_attr("to", FLOAT))
    if use_mask:
        nodes += _node("Cast", ["attention_mask"], ["mask_f"], _int_attr("to", FLOAT))
        nodes += _node("Add", ["ids_f", "mask_f"], ["summed"])
        nodes += _node("Unsqueeze", ["summed", "axes"], ["expanded"])
    else:
        nodes += _node("Unsqueeze", ["ids_f", "axes"], ["expanded"])
    nodes += _node("Mul", ["expanded", "scale"], ["last_hidden_state"])
    inits = _int64s("axes", [1], [2]) + _floats("scale", [1, 1, 4], SCALE)
    out = _value_info(12, "last_hidden_state", FLOAT, ["b", "s", 4])
    return _model(nodes + inits + _IDS + _MASK + out)


def logits(width: int) -> bytes:
    """logits[b, width]: column j = sum(ids * mask) * (j + 1)."""
    nodes = _node("Mul", ["input_ids", "attention_mask"], ["masked"])
    nodes += _node("Cast", ["masked"], ["masked_f"], _int_attr("to", FLOAT))
    nodes += _node("ReduceSum", ["masked_f", "sum_axes"], ["total"], _int_attr("keepdims", 1))
    nodes += _node("Mul", ["total", "cols"], ["logits"])
    inits = _floats("cols", [1, width], [float(j + 1) for j in range(width)]) + _int64s("sum_axes", [1], [1])
    out = _value_info(12, "logits", FLOAT, ["b", width])
    return _model(nodes + inits + _IDS + _MASK + out)


def token_table(table: List[List[float]]) -> bytes:
    """tags[b, s, L] = table[input_ids] (Gather): fixed tag logits per token id, for
    token classification."""
    width = len(table[0])
    nodes = _node("Gather", ["table", "input_ids"], ["tags"])
    inits = _floats("table", [len(table), width], [v for row in table for v in row])
    out = _value_info(12, "tags", FLOAT, ["b", "s", width])
    return _model(nodes + inits + _IDS + out)
