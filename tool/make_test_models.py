# /// script
# requires-python = ">=3.12"
# dependencies = ["onnx==1.23.2"]
# ///
"""Writes the tiny models under test/models/.

    uv run tool/make_test_models.py

Opset 17 and IR version 8, so that both the CPU build (1.32) and the
DirectML build (1.24) load them.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

OUT = Path(__file__).resolve().parent.parent / "test" / "models"


def save(name: str, nodes, inputs, outputs, initializers=()) -> None:
    graph = helper.make_graph(nodes, name, inputs, outputs, list(initializers))
    model = helper.make_model(
        graph,
        producer_name="onnxruntime_ffi",
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    OUT.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT / f"{name}.onnx")


def vi(name: str, elem: int, shape):
    return helper.make_tensor_value_info(name, elem, shape)


F, I64, I32, F16, B = TensorProto.FLOAT, TensorProto.INT64, TensorProto.INT32, TensorProto.FLOAT16, TensorProto.BOOL

# c = a + b, with a free batch dimension.
save(
    "add",
    [helper.make_node("Add", ["a", "b"], ["c"])],
    [vi("a", F, ["batch", 3]), vi("b", F, ["batch", 3])],
    [vi("c", F, ["batch", 3])],
)

# y = x * 3 for int64.
save(
    "int64_mul",
    [helper.make_node("Mul", ["x", "three"], ["y"])],
    [vi("x", I64, [-1])],
    [vi("y", I64, [-1])],
    [helper.make_tensor("three", I64, [], [3])],
)

# positive = x > 0 (a bool output).
save(
    "greater",
    [helper.make_node("Greater", ["x", "zero"], ["positive"])],
    [vi("x", F, [-1])],
    [vi("positive", B, [-1])],
    [helper.make_tensor("zero", F, [], [0.0])],
)

# Several outputs of different types: sum, product (float), count (int32
# cast of the sum) and half (float16 cast of the product).
save(
    "multi",
    [
        helper.make_node("Add", ["a", "b"], ["sum"]),
        helper.make_node("Mul", ["a", "b"], ["product"]),
        helper.make_node("Cast", ["sum"], ["count"], to=I32),
        helper.make_node("Cast", ["product"], ["half"], to=F16),
    ],
    [vi("a", F, [2, 2]), vi("b", F, [2, 2])],
    [vi("sum", F, [2, 2]), vi("product", F, [2, 2]), vi("count", I32, [2, 2]), vi("half", F16, [2, 2])],
)

# float16 and int32 inputs: y = float(x) + float(n).
save(
    "cast",
    [
        helper.make_node("Cast", ["x"], ["xf"], to=F),
        helper.make_node("Cast", ["n"], ["nf"], to=F),
        helper.make_node("Add", ["xf", "nf"], ["y"]),
    ],
    [vi("x", F16, [3]), vi("n", I32, [3])],
    [vi("y", F, [3])],
)

for path in sorted(OUT.glob("*.onnx")):
    print(f"{path.name}: {path.stat().st_size} bytes")

# A small zip archive for the hook's ranged extraction test: one stored and
# one deflated entry, behind enough padding that the central directory is not
# in the first range read.
import zipfile  # noqa: E402

archive = OUT.parent / "fixtures" / "archive.zip"
archive.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(archive, "w") as z:
    z.writestr("padding.bin", bytes(range(256)) * 400, compress_type=zipfile.ZIP_STORED)
    z.writestr("dir/stored.txt", b"stored entry\n" * 10, compress_type=zipfile.ZIP_STORED)
    z.writestr("dir/deflated.txt", b"deflated entry\n" * 1000, compress_type=zipfile.ZIP_DEFLATED)
print(f"{archive.name}: {archive.stat().st_size} bytes")
