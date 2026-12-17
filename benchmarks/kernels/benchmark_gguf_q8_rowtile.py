# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Benchmark gfx906 Q8_0 x Q8_1 MMVQ row-tile variants.

Examples::

    python benchmarks/kernels/benchmark_gguf_q8_rowtile.py \
        --model model.gguf --row-tile 4 --tensor blk.11.attn_q.weight
    python benchmarks/kernels/benchmark_gguf_q8_rowtile.py \
        --model model.gguf --row-tile 2 --tensor blk.0.attn_qkv_gate.weight \
        --row-start 8192 --row-limit 4096

Run a separate process for each row-tile value because the native dispatch
reads that setting once. The M=1 specialization only affects batch size one.
`--m1-specialize both` interleaves its on/off measurements for that batch.
"""

import argparse
import json
import os
import statistics
from dataclasses import dataclass

import numpy as np
import torch
from gguf import GGUFReader

from vllm import _custom_ops as ops

DEFAULT_CASES = (
    ("blk.11.attn_q.weight", 0, None),
    ("blk.0.attn_qkv_gate.weight", 0, 8192),
    ("blk.0.attn_qkv_gate.weight", 8192, 4096),
    ("blk.11.attn_output.weight", 0, None),
    ("blk.0.ffn_down_shexp.weight", 0, None),
)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    row: int
    col: int
    qweight: torch.Tensor


def _load_spec(
    reader: GGUFReader,
    name: str,
    row_start: int,
    row_limit: int | None,
) -> TensorSpec:
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise ValueError(f"Tensor not found in GGUF file: {name}")
    if tensor.tensor_type.name != "Q8_0":
        raise ValueError(f"{name} is {tensor.tensor_type.name}, expected Q8_0")

    shape = tuple(int(dim) for dim in tensor.shape)
    if len(shape) != 2:
        raise ValueError(f"{name} has non-matrix shape {shape}")
    col, row = shape
    if tensor.data.ndim != 2 or tensor.data.shape[0] != row:
        raise ValueError(
            f"{name} has GGUF shape {shape} and data shape {tensor.data.shape}"
        )
    if row_start < 0 or row_start >= row:
        raise ValueError(f"row start {row_start} is outside {name} with {row} rows")

    selected_rows = row - row_start if row_limit is None else row_limit
    if selected_rows <= 0 or row_start + selected_rows > row:
        raise ValueError(
            f"row range [{row_start}, {row_start + selected_rows}) exceeds "
            f"{name} with {row} rows"
        )

    packed_weight = torch.tensor(tensor.data, device="cuda").contiguous()
    qweight = packed_weight[row_start : row_start + selected_rows].contiguous()
    return TensorSpec(
        name=name,
        row=selected_rows,
        col=col,
        qweight=qweight,
    )


def _measure_us(fn, warmup_iters: int, iters: int, repeats: int) -> list[float]:
    for _ in range(warmup_iters):
        fn()
    torch.accelerator.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iters)
    return samples


def _measure_m1_pair_us(
    fn,
    warmup_iters: int,
    iters: int,
    repeats: int,
) -> dict[str, list[float]]:
    samples = {"0": [], "1": []}
    for variant in ("0", "1"):
        os.environ["VLLM_GGUF_Q8_0_M1_SPECIALIZE"] = variant
        for _ in range(warmup_iters):
            fn()
    torch.accelerator.synchronize()

    for repeat in range(repeats):
        order = ("0", "1") if repeat % 2 == 0 else ("1", "0")
        for variant in order:
            os.environ["VLLM_GGUF_Q8_0_M1_SPECIALIZE"] = variant
            torch.accelerator.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            end.synchronize()
            samples[variant].append(start.elapsed_time(end) * 1000 / iters)

    os.environ["VLLM_GGUF_Q8_0_M1_SPECIALIZE"] = "0"
    return samples


def _q8_mmvq_reference(
    qweight: torch.Tensor,
    quant_x: torch.Tensor,
    cols: int,
) -> torch.Tensor:
    batch = quant_x.shape[0]
    blocks = quant_x.cpu().view(torch.uint8).reshape(batch, -1, 36)
    scales = blocks[..., :4].contiguous().view(torch.float16).double()
    values = blocks[..., 4:].contiguous().view(torch.int8).double()
    dequantized_x = (scales[..., :1] * values).reshape(batch, -1)[:, :cols]
    raw_weight = qweight.cpu().numpy()
    dequantized_weight = torch.from_numpy(gguf_dequantize_q8_0(raw_weight)).double()
    return dequantized_x @ dequantized_weight.T


def gguf_dequantize_q8_0(raw_weight: np.ndarray) -> np.ndarray:
    from gguf import GGMLQuantizationType, dequantize

    return dequantize(raw_weight, GGMLQuantizationType.Q8_0)


def _profile_kernel_names(fn) -> list[str]:
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        fn()
        torch.accelerator.synchronize()
    return [
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]


def _benchmark_spec(spec: TensorSpec, args: argparse.Namespace) -> None:
    dtype = torch.float16
    for batch_size in args.batch_sizes:
        x = torch.randn((batch_size, spec.col), dtype=dtype, device="cuda")
        quant_x = ops.ggml_quantize_row_q8_1(x)
        quantized_output = torch.empty(
            (batch_size, spec.row), dtype=dtype, device="cuda"
        )

        def quantize(x=x, quant_x=quant_x):
            ops.ggml_quantize_row_q8_1_out(x, quant_x)

        def mmvq(
            qweight=spec.qweight,
            quant_x=quant_x,
            quantized_output=quantized_output,
            nrows=spec.row,
            ncols=spec.col,
        ):
            ops.ggml_mul_mat_vec_q8_out(
                qweight,
                quant_x,
                quantized_output,
                8,
                nrows,
                ncols,
            )

        def total():
            quantize()
            mmvq()

        def mmq_total(qweight=spec.qweight, x=x, nrows=spec.row):
            ops.ggml_mul_mat_a8(qweight, x, 8, nrows)

        quantize()
        reference = _q8_mmvq_reference(spec.qweight, quant_x, spec.col)
        dispatch_names: dict[str, list[str]] = {}
        if batch_size == 1 and args.m1_specialize == "both":
            for variant in ("0", "1"):
                os.environ["VLLM_GGUF_Q8_0_M1_SPECIALIZE"] = variant
                dispatch_names[variant] = _profile_kernel_names(mmvq)
                torch.testing.assert_close(
                    quantized_output.cpu().double(), reference, atol=0.03, rtol=0.01
                )
        else:
            variant = "0" if args.m1_specialize == "both" else args.m1_specialize
            os.environ["VLLM_GGUF_Q8_0_M1_SPECIALIZE"] = variant
            dispatch_names[variant] = _profile_kernel_names(mmvq)
            torch.testing.assert_close(
                quantized_output.cpu().double(), reference, atol=0.03, rtol=0.01
            )

        for names in dispatch_names.values():
            row_tile_kernel = any(
                f"mul_mat_vec_q8_0_q8_1_row_tile<c10::Half, {args.row_tile}, " in name
                for name in names
            )
            if args.row_tile > 0 and batch_size <= 4 and spec.row >= 2048:
                assert row_tile_kernel, names
            else:
                assert any(
                    "mul_mat_vec_q<c10::Half, 32, 8, block_q8_0" in name
                    for name in names
                ), names

        quantize_samples = _measure_us(
            quantize, args.warmup_iters, args.iters, args.repeat
        )
        mmq_total_samples = _measure_us(
            mmq_total, args.warmup_iters, args.iters, args.repeat
        )
        if batch_size == 1 and args.m1_specialize == "both":
            mmvq_samples = _measure_m1_pair_us(
                mmvq, args.warmup_iters, args.iters, args.repeat
            )
            total_samples = _measure_m1_pair_us(
                total, args.warmup_iters, args.iters, args.repeat
            )
            variants = ("0", "1")
        else:
            variant = "0" if args.m1_specialize == "both" else args.m1_specialize
            os.environ["VLLM_GGUF_Q8_0_M1_SPECIALIZE"] = variant
            mmvq_samples = {
                variant: _measure_us(mmvq, args.warmup_iters, args.iters, args.repeat)
            }
            total_samples = {
                variant: _measure_us(total, args.warmup_iters, args.iters, args.repeat)
            }
            variants = (variant,)

        for variant in variants:
            timings = {
                "quantize_us": quantize_samples,
                "mmvq_us": mmvq_samples[variant],
                "total_us": total_samples[variant],
                "mmq_total_us": mmq_total_samples,
            }
            record = {
                "tensor": spec.name,
                "rows": spec.row,
                "cols": spec.col,
                "batch_size": batch_size,
                "row_tile": args.row_tile,
                "m1_specialize": variant,
                "samples": timings,
                "median_us": {
                    name: statistics.median(values) for name, values in timings.items()
                },
                "dispatch_kernels": dispatch_names[variant],
            }
            print(json.dumps(record, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="GGUF file containing the tensors"
    )
    parser.add_argument(
        "--tensor",
        action="append",
        help="GGUF Q8_0 tensor name. May be passed more than once.",
    )
    parser.add_argument(
        "--row-start",
        type=int,
        default=0,
        help="First output row to benchmark in each selected tensor.",
    )
    parser.add_argument(
        "--row-limit",
        type=int,
        help="Number of output rows to benchmark after --row-start.",
    )
    parser.add_argument("--row-tile", type=int, choices=(0, 2, 4), default=4)
    parser.add_argument("--m1-specialize", choices=("0", "1", "both"), default="0")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=list(range(1, 9)),
    )
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    if args.row_start < 0:
        parser.error("--row-start must be non-negative")
    if any(batch < 1 or batch > 8 for batch in args.batch_sizes):
        parser.error("--batch-sizes values must be in [1, 8]")
    if min(args.warmup_iters, args.iters, args.repeat) <= 0:
        parser.error("iteration and repeat counts must be positive")

    os.environ["VLLM_GGUF_Q8_0_ROW_TILE"] = str(args.row_tile)
    os.environ["VLLM_GGUF_Q8_0_ROW_TILE_MIN_ROWS"] = "2048"
    os.environ["VLLM_GGUF_Q8_0_M1_SPECIALIZE"] = (
        "0" if args.m1_specialize == "both" else args.m1_specialize
    )

    if torch.accelerator.device_count() != 1:
        raise RuntimeError("Run with exactly one visible GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not arch.startswith("gfx906"):
        raise RuntimeError(f"This benchmark targets gfx906, got {arch}")

    cases = (
        [(name, args.row_start, args.row_limit) for name in args.tensor]
        if args.tensor is not None
        else DEFAULT_CASES
    )
    reader = GGUFReader(args.model)
    print(
        json.dumps(
            {
                "model": args.model,
                "device": arch,
                "row_tile": args.row_tile,
                "m1_specialize": args.m1_specialize,
                "batch_sizes": args.batch_sizes,
                "warmup_iters": args.warmup_iters,
                "iters": args.iters,
                "repeat": args.repeat,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    for name, row_start, row_limit in cases:
        spec = _load_spec(reader, name, row_start, row_limit)
        _benchmark_spec(spec, args)


if __name__ == "__main__":
    main()
