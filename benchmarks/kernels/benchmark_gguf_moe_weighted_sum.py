# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Benchmark GGUF MoE Q8 weighted-down with real expert weights."""

import json
import statistics

import torch
from gguf import GGUFReader

from vllm import _custom_ops as ops

DEFAULT_TENSOR = "blk.16.ffn_down_exps.weight"


def _load_weight(
    model: str, name: str, row_limit: int | None
) -> tuple[torch.Tensor, int, int, int]:
    reader = GGUFReader(model)
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise ValueError(f"GGUF tensor not found: {name}")
    if len(tensor.shape) != 3:
        raise ValueError(f"Expected [experts, rows, packed_cols], got {tensor.shape}")

    col, rows, experts = (int(dim) for dim in tensor.shape)
    weight = torch.from_numpy(tensor.data.copy()).to("cuda").contiguous()
    if row_limit is not None:
        if row_limit <= 0 or row_limit > rows:
            raise ValueError(f"Invalid row limit {row_limit} for {rows} rows")
        rows = row_limit
        weight = weight[:, :rows].contiguous()
    return weight, int(tensor.tensor_type), rows, col


def _measure_us(fn, warmup: int, iterations: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
    return samples


def _run(args) -> None:
    if args.warmup < 0 or min(args.iterations, args.repeats) < 1:
        raise ValueError("Invalid warmup, iteration or repeat count")
    if args.topk < 1 or args.tokens < 1:
        raise ValueError("topk and tokens must be positive")
    if args.topk > 8:
        raise ValueError("The model's routing top-k is at most 8")

    torch.manual_seed(args.seed)
    weight, quant_type, rows, cols = _load_weight(
        args.model, args.tensor, args.row_limit
    )
    if quant_type not in {13, 14}:
        raise ValueError(f"Expected Q5_K or Q6_K weights, got GGUF type {quant_type}")
    if args.row_limit is None and rows != args.expected_rows:
        raise ValueError(f"Unexpected output width {rows}")
    if cols != args.expected_cols:
        raise ValueError(f"Unexpected reduction width {cols}")
    if weight.shape[0] < args.topk:
        raise ValueError("The selected tensor has fewer experts than top-k")

    activation = torch.randn(
        (args.tokens * args.topk, cols), dtype=torch.float16, device="cuda"
    )
    quantized = ops.ggml_quantize_row_q8_1(activation)
    expert_ids = torch.arange(args.topk, dtype=torch.int32, device="cuda")
    expert_ids = expert_ids.expand(args.tokens, args.topk).contiguous()
    if args.route == "hot":
        expert_ids.fill_(0)
    elif args.route == "random":
        expert_ids.random_(0, weight.shape[0])
    elif args.route == "inactive":
        expert_ids[:, -1] = -1
    weights = torch.rand((args.tokens, args.topk), device="cuda")
    output = torch.empty((args.tokens, rows), dtype=torch.float16, device="cuda")

    def weighted_sum() -> None:
        ops.ggml_moe_q8_vec_weighted_sum_out(
            quantized,
            weight,
            expert_ids,
            weights,
            output,
            args.topk,
            quant_type,
            rows,
            args.tokens,
            cols,
        )

    weighted_sum()
    torch.accelerator.synchronize()
    samples = _measure_us(weighted_sum, args.warmup, args.iterations, args.repeats)

    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_properties(0).gcnArchName,
                "model": args.model,
                "tensor": args.tensor,
                "gguf_type": quant_type,
                "tokens": args.tokens,
                "topk": args.topk,
                "rows": rows,
                "cols": cols,
                "route": args.route,
                "iterations": args.iterations,
                "repeats": args.repeats,
                "samples_us": samples,
                "median_us": statistics.median(samples),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="GGUF file containing the tensor"
    )
    parser.add_argument("--tensor", default=DEFAULT_TENSOR)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument(
        "--route",
        choices=("unique", "hot", "random", "inactive"),
        default="unique",
    )
    parser.add_argument("--expected-rows", type=int, default=2048)
    parser.add_argument("--expected-cols", type=int, default=512)
    parser.add_argument("--row-limit", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    _run(parser.parse_args())
