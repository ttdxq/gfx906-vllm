# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage unquantized encoder matrices for memory-constrained inference."""

from collections import Counter
from collections.abc import Iterator
from copy import copy
from itertools import chain

from torch import nn

from vllm import envs
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.offloader.host_staging import (
    host_staging_available,
    stage_weight,
    storage_key,
)


def _encoder_linear_layers(
    model: nn.Module, draft_model: nn.Module | None
) -> Iterator[nn.Module]:
    towers = getattr(model, "_tower_model_names", ())
    if not towers:
        return
    models = (model,) if draft_model is None else (model, draft_model)
    owners = Counter(
        key
        for root in models
        for _, tensor in chain(
            root.named_parameters(remove_duplicate=False),
            root.named_buffers(remove_duplicate=False),
        )
        if (key := storage_key(tensor)) is not None
    )
    layers = dict.fromkeys(
        layer for name in towers for layer in model.get_submodule(name).modules()
    )
    for layer in layers:
        method = getattr(layer, "quant_method", None)
        weight = getattr(layer, "weight", None)
        if (
            type(method) is UnquantizedLinearMethod
            and callable(method._gemm_impl)
            and isinstance(weight, nn.Parameter)
            and (key := storage_key(weight)) is not None
            and owners[key] == 1
            and weight.ndim == 2
            and weight.is_contiguous()
            and weight.nbytes == weight.untyped_storage().nbytes()
        ):
            yield layer


def stage_encoder_linear_weights(
    model: nn.Module, draft_model: nn.Module | None = None
) -> int:
    """Keep encoder-only matrices in host memory and stage each GEMM's input."""
    if envs.VLLM_BATCH_INVARIANT or not host_staging_available():
        return 0

    moved = 0
    for layer in _encoder_linear_layers(model, draft_model):
        weight = layer.weight
        if not weight.is_cuda or getattr(weight, "_vllm_is_uva_offloaded", False):
            continue
        staged = stage_weight(weight)
        if staged is None:
            continue
        host, mapped = staged
        method = copy(layer.quant_method)

        # The original GEMM consumes a device-local copy. The parameter's UVA
        # view retains its identity for reads outside the GEMM.
        def gemm(layer, x, weight, bias, *, source=host, impl=method._gemm_impl):
            return impl(layer, x, source.to(x.device, non_blocking=True), bias)

        method._gemm_impl = gemm
        weight.data = mapped
        weight._vllm_is_uva_offloaded = True
        layer.quant_method = method
        moved += weight.nbytes
    return moved
