# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host placement for GGUF vocabulary weights that are only used for lookup."""

from itertools import chain

import torch
from torch import nn

from vllm.model_executor.layers.quantization.gguf import GGUFEmbeddingMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.offloader.host_staging import (
    host_staging_available,
    stage_weight,
    storage_key,
)

_LOOKUP_NAMES = {"embed_tokens", "embedding"}


def _lookup_only_weights(*models: nn.Module) -> list[nn.Parameter]:
    # Keep all paths so an embedding also registered as lm_head is excluded.
    modules = [
        (name.rsplit(".", 1)[-1], module)
        for model in models
        for name, module in model.named_modules(remove_duplicate=False)
    ]
    candidates: dict[tuple[torch.device, int], nn.Parameter] = {}
    lookup_paths: set[tuple[str, nn.Module]] = set()
    for name, module in modules:
        if (
            name not in _LOOKUP_NAMES
            or not isinstance(module, VocabParallelEmbedding)
            or isinstance(module, ParallelLMHead)
            or not isinstance(module.quant_method, GGUFEmbeddingMethod)
        ):
            continue
        weight = module.qweight
        storage_id = storage_key(weight)
        if (
            storage_id is None
            or weight.dtype != torch.uint8
            or weight.ndim != 2
            or not weight.is_contiguous()
            or weight.nbytes != weight.untyped_storage().nbytes()
        ):
            continue
        candidates[storage_id] = weight
        lookup_paths.add((name, module))

    if not candidates:
        return []
    for name, module in modules:
        tensors = chain(
            module.named_parameters(recurse=False, remove_duplicate=False),
            module.named_buffers(recurse=False, remove_duplicate=False),
        )
        for tensor_name, tensor in tensors:
            storage_id = storage_key(tensor)
            if (
                storage_id is not None
                and storage_id in candidates
                and not (
                    (name, module) in lookup_paths
                    and tensor_name == "qweight"
                    and tensor is candidates[storage_id]
                )
            ):
                del candidates[storage_id]
    return list(candidates.values())


def offload_lookup_embeddings(
    model: nn.Module, draft_model: nn.Module | None = None
) -> int:
    """Place lookup-only embeddings in UVA memory before graph capture.

    Return device weight bytes moved to pinned host memory. Shared modules
    and parameters retain their identity across the target and drafter.
    """
    if not host_staging_available():
        return 0

    moved_bytes = 0
    models = (model,) if draft_model is None else (model, draft_model)
    for weight in _lookup_only_weights(*models):
        if not weight.is_cuda or getattr(weight, "_vllm_is_uva_offloaded", False):
            continue
        staged = stage_weight(weight)
        if staged is None:
            continue
        host, mapped = staged
        weight.data = mapped
        weight._vllm_host_weight = host
        weight._vllm_is_uva_offloaded = True
        moved_bytes += weight.nbytes
    return moved_bytes
