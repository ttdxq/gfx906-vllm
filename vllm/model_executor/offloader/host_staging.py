# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared helpers for relocating already loaded weights to pinned host memory."""

import torch
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.offloader.base import should_pin_memory
from vllm.utils.cpu_resource_utils import get_available_memory
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)


def storage_key(tensor: torch.Tensor) -> tuple[torch.device, int] | None:
    if (
        isinstance(tensor, (UninitializedParameter, UninitializedBuffer))
        or tensor.is_meta
        or tensor.layout != torch.strided
    ):
        return None
    ptr = tensor.untyped_storage().data_ptr()
    return (tensor.device, ptr) if ptr else None


def host_staging_available() -> bool:
    return (
        not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
        and should_pin_memory()
        and is_uva_available()
        and hasattr(torch.ops._C, "get_cuda_view_from_cpu_tensor")
    )


def stage_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return a pinned copy and its accelerator view without changing the weight."""
    if get_available_memory() < weight.nbytes:
        return None
    try:
        with torch.accelerator.device_index(weight.device.index):
            host = torch.empty_like(weight, device="cpu", pin_memory=True)
            host.copy_(weight.detach())
            mapped = get_accelerator_view_from_cpu_tensor(host)
    except RuntimeError as exc:
        logger.warning_once("Unable to stage weight in pinned host memory: %s", exc)
        return None
    return host, mapped
