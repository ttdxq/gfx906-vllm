# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, replace

import torch

from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem
from vllm.utils.mem_utils import MemoryProfilingResult


@dataclass(frozen=True)
class EncoderProfile:
    """Per-rank memory deltas for a fixed encoder budget during prefill tuning."""

    peak_bytes: int
    reserved_bytes: int
    resident_bytes: int

    @classmethod
    def measure(
        cls, device: torch.device, allocated: int, reserved: int
    ) -> "EncoderProfile":
        return cls(
            torch.accelerator.max_memory_allocated(device) - allocated,
            torch.accelerator.max_memory_reserved(device) - reserved,
            max(0, torch.accelerator.memory_allocated(device) - allocated),
        )

    def include_in(self, profile: MemoryProfilingResult, reserved_peak: int) -> int:
        # The encoder runs before the decoder. Only its outputs overlap the
        # decoder peak. Rebase both peaks on this probe's live allocations.
        peak = max(self.peak_bytes, profile.torch_peak_increase + self.resident_bytes)
        increase = peak - profile.torch_peak_increase
        profile.torch_peak_increase = peak
        profile.transient_peak_headroom += increase
        profile.non_kv_cache_memory += increase
        return max(
            profile.before_profile.torch_memory + self.reserved_bytes,
            reserved_peak + self.resident_bytes,
        )


class EncoderCache:
    def __init__(self):
        # req_id -> MM features
        self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
        # MM hash -> encoder outputs
        self.encoder_outputs: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.encoder_outputs)

    def add_request(
        self, req_id: str, mm_features: list[MultiModalFeatureSpec]
    ) -> None:
        # The uniprocess executor can share this list with EngineCore.
        self.mm_features[req_id] = list(mm_features)

    def remove_request(self, req_id: str) -> None:
        self.mm_features.pop(req_id, None)

    def update_encoder_inputs(
        self, req_id: str, updates: dict[int, MultiModalKwargsItem | None]
    ) -> None:
        features = self.mm_features[req_id]
        for input_id, data in updates.items():
            # Replace entries so EngineCore keeps its original payload for replay.
            features[input_id] = replace(features[input_id], data=data)

    def reset_mm_cache(self) -> None:
        """Clear the multi-modal cache that was used during profiling,
        but no longer needed during inference.
        """
        # NOTE: v2 encoder cache profiling skips the multi-modal cache
        pass

    def reset_encoder_cache(self) -> None:
        """Clear the GPU-side encoder cache storing vision embeddings.

        This should be called when model weights are updated to ensure
        stale embeddings computed with old weights are not reused.
        """
        self.encoder_outputs.clear()

    def free_encoder_cache(self, mm_hash: str) -> None:
        self.encoder_outputs.pop(mm_hash, None)
