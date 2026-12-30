# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3Next model."""

import os
from collections.abc import Iterable
from itertools import islice

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from transformers import Qwen3NextConfig
from transformers.activations import ACT2FN

from vllm.attention.backends.utils import PAD_SLOT_ID
from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CacheConfig,
    ModelConfig,
    SpeculativeConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    divide,
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fla.ops import (
    causal_conv1d_recurrent_gated_delta_rule_packed_decode,
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
    fused_sigmoid_gating_delta_rule_update_kv_cache_gfx906,
)
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.utils import (
    resolve_layer_fused_shared_expert,
)
from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import (
    GemmaRMSNorm as Qwen3NextRMSNorm,
)
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.gguf import (
    try_gguf_sigmoid_gated_out_proj_mmvq,
)
from vllm.model_executor.layers.quantization.utils.config_utils import (
    get_quark_ocp_mx_group_size,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    sharded_weight_loader,
)
from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as Qwen3NextMLP
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from .interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
    sequence_parallel_chunk,
)

logger = init_logger(__name__)


def _gdn_recurrent_state_to_cache(state: torch.Tensor) -> torch.Tensor:
    """Convert GDN operator state `[N, H, K, V]` to cache `[N, H, V, K]`."""
    return state.transpose(-1, -2)


def _gdn_convert_state_layout(
    state: torch.Tensor,
    *,
    source_uses_kv_layout: bool,
    target_uses_kv_layout: bool,
) -> torch.Tensor:
    if source_uses_kv_layout == target_uses_kv_layout:
        return state.contiguous()
    return state.transpose(-1, -2).contiguous()


def _append_qwen35_runtime_debug(message: str) -> None:
    debug_file = os.environ.get("VLLM_QWEN35_RUNTIME_DEBUG_FILE")
    if not debug_file:
        return
    try:
        with open(debug_file, "a", encoding="utf-8") as f:
            f.write(message + "\n")
    except Exception:
        pass


KVCache = tuple[torch.Tensor, torch.Tensor]


def _should_use_sequence_parallel(vllm_config: VllmConfig) -> bool:
    config = vllm_config.model_config.hf_text_config
    parallel_config = vllm_config.parallel_config
    return (
        parallel_config.use_sequence_parallel_moe
        and parallel_config.pipeline_parallel_size == 1
        and getattr(config, "num_experts", 0) > 0
        and not getattr(config, "mlp_only_layers", [])
        and getattr(config, "decoder_sparse_step", 1) == 1
    )


def _should_replicate_misaligned_shared_expert(
    intermediate_size: int,
    tp_size: int,
    group_size: int | None,
    enable_expert_parallel: bool,
    is_sequence_parallel: bool,
) -> bool:
    if intermediate_size <= 0 or group_size is None:
        return False

    partition_size, remainder = divmod(intermediate_size, tp_size)
    if remainder == 0 and partition_size % group_size == 0:
        return False

    if enable_expert_parallel or is_sequence_parallel:
        return True

    if remainder != 0:
        raise ValueError(
            f"Shared-expert intermediate size {intermediate_size} must be "
            f"divisible by tensor-parallel size {tp_size}."
        )

    raise ValueError(
        "The Quark OCP MX shared expert cannot be tensor-parallelized: "
        f"intermediate size {intermediate_size} with TP size {tp_size} "
        f"produces a partition of {partition_size}, which is not divisible by "
        f"the OCP MX group size {group_size}. Choose a compatible "
        "tensor-parallel size or enable expert parallelism."
    )


class Qwen3NextSparseMoeBlock(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config

        self.tp_size = get_tensor_model_parallel_world_size()

        self.ep_group = get_ep_group().device_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        # Resolve shared-expert fusion first (when enabled, TP alignment constraint no
        # longer applies)
        self.is_fused_shared_expert_enabled = False
        if config.shared_expert_intermediate_size > 0:
            self.is_fused_shared_expert_enabled = resolve_layer_fused_shared_expert(
                quant_config,
                prefix,
                shared_expert_name="shared_expert",
            )

        if self.is_fused_shared_expert_enabled:
            self.replicate_shared_expert = False
        elif quant_config is not None and quant_config.get_name() == "gguf":
            from vllm.model_executor.layers.quantization.gguf_sharding import (
                gguf_layer_index,
            )

            blocks = getattr(quant_config, "shared_expert_blocks", {})
            block = blocks.get(gguf_layer_index(prefix), 1)
            self.replicate_shared_expert = (
                config.shared_expert_intermediate_size % (self.tp_size * block) != 0
            )
        else:
            shared_expert_group_size = get_quark_ocp_mx_group_size(
                quant_config,
                f"{prefix}.shared_expert.down_proj",
            )
            replicate_misaligned = _should_replicate_misaligned_shared_expert(
                config.shared_expert_intermediate_size,
                self.tp_size,
                shared_expert_group_size,
                parallel_config.enable_expert_parallel,
                self.is_sequence_parallel,
            )
            self.replicate_shared_expert = (
                self._run_shared_expert_outside_moe(vllm_config) or replicate_misaligned
            )
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        # Load balancing settings.
        eplb_config = vllm_config.parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        # INC/AutoRound decides per layer whether the routed gate is quantized
        # (Intel/Qwen3-Coder-Next-int4-AutoRound stores it as int4); other
        # formats keep the historical unquantized gate.
        gate_quant_config = (
            quant_config
            if quant_config is not None and quant_config.get_name() == "inc"
            else None
        )
        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            quant_config=gate_quant_config,
            prefix=f"{prefix}.gate",
        )

        self.shared_expert_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.shared_expert_gate",
        )

        if (
            self.is_fused_shared_expert_enabled
            or config.shared_expert_intermediate_size <= 0
        ):
            self.shared_expert = None
        else:
            self.shared_expert = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                is_sequence_parallel=self.is_sequence_parallel,
                disable_tp=self.replicate_shared_expert,
                prefix=f"{prefix}.shared_expert",
            )

        self.experts = FusedMoEFactory(
            shared_experts=(
                None if self.replicate_shared_expert else self.shared_expert
            ),
            gate=self.gate,
            num_experts=self.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            n_shared_experts=1 if self.shared_expert is None else None,
            reduce_results=reduce_results,
            fuse_shared_experts=self.is_fused_shared_expert_enabled,
            shared_expert_prefix=f"{prefix}.shared_expert",
            shared_expert_gate=self.shared_expert_gate
            if self.shared_expert is None
            else None,
        )

    def _run_shared_expert_outside_moe(self, vllm_config: VllmConfig) -> bool:
        """Subclasses return True to run the shared expert next to, not inside,
        the fused MoE (as for a replicated shared expert)."""
        return False

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        # NOTE: hidden_states can have either 1D or 2D shape.
        orig_shape = hidden_states.shape
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if self.is_sequence_parallel and not already_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        replicated_shared_output = (
            self.shared_expert(hidden_states)
            if self.replicate_shared_expert and self.shared_expert is not None
            else None
        )
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=hidden_states
        )
        if replicated_shared_output is not None:
            final_hidden_states += replicated_shared_output

        if self.is_sequence_parallel and not already_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]

        return final_hidden_states.view(orig_shape)


class Qwen3NextGatedDeltaNet(nn.Module, MambaBase):
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        assert self.model_config is not None
        assert self.cache_config is not None
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
        )

    def create_qkvz_proj(
        self,
        hidden_size: int,
        key_dim: int,
        value_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> ColumnParallelLinear:
        return ColumnParallelLinear(
            input_size=hidden_size,
            output_size=key_dim * 2 + value_dim * 2,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_ba_proj(
        self,
        hidden_size: int,
        num_v_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> ColumnParallelLinear:
        return ColumnParallelLinear(
            input_size=hidden_size,
            output_size=num_v_heads * 2,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def __init__(
        self,
        config: Qwen3NextConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        speculative_config: SpeculativeConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = extract_layer_index(prefix)
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps
        self.prefix = prefix

        self.config = config
        self.model_config = model_config
        self.cache_config = cache_config
        self.quant_config = quant_config
        self.speculative_config = speculative_config
        self.num_spec = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config
            else 0
        )

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_kernel_size,
            output_size=self.conv_dim,
            bias=False,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)

        # projection of the input hidden states
        self.projection_size_qkvz = self.key_dim * 2 + self.value_dim * 2
        self.projection_size_ba = self.num_v_heads * 2
        self.in_proj_qkvz = self.create_qkvz_proj(
            hidden_size=self.hidden_size,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj_qkvz",
        )
        # ba_proj doesn't support blockwise fp8 quantization.
        self.in_proj_ba = self.create_ba_proj(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj_ba",
        )

        query_key_settings = (self.key_dim, 0, False)
        value_settings = (self.value_dim, 0, False)

        delattr(self.conv1d.weight, "weight_loader")
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": mamba_v2_sharded_weight_loader(
                    [
                        query_key_settings,
                        query_key_settings,
                        value_settings,
                    ],
                    self.tp_size,
                    self.tp_rank,
                )
            },
        )

        # selective projection used to make dt, B and C input dependant

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(
            torch.ones(self.num_v_heads // self.tp_size),
        )
        self.A_log = nn.Parameter(
            torch.empty(
                divide(self.num_v_heads, self.tp_size),
            )
        )

        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            group_size=None,
            norm_before_gate=True,
            device=current_platform.current_device(),
            dtype=config.dtype,
        )

        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def fix_query_key_value_ordering(
        self,
        mixed_qkvz,
        mixed_ba,
    ):
        """
        Derives `query`, `key` and `value` tensors from `mixed_qkvzba`.
        """
        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]

        # [b, sq, ng, (hn + hn + np/ng * hn + np/ng + np/ng)]
        # --> [b, sq, ng, hn], [b, sq, ng, hn], [b, sq, ng, np/ng * hn],
        #  [b, sq, ng, np/ng * hn], [b, sq, ng, np/ng], [b, sq, ng, np/ng]
        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=2)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=2)

        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), -1, self.head_v_dim)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b = b.reshape(b.size(0), self.num_v_heads // self.tp_size)
        a = a.reshape(a.size(0), self.num_v_heads // self.tp_size)

        return query, key, value, z, b, a

    def rearrange_mixed_qkv(self, mixed_qkv):
        if mixed_qkv is None:
            return None, None, None
        seq_len = mixed_qkv.shape[0]
        q_dim = self.key_dim // self.tp_size
        k_dim = self.key_dim // self.tp_size
        v_dim = self.value_dim // self.tp_size
        query, key, value = torch.split(
            mixed_qkv,
            [
                q_dim,
                k_dim,
                v_dim,
            ],
            dim=-1,
        )

        fused = torch.cat(
            [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0
        )

        q_numel = seq_len * q_dim
        k_numel = seq_len * k_dim
        v_numel = seq_len * v_dim
        query = fused[:q_numel].view(1, seq_len, -1, self.head_k_dim)
        key = fused[q_numel : q_numel + k_numel].view(1, seq_len, -1, self.head_k_dim)
        value = fused[q_numel + k_numel : q_numel + k_numel + v_numel].view(
            1, seq_len, -1, self.head_v_dim
        )
        return query, key, value

    def _expand_qk_heads_for_gdn(
        self,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if query is None or key is None:
            return query, key

        head_ratio = self.num_v_heads // self.num_k_heads
        if head_ratio > 1:
            query = query.repeat_interleave(head_ratio, dim=2)
            key = key.repeat_interleave(head_ratio, dim=2)
        return query.contiguous(), key.contiguous()

    def _use_gfx906_chunk_decode_path(self) -> bool:
        return True

    def _use_gfx906_packed_decode_path(self) -> bool:
        return False

    def _use_tiled_qk_head_mapping_for_packed_decode(self) -> bool:
        return False

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        num_tokens = hidden_states.size(0)

        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self.fix_query_key_value_ordering(
            projected_states_qkvz, projected_states_ba
        )
        query, key, value = map(
            lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
        )
        mixed_qkv = torch.cat((query, key, value), dim=-1)

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        # Note: we should not use torch.empty here like other attention backends,
        # see discussions in https://github.com/vllm-project/vllm/pull/28182
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        torch.ops.vllm.gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            self.prefix,
        )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        output[:num_tokens], _ = self.out_proj(core_attn_out)

    def _forward_core_decode_packed_gfx906(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> None:
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
        assert non_spec_state_indices_tensor is not None

        # bind_kv_cache installs the (conv, ssm) state tuple directly; the
        # per-VE list only exists as the pre-bind placeholder.
        self_kv_cache = self.kv_cache
        if isinstance(self_kv_cache, list):
            self_kv_cache = self_kv_cache[0]
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)
        use_combined_decode = os.getenv(
            "VLLM_QWEN35_COMBINED_PACKED_DECODE", "1"
        ).lower() in {"1", "true", "yes", "on"}
        if use_combined_decode:
            try:
                if (
                    getattr(self, "prefix", "")
                    == "language_model.model.layers.0.linear_attn"
                ):
                    _append_qwen35_runtime_debug(
                        "DECODE_COMBINED_PACKED mixed_qkv={} a={} b={} out={} indices={} transposed_state={} tiled_qk={}".format(
                            tuple(mixed_qkv.shape),
                            tuple(a.shape),
                            tuple(b.shape),
                            tuple(out_buf.shape),
                            tuple(
                                non_spec_state_indices_tensor[:num_actual_tokens].shape
                            ),
                            getattr(
                                self, "use_transposed_state_for_packed_decode", False
                            ),
                            self._use_tiled_qk_head_mapping_for_packed_decode(),
                        )
                    )
                causal_conv1d_recurrent_gated_delta_rule_packed_decode(
                    mixed_qkv=mixed_qkv,
                    conv_state=conv_state,
                    conv_weight=conv_weights,
                    conv_bias=self.conv1d.bias,
                    a=a,
                    b=b,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    scale=self.head_k_dim**-0.5,
                    initial_state=ssm_state,
                    out=out_buf,
                    ssm_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
                    pad_slot_id=PAD_SLOT_ID,
                    silu_activation=self.activation in ["silu", "swish"],
                    use_qk_l2norm_in_kernel=getattr(
                        self, "use_qk_l2norm_in_kernel_for_gdn", True
                    ),
                    use_tiled_qk_head_mapping=(
                        self._use_tiled_qk_head_mapping_for_packed_decode()
                    ),
                    use_transposed_state=getattr(
                        self, "use_transposed_state_for_packed_decode", False
                    ),
                )
                return
            except (AttributeError, RuntimeError) as exc:
                if (
                    getattr(self, "prefix", "")
                    == "language_model.model.layers.0.linear_attn"
                ):
                    _append_qwen35_runtime_debug(
                        f"DECODE_COMBINED_PACKED_FALLBACK {type(exc).__name__}: {exc}"
                    )

        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
            validate_data=True,
        )

        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=ssm_state,
            out=out_buf,
            ssm_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
            use_qk_l2norm_in_kernel=getattr(
                self, "use_qk_l2norm_in_kernel_for_gdn", True
            ),
            use_tiled_qk_head_mapping=(
                self._use_tiled_qk_head_mapping_for_packed_decode()
            ),
            use_transposed_state=getattr(
                self, "use_transposed_state_for_packed_decode", False
            ),
        )

    def _warmup_prefill_kernels(self, mixed_qkv: torch.Tensor) -> None:
        if hasattr(self, "_prefill_kernels_warmed_up"):
            return
        self._prefill_kernels_warmed_up = True

        device = mixed_qkv.device
        dtype = mixed_qkv.dtype
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        _, state_dtype = self.get_state_dtype()

        for num_tokens in (16, 32, 64):
            q = torch.randn(
                1,
                num_tokens,
                num_k_heads,
                self.head_k_dim,
                device=device,
                dtype=dtype,
            )
            k = torch.randn_like(q)
            v = torch.randn(
                1,
                num_tokens,
                num_v_heads,
                self.head_v_dim,
                device=device,
                dtype=dtype,
            )
            g = torch.randn(1, num_tokens, num_v_heads, device=device, dtype=dtype)
            beta = torch.randn_like(g)
            state = torch.zeros(
                1,
                num_v_heads,
                self.head_v_dim,
                self.head_k_dim,
                device=device,
                dtype=state_dtype,
            )
            cu_seqlens = torch.tensor([0, num_tokens], device=device, dtype=torch.int32)

            try:
                chunk_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=state,
                    output_final_state=True,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=True,
                )
            except Exception:
                logger.warning(
                    "GDN prefill kernel warmup (T=%d) failed for layer %s. "
                    "First inference may OOM due to autotuner.",
                    num_tokens,
                    self.prefix,
                    exc_info=True,
                )
            finally:
                del q, k, v, g, beta, state, cu_seqlens

        torch.accelerator.empty_cache()

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        """
        Core attention computation (called by custom op).
        """
        forward_context = get_forward_context()
        forward_attn_metadata = forward_context.attn_metadata

        if forward_attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkv)
            return

        assert isinstance(forward_attn_metadata, dict)
        attn_metadata = forward_attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        capability = current_platform.get_device_capability()
        if (
            self._use_gfx906_packed_decode_path()
            and attn_metadata.spec_sequence_masks is None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes > 0
            and current_platform.is_rocm()
            and capability is not None
            and capability.major == 9
            and capability.minor == 0
        ):
            self._forward_core_decode_packed_gfx906(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )
            return
        has_initial_state = attn_metadata.has_initial_state
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        # bind_kv_cache installs the (conv, ssm) state tuple directly; the
        # per-VE list only exists as the pre-bind placeholder.
        self_kv_cache = self.kv_cache
        if isinstance(self_kv_cache, list):
            self_kv_cache = self_kv_cache[0]
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        # 1.1: Process the multi-query part
        if spec_sequence_masks is not None:
            assert mixed_qkv_spec is not None
            assert spec_query_start_loc is not None
            assert spec_state_indices_tensor is not None
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[:, 0][
                    : attn_metadata.num_spec_decodes
                ],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_state_indices_tensor.size(-1),
                validate_data=False,
            )

        # 1.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            assert mixed_qkv_non_spec is not None
            assert has_initial_state is not None
            assert non_spec_query_start_loc is not None
            assert non_spec_state_indices_tensor is not None
            mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
            # - "cache_indices" updates the conv_state cache in positions
            #   pointed to by "state_indices_tensor"
            mixed_qkv_non_spec = causal_conv1d_fn(
                mixed_qkv_non_spec_T,
                conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=non_spec_state_indices_tensor,
                query_start_loc=non_spec_query_start_loc,
                metadata=attn_metadata,
            ).transpose(0, 1)
        elif attn_metadata.num_decodes > 0:
            assert mixed_qkv_non_spec is not None
            assert non_spec_state_indices_tensor is not None
            mixed_qkv_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=non_spec_state_indices_tensor[
                    : attn_metadata.num_actual_tokens
                ],
                validate_data=True,
            )
        else:
            mixed_qkv_non_spec = None

        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
            mixed_qkv_non_spec
        )
        if getattr(self, "expand_qk_heads_for_gdn", True):
            query_spec, key_spec = self._expand_qk_heads_for_gdn(query_spec, key_spec)
            query_non_spec, key_non_spec = self._expand_qk_heads_for_gdn(
                query_non_spec, key_non_spec
            )

        g: torch.Tensor | None = None
        beta: torch.Tensor | None = None
        g_spec: torch.Tensor | None = None
        beta_spec: torch.Tensor | None = None
        g_non_spec: torch.Tensor | None = None
        beta_non_spec: torch.Tensor | None = None

        def ensure_gating() -> None:
            nonlocal g, beta, g_spec, beta_spec, g_non_spec, beta_non_spec
            if g is not None:
                return
            g, beta = fused_gdn_gating(self.A_log, a, b, self.dt_bias)
            if spec_sequence_masks is not None:
                if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                    g_spec = g
                    beta_spec = beta
                    g_non_spec = None
                    beta_non_spec = None
                else:
                    g_spec = g.index_select(1, spec_token_indx)
                    beta_spec = beta.index_select(1, spec_token_indx)
                    g_non_spec = g.index_select(1, non_spec_token_indx)
                    beta_non_spec = beta.index_select(1, non_spec_token_indx)
            else:
                g_non_spec = g
                beta_non_spec = beta

        # 2. Recurrent attention
        use_qk_l2norm_in_kernel = getattr(self, "use_qk_l2norm_in_kernel_for_gdn", True)

        # 2.1: Process the multi-query part
        if spec_sequence_masks is not None:
            assert spec_query_start_loc is not None
            assert spec_state_indices_tensor is not None
            use_gfx906_sigmoid_spec_update = (
                getattr(self, "split_projections", False)
                and current_platform.is_rocm()
                and capability is not None
                and capability.major == 9
                and capability.minor == 0
            )
            if use_gfx906_sigmoid_spec_update:
                if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                    a_spec = a
                    b_spec = b
                else:
                    a_spec = a.index_select(0, spec_token_indx)
                    b_spec = b.index_select(0, spec_token_indx)
                spec_state = ssm_state
                if getattr(self, "use_transposed_state_for_packed_decode", False):
                    spec_state = ssm_state.transpose(-1, -2)
                core_attn_out_spec, last_recurrent_state = (
                    fused_sigmoid_gating_delta_rule_update(
                        A_log=self.A_log,
                        a=a_spec,
                        b=b_spec,
                        dt_bias=self.dt_bias,
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        initial_state=spec_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_query_start_loc[
                            : attn_metadata.num_spec_decodes + 1
                        ],
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=num_accepted_tokens,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
                )
            else:
                ensure_gating()
                assert g_spec is not None
                assert beta_spec is not None
                spec_initial_state = ssm_state.transpose(-1, -2).contiguous()
                core_attn_out_spec, last_recurrent_state = (
                    fused_recurrent_gated_delta_rule(
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        g=g_spec,
                        beta=beta_spec,
                        initial_state=spec_initial_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_query_start_loc[
                            : attn_metadata.num_spec_decodes + 1
                        ],
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=num_accepted_tokens,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
                )
                ssm_state.copy_(
                    last_recurrent_state.transpose(-1, -2).to(ssm_state.dtype)
                )
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            assert has_initial_state is not None
            cache_uses_kv_layout = getattr(
                self, "use_transposed_state_for_packed_decode", False
            )
            cached_state = ssm_state[non_spec_state_indices_tensor]
            if (
                getattr(self, "prefix", "")
                == "language_model.model.layers.0.linear_attn"
            ):
                _append_qwen35_runtime_debug(
                    f"PREFILL q={tuple(query_non_spec.shape) if query_non_spec is not None else None} k={tuple(key_non_spec.shape) if key_non_spec is not None else None} v={tuple(value_non_spec.shape) if value_non_spec is not None else None} g={tuple(g_non_spec.shape) if g_non_spec is not None else None} beta={tuple(beta_non_spec.shape) if beta_non_spec is not None else None} q_stride={tuple(query_non_spec.stride()) if query_non_spec is not None else None} k_stride={tuple(key_non_spec.stride()) if key_non_spec is not None else None} v_stride={tuple(value_non_spec.stride()) if value_non_spec is not None else None} g_stride={tuple(g_non_spec.stride()) if g_non_spec is not None else None} beta_stride={tuple(beta_non_spec.stride()) if beta_non_spec is not None else None}"
                )
            capability = current_platform.get_device_capability()
            use_sigmoid_prefill_for_split_qwen35 = (
                getattr(self, "split_projections", False)
                and getattr(self, "use_recurrent_prefill_for_gdn", False)
                and current_platform.is_rocm()
                and capability is not None
                and capability.major == 9
                and capability.minor == 0
            )
            if use_sigmoid_prefill_for_split_qwen35:
                initial_state = _gdn_convert_state_layout(
                    cached_state,
                    source_uses_kv_layout=cache_uses_kv_layout,
                    target_uses_kv_layout=False,
                )
                initial_state[~has_initial_state, ...] = 0
                if spec_sequence_masks is not None:
                    a_non_spec = a.index_select(0, non_spec_token_indx)
                    b_non_spec = b.index_select(0, non_spec_token_indx)
                else:
                    a_non_spec = a
                    b_non_spec = b
                core_attn_out_non_spec, last_recurrent_state = (
                    fused_sigmoid_gating_delta_rule_update(
                        A_log=self.A_log,
                        a=a_non_spec,
                        b=b_non_spec,
                        dt_bias=self.dt_bias,
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        initial_state=initial_state,
                        inplace_final_state=True,
                        cu_seqlens=non_spec_query_start_loc,
                        ssm_state_indices=None,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
                )
            elif getattr(self, "use_recurrent_prefill_for_gdn", False):
                initial_state = _gdn_convert_state_layout(
                    cached_state,
                    source_uses_kv_layout=cache_uses_kv_layout,
                    target_uses_kv_layout=False,
                )
                initial_state[~has_initial_state, ...] = 0
                ensure_gating()
                assert g_non_spec is not None
                assert beta_non_spec is not None
                core_attn_out_non_spec, last_recurrent_state = (
                    fused_recurrent_gated_delta_rule(
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        g=g_non_spec,
                        beta=beta_non_spec,
                        initial_state=initial_state,
                        inplace_final_state=True,
                        cu_seqlens=non_spec_query_start_loc,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
                )
            else:
                initial_state = _gdn_convert_state_layout(
                    cached_state,
                    source_uses_kv_layout=cache_uses_kv_layout,
                    target_uses_kv_layout=True,
                )
                initial_state[~has_initial_state, ...] = 0
                ensure_gating()
                assert g_non_spec is not None
                assert beta_non_spec is not None
                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = chunk_gated_delta_rule(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=non_spec_query_start_loc,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
            state_uses_kv_layout = not (
                use_sigmoid_prefill_for_split_qwen35
                or getattr(self, "use_recurrent_prefill_for_gdn", False)
            )
            ssm_state[non_spec_state_indices_tensor] = _gdn_convert_state_layout(
                last_recurrent_state,
                source_uses_kv_layout=state_uses_kv_layout,
                target_uses_kv_layout=cache_uses_kv_layout,
            ).to(ssm_state.dtype)
        elif attn_metadata.num_decodes > 0:
            assert mixed_qkv_non_spec is not None
            assert non_spec_state_indices_tensor is not None
            assert non_spec_query_start_loc is not None
            if (
                getattr(self, "prefix", "")
                == "language_model.model.layers.0.linear_attn"
            ):
                _append_qwen35_runtime_debug(
                    f"DECODE q={tuple(query_non_spec.shape) if query_non_spec is not None else None} k={tuple(key_non_spec.shape) if key_non_spec is not None else None} v={tuple(value_non_spec.shape) if value_non_spec is not None else None} g={tuple(g_non_spec.shape) if g_non_spec is not None else None} beta={tuple(beta_non_spec.shape) if beta_non_spec is not None else None} q_stride={tuple(query_non_spec.stride()) if query_non_spec is not None else None} k_stride={tuple(key_non_spec.stride()) if key_non_spec is not None else None} v_stride={tuple(value_non_spec.stride()) if value_non_spec is not None else None} g_stride={tuple(g_non_spec.stride()) if g_non_spec is not None else None} beta_stride={tuple(beta_non_spec.stride()) if beta_non_spec is not None else None}"
                )
            capability = current_platform.get_device_capability()
            if (
                self._use_gfx906_chunk_decode_path()
                and current_platform.is_rocm()
                and capability is not None
                and capability.major == 9
                and capability.minor == 0
            ):
                # Match query_non_spec/key_non_spec/value_non_spec, which are
                # already sliced to the non-spec tokens: slice the gating
                # inputs the same way (same pattern as the spec and prefill
                # branches above) so token counts line up under spec decoding.
                if spec_sequence_masks is not None:
                    a = a.index_select(0, non_spec_token_indx)
                    b = b.index_select(0, non_spec_token_indx)
                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = fused_sigmoid_gating_delta_rule_update_kv_cache_gfx906(
                    A_log=self.A_log,
                    a=a,
                    b=b,
                    dt_bias=self.dt_bias,
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    beta=1.0,
                    threshold=20.0,
                    scale=self.head_k_dim**-0.5,
                    initial_state=ssm_state,
                    ssm_state_indices=non_spec_state_indices_tensor,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
            else:
                force_local_recurrent_decode = getattr(
                    self, "use_local_recurrent_decode_for_gdn", False
                ) or (
                    current_platform.is_rocm()
                    and capability is not None
                    and capability.major == 9
                    and capability.minor == 0
                )
                if force_local_recurrent_decode:
                    core_attn_out_packed = torch.empty(
                        (
                            mixed_qkv_non_spec.shape[0],
                            1,
                            value_non_spec.shape[2],
                            value_non_spec.shape[3],
                        ),
                        dtype=core_attn_out.dtype,
                        device=core_attn_out.device,
                    )
                    _, last_recurrent_state = (
                        fused_recurrent_gated_delta_rule_packed_decode(
                            mixed_qkv=mixed_qkv_non_spec,
                            a=a,
                            b=b,
                            A_log=self.A_log,
                            dt_bias=self.dt_bias,
                            scale=self.head_k_dim**-0.5,
                            initial_state=ssm_state,
                            out=core_attn_out_packed,
                            ssm_state_indices=non_spec_state_indices_tensor[
                                : attn_metadata.num_actual_tokens
                            ],
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        )
                    )
                    core_attn_out_non_spec = core_attn_out_packed.transpose(0, 1)
                else:
                    ensure_gating()
                    assert g_non_spec is not None
                    assert beta_non_spec is not None
                    initial_state = ssm_state.transpose(-1, -2).contiguous()
                    core_attn_out_non_spec, last_recurrent_state = (
                        fused_recurrent_gated_delta_rule(
                            q=query_non_spec,
                            k=key_non_spec,
                            v=value_non_spec,
                            g=g_non_spec,
                            beta=beta_non_spec,
                            initial_state=initial_state,
                            inplace_final_state=True,
                            cu_seqlens=non_spec_query_start_loc[
                                : attn_metadata.num_decodes + 1
                            ],
                            ssm_state_indices=non_spec_state_indices_tensor,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        )
                    )
                    ssm_state.copy_(
                        last_recurrent_state.transpose(-1, -2).to(ssm_state.dtype)
                    )
        else:
            core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
        elif spec_sequence_masks is not None:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
        else:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)


class Qwen3NextAttention(nn.Module):
    def __init__(
        self,
        config: Qwen3NextConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        mrope_positions_factor: int = 4,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim or (self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.attn_output_gate = getattr(config, "attn_output_gate", True)

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=getattr(config, "qkv_bias", False),
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor,
        )

        # Late-interaction retrieval models (e.g. ColQwen3.5) run BIDIRECTIONAL
        # attention on the full_attention layers; they set config.is_causal=False
        # via a VerifyAndUpdateConfig handler. Generation models leave is_causal
        # unset (-> causal/DECODER), so this is a no-op for them. Mirrors qwen3.py.
        attn_type = (
            AttentionType.DECODER
            if getattr(config, "is_causal", True)
            else AttentionType.ENCODER_ONLY
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
        )

        self.q_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Fuse the gated split + QK-RMSNorm + (partial) NeoX RoPE + gate copy.
        mm_config = model_config.multimodal_config if model_config else None
        text_only = mm_config is None or mm_config.language_model_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.supports_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and supports_dtype
            and (text_only or supports_mrope)
        )
        self.use_fused_qk_norm_rope_gate = self.supports_fused_qk_norm_rope_gate and (
            current_platform.is_cuda()
            or current_platform.is_xpu()
            or (
                current_platform.is_rocm()
                and (capability := current_platform.get_device_capability()) is not None
                and capability.major == 9
                and capability.minor == 0
            )
        )

        # Off by default; Qwen3.5 enables the fused sigmoid-gate-mul Triton
        # kernel post-construction (see Qwen3_5DecoderLayer).
        self.use_fused_output_gate = False

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return post-norm, post-RoPE (q, k, v) and the pre-sigmoid gate.

        Dispatches between the fused Triton kernel and the eager
        split + QK-RMSNorm + RoPE path. `gate` is `None` when output
        gating is disabled.
        """
        if self.use_fused_qk_norm_rope_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            if positions.ndim == 2 and not getattr(
                self.rotary_emb, "mrope_section", None
            ):
                positions = positions[0]
            q, k, gate = fused_qk_rmsnorm_rope_gate(
                q_gate,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary_emb.cos_sin_cache,
                positions,
                self.q_norm.variance_epsilon,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rotary_emb.rotary_dim,
                norm_beta=1.0,
                mrope_section=(
                    getattr(self.rotary_emb, "mrope_section", None)
                    if positions.ndim == 2
                    else None
                ),
            )
            return q, k, v, gate

        if self.attn_output_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            orig_shape = q_gate.shape[:-1]
            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(*orig_shape, -1)
            gate = gate.reshape(*orig_shape, -1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            gate = None

        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
            -1, self.num_heads * self.head_dim
        )
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
            -1, self.num_kv_heads * self.head_dim
        )
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, gate

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        attn_output = self.attn(q, k, v)
        if gate is not None:
            # GGUF MMVQ fast path: fuse sigmoid gating into the quantized
            # o_proj GEMV when the layout allows it.
            projected_out = try_gguf_sigmoid_gated_out_proj_mmvq(
                attn_output,
                gate,
                self.o_proj,
            )
            if projected_out is not None:
                return projected_out
            if not self.use_fused_output_gate:
                attn_output = attn_output * torch.sigmoid(gate)
            elif (key := get_input_quant_key(self.o_proj)) == kFp8StaticTensorSym or (
                current_platform.is_cuda() and key == kFp8Dynamic128Sym
            ):
                scale = self.o_proj.input_scale if key == kFp8StaticTensorSym else None
                data, scale = fused_sigmoid_gate_mul(attn_output, gate, scale, key)
                attn_output = QuantizedActivation(
                    data=data,
                    scale=scale,
                    orig_dtype=attn_output.dtype,
                    orig_shape=attn_output.shape,
                    quant_key=key,
                )
            else:
                attn_output, _ = fused_sigmoid_gate_mul(attn_output, gate)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen3NextDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()

        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)

        mlp_only_layers = (
            [] if not hasattr(config, "mlp_only_layers") else config.mlp_only_layers
        )
        is_moe_layer = (self.layer_idx not in mlp_only_layers) and (
            config.num_experts > 0
            and (self.layer_idx + 1) % config.decoder_sparse_step == 0
        )
        self.use_attn_reduce_scatter_for_moe = _should_use_sequence_parallel(
            vllm_config
        )

        if self.layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=True,
                reduce_results=not self.use_attn_reduce_scatter_for_moe,
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                reduce_results=not self.use_attn_reduce_scatter_for_moe,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        if is_moe_layer:
            self.mlp = Qwen3NextSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        self.input_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )
            self.ffn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: object,
    ):
        full_num_tokens = positions.shape[-1]

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.use_attn_reduce_scatter_for_moe:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
            hidden_states = hidden_states[:full_num_tokens]

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states=hidden_states)
        elif self.layer_type == "full_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype) + 1
                )

        if self.use_attn_reduce_scatter_for_moe:
            tp_world_size = get_tensor_model_parallel_world_size()
            # small trick using minus, eg. -17 % 8 = 7
            sp_pad = (-hidden_states.shape[0]) % tp_world_size
            # pad if not divisible by world size
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, sp_pad))
            hidden_states = tensor_model_parallel_reduce_scatter(hidden_states, 0)

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if self.use_attn_reduce_scatter_for_moe:
            hidden_states = self.mlp(
                hidden_states,
                already_sequence_parallel=True,
            )
        else:
            hidden_states = self.mlp(hidden_states)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, "
                    f"{len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype) + 1
                )

        return hidden_states, residual


@support_torch_compile
class Qwen3NextModel(nn.Module, EagleModelMixin):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            # weight_name: (param_name, shard_id)
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
            ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config: Qwen3NextConfig = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config

        eplb_config = parallel_config.eplb_config
        self.num_redundant_experts = eplb_config.num_redundant_experts

        self.config = config

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str):
            return Qwen3NextDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen3NextSparseMoeBlock,
            enable_eplb=parallel_config.enable_eplb,
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"],
            config.hidden_size,
            sequence_parallel=self.use_sequence_parallel,
        )

        if get_pp_group().is_last_rank:
            self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @property
    def use_sequence_parallel(self) -> bool:
        return self.layers[self.start_layer].use_attn_reduce_scatter_for_moe

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        full_num_tokens = positions.shape[-1]
        if self.use_sequence_parallel and get_pp_group().is_first_rank:
            hidden_states = sequence_parallel_chunk(hidden_states)
            assert residual is None

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if self.use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                hidden_states = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = hidden_states.split(
                    hidden_size, dim=-1
                )
            else:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        # SharedFusedMoE inherited FusedMoE.make_expert_params_mapping;
        # upstream renamed it into RoutedExperts.build_expert_params_mapping.
        # An empty routed_experts_prefix and no LoRA prefix keep the returned
        # tuples identical to the old format.
        return RoutedExperts.build_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts
            if hasattr(self.config, "num_experts")
            else 0,
            num_redundant_experts=self.num_redundant_experts,
            routed_experts_prefix="",
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0),
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class QwenNextMixtureOfExperts(MixtureOfExperts):
    model: Qwen3NextModel
    num_local_physical_experts: int

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3NextSparseMoeBlock):
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def set_moe_parameters(self):
        self.moe_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, Qwen3NextDecoderLayer) and isinstance(
                layer.mlp, Qwen3NextSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        if example_moe is None:
            raise RuntimeError("No Qwen3Next layer found in the model.layers.")

        # Set MoE hyperparameters
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts


class Qwen3NextForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsLoRA,
    SupportsPP,
    QwenNextMixtureOfExperts,
    IsHybrid,
    SupportsEagle3,
):
    # MTP weights are loaded by the draft model, not this one.
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"mtp.": None})

    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkvz"],
        "in_proj_ba": ["in_proj_ba"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        scheduler_config = vllm_config.scheduler_config
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = Qwen3NextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Set MoE hyperparameters
        self.set_moe_parameters()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()


def gdn_attention_core(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    """
    Custom op for the core attention computation.
    Only handles the convolution + recurrent attention part.
    Input/output projections are handled outside this op.
    """
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward_core(
        mixed_qkv=mixed_qkv,
        b=b,
        a=a,
        core_attn_out=core_attn_out,
    )


def gdn_attention_core_fake(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    """Fake implementation for torch.compile."""
    return


direct_register_custom_op(
    op_name="gdn_attention_core",
    op_func=gdn_attention_core,
    mutates_args=["core_attn_out"],
    fake_impl=gdn_attention_core_fake,
)


@triton.jit
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    seq_len,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    i_b, i_s, i_d = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    off = i_b * seq_len * NUM_HEADS + i_s * NUM_HEADS + head_off
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a = tl.load(a + off, mask=mask)
    blk_b = tl.load(b + off, mask=mask)
    blk_bias = tl.load(dt_bias + head_off, mask=mask)
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(
        beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
    )
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + off, blk_g.to(g.dtype.element_ty), mask=mask)
    # compute beta_output = sigmoid(b)
    blk_beta_output = tl.sigmoid(blk_b.to(tl.float32))
    tl.store(
        beta_output + off, blk_beta_output.to(beta_output.dtype.element_ty), mask=mask
    )


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused computation of g and beta for Gated Delta Net.
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    beta_output = b.sigmoid()
    TODO maybe use torch.compile to replace this triton kernel
    """
    capability = current_platform.get_device_capability()
    if (
        current_platform.is_rocm()
        and capability is not None
        and capability.major == 9
        and capability.minor == 0
    ):
        x = a.float() + dt_bias.view(1, -1).float()
        g = -torch.exp(A_log.float()).view(1, -1) * F.softplus(
            x, beta=beta, threshold=threshold
        )
        beta_output = torch.sigmoid(b.float()).to(b.dtype)
        return g.unsqueeze(0), beta_output.unsqueeze(0)

    batch, num_heads = a.shape
    seq_len = 1
    grid = (batch, seq_len, triton.cdiv(num_heads, 8))
    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=b.dtype, device=b.device)
    fused_gdn_gating_kernel[grid](
        g,
        beta_output,
        A_log,
        a,
        b,
        dt_bias,
        seq_len,
        num_heads,
        beta,
        threshold,
        8,
        num_warps=1,
    )
    return g, beta_output


# --- ported for newer callers ---
