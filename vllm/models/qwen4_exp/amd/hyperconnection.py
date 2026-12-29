# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import os

import torch
from torch import nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    CUDAGraphMode,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms.rocm import on_gfx906
from vllm.utils.torch_utils import (
    aux_stream,
    current_stream,
    direct_register_custom_op,
    eager_bypass_custom_op,
)

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .low_latency_gemm import Qwen4ExpHCGemvMethod, _hc_gemv
from .ops.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_norm,
    _hc_gate_mix,
    _hc_silu,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

logger = init_logger(__name__)


def _hc_decode_mix(
    residual: torch.Tensor,
    block: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
    count: int,
    gemv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Dynamo traces symbolic rows. Decide at execution time, including when
    # vLLM captures the compiled model for FULL graph replay.
    tokens = residual.shape[0]
    rank = up.shape[1]
    if (
        1 <= tokens <= 8
        # Long projections with a sub-512 rank spill at high row counts.
        # Their shared-weight GEMV and tiled up projection are faster there.
        and (
            tokens <= 5
            or residual.shape[1] <= 8192
            or rank == 512
            or envs.VLLM_QWEN4EXP_NATIVE_HC_MIX == "1"
        )
        and (tokens == 1 or residual.shape[1] > 8192 or envs.VLLM_QWEN4EXP_SMALL_M_GEMV)
        and residual.is_contiguous()
        and all(t.data_ptr() % 16 == 0 for t in (residual, norm, down, up))
        and (block is None or (block.data_ptr() % 16 == 0 and block.stride(0) % 8 == 0))
        and (
            not torch.cuda.is_current_stream_capturing()
            or (
                is_forward_context_available()
                and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            )
        )
    ):
        props = torch.cuda.get_device_properties(residual.device)
        if (
            getattr(props, "gcnArchName", "").split(":")[0] == "gfx906"
            and props.warp_size == 64
        ):
            state, mixed, logits = torch.ops._rocm_C.qwen4exp_hc_mix(
                residual, block, injection, norm, down, up, eps, count
            )
            # A custom op must not return its input as an output alias.
            return state if block is not None else residual.new_empty(0), mixed, logits

    if block is None:
        state = residual.new_empty(0)
        xn = _grouped_gemma_rmsnorm(residual, norm, eps, count)
    else:
        assert injection is not None
        state, xn = _hc_combine_norm(
            residual,
            block,
            injection,
            norm,
            eps,
            count,
            pad_for_projection=down.shape[0] == 272,
        )
    # Only transpose both HC projections for large prefills. At smaller
    # sizes retain the original down projection's FP16 reduction order.
    wide_hc = (
        (9 <= tokens <= 36 or 14336 <= tokens <= 16384)
        and down.shape == (272, 8192)
        and up.shape == (8192, 256)
        and on_gfx906()
    )
    if wide_hc and tokens >= 14336:
        projected = torch.mm(xn, down.T.contiguous())
    elif gemv and 1 <= tokens <= 16:
        projected = _hc_gemv(xn, down)
    else:
        projected = rocm_unquantized_gemm_impl(xn, down)
    lowrank = _hc_silu(projected[:, :rank], count)
    workspace = None
    if tokens >= 256 and is_forward_context_available():
        workspace = get_forward_context().additional_kwargs.get("qwen4_hc_gate")
    if (
        workspace is not None
        and workspace.shape[0] >= tokens
        and workspace.shape[1] == up.shape[0]
        and workspace.device == up.device
        and workspace.dtype == up.dtype
    ):
        workspace = workspace[:tokens]
    else:
        workspace = None
    # On gfx906, the NN tiles also win for the small-rank up projection
    # during batched verification, including the cost of the transpose.
    if wide_hc:
        gate = torch.mm(lowrank, up.T.contiguous(), out=workspace)
    elif workspace is not None:
        gate = torch.mm(lowrank, up.T, out=workspace)
    else:
        gate = rocm_unquantized_gemm_impl(lowrank, up)
    return state, _hc_gate_mix(xn, gate, count), projected[:, rank : rank + count]


def _hc_decode_mix_fake(
    residual: torch.Tensor,
    block: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
    count: int,
    gemv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, width = residual.shape
    rank = up.shape[1]
    projected = residual.new_empty((tokens, down.shape[0]))
    state = torch.empty_like(residual) if block is not None else residual.new_empty(0)
    return (
        state,
        residual.new_empty((tokens, width // count)),
        projected[:, rank : rank + count],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_decode_mix",
    op_func=_hc_decode_mix,
    fake_impl=_hc_decode_mix_fake,
)
_hc_decode_mix_op = eager_bypass_custom_op("qwen4_exp_hc_decode_mix", _hc_decode_mix)


def _hc_two_stage_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The graph is compiled for a symbolic token count, so the choice between
    # the skinny decode kernels and the Triton chain has to be made here.
    if 1 <= residual.shape[0] <= max_tokens:
        return rocm_aiter_ops.hc_two_stage_combine_and_mix(
            residual=residual,
            block_output=block_output,
            injection=injection,
            norm_weight=norm_weight,
            w_down_inject_folded=w_down_inject_folded,
            w_up=w_up,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            eps=eps,
        )

    out, xn = _hc_combine_norm(
        residual, block_output, injection, norm_weight, eps, hc_count
    )
    down = rocm_unquantized_gemm_impl(xn, w_down_inject)
    lowrank = _hc_silu(down[:, :hc_lowrank], hc_count)
    gate = rocm_unquantized_gemm_impl(lowrank, w_up)
    block_input = _hc_gate_mix(xn, gate, hc_count)
    return out, block_input, down[:, hc_lowrank : hc_lowrank + hc_count]


def _hc_two_stage_combine_and_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Both paths return the injection as a column slice of the down output,
    # and Inductor checks the real strides against these.
    n, dim = residual.shape
    down = residual.new_empty((n, w_down_inject.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, dim // hc_count)),
        down[:, hc_lowrank : hc_lowrank + hc_count],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_two_stage_combine_and_mix",
    op_func=_hc_two_stage_combine_and_mix,
    fake_impl=_hc_two_stage_combine_and_mix_fake,
)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    `use_combine=False` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    w_down_inject_folded: torch.Tensor

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
        preserve_compiled_graph: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine
        self.preserve_compiled_graph = preserve_compiled_graph

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        vllm_config = get_current_vllm_config_or_none()
        up_quant_config = None
        if (
            os.getenv("VLLM_QWEN4EXP_GGUF_HC_UP_QUANT", "0") == "1"
            and vllm_config is not None
            and vllm_config.quant_config is not None
            and vllm_config.quant_config.get_name() == "gguf"
        ):
            up_quant_config = vllm_config.quant_config
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=up_quant_config,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

        # The two-stage skinny decode kernels need the norm affine folded into
        # the down+inject weight; process_weights_after_loading fills it.
        # Under VLLM_BATCH_INVARIANT this stays off, because the token-count
        # dispatch in the op would make outputs depend on batch size. The
        # kernels take only bf16 weights and activations.
        model_config = get_current_vllm_config().model_config
        act_dtype = config.params_dtype if model_config is None else model_config.dtype
        self.hc_two_stage_max_tokens = 0
        if (
            use_combine
            and not envs.VLLM_BATCH_INVARIANT
            and config.params_dtype == act_dtype == torch.bfloat16
            and rocm_aiter_ops.is_hc_two_stage_enabled()
        ):
            down_rows = self.hc_lowrank + self.hc_count + self.pad_size
            self.hc_two_stage_max_tokens = rocm_aiter_ops.hc_two_stage_max_tokens(
                self.hyper_hidden_size, down_rows, self.hc_count, self.hc_lowrank
            )
            if self.hc_two_stage_max_tokens:
                self.register_buffer(
                    "w_down_inject_folded",
                    torch.empty(
                        down_rows, self.hyper_hidden_size, dtype=config.params_dtype
                    ),
                    persistent=False,
                )
                logger.info_once(
                    "Using AITER FlyDSL two-stage HC combine_and_mix for <= %d tokens.",
                    self.hc_two_stage_max_tokens,
                )
            else:
                logger.warning_once(
                    "AITER FlyDSL two-stage HC combine_and_mix does not support "
                    "hidden size %d with hc_count %d and hc_lowrank %d; using "
                    "the Triton kernels.",
                    self.hyper_hidden_size,
                    self.hc_count,
                    self.hc_lowrank,
                )

    # hc_norm.weight requires grad, so outside no_grad the fold would keep its
    # fp32 intermediates alive through the buffer's autograd graph.
    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.hc_two_stage_max_tokens:
            w_down_inject = self.input_mix_weight_down_block_inject.weight
            assert isinstance(w_down_inject, torch.Tensor)
            self.w_down_inject_folded.copy_(
                rocm_aiter_ops.hc_fold_norm_weight(
                    w_down_inject, self.hc_norm.weight, self.hc_count
                )
            )

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        native = self._native_decode_mix(hidden_states)
        if native is not None:
            return native
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def prefill_tp2_mix(
        self,
        residual: torch.Tensor,
        block: torch.Tensor,
        injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Overlap TP2 reduction and gather with HC on disjoint token tiles.

        Residual and injection stay local across layers. The TP projections
        produce partial sums for all tokens and need all mixed rows back.
        """
        comm = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
        main, side = current_stream(), aux_stream()
        assert side is not None and comm is not None and not comm.disabled
        tokens, width = block.shape
        parts = 4 if tokens >= 14336 else 2
        if tokens % 2:
            block = torch.nn.functional.pad(block, (0, 0, 0, 1))
        # Pair corresponding tiles of both ranks for each reduce-scatter.
        # The last pair may be shorter, including a single padding row.
        pairs = block.view(2, -1, width).chunk(parts, dim=1)
        packed = [pair.contiguous() for pair in pairs]
        reduced = [torch.empty_like(pair[0]) for pair in packed]
        gathered = [torch.empty_like(pair) for pair in packed]
        states = []
        logits = []
        # Retain each gather source until the main stream has joined the side
        # stream, so the allocator cannot reuse it during the transfer.
        mixed = []
        side.wait_stream(main)
        comm.reduce_scatter(reduced[0], packed[0], stream=side)
        down = self.input_mix_weight_down_block_inject.weight.T.contiguous()
        # On gfx906 the full-width up GEMM and the much shorter tile
        # select different K reductions. Transpose the rank-256 activation
        # instead of the weight to retain the full-batch FP16 result.
        up = self.input_mix_weight_up.weight.T
        if parts == 2:
            up = up.contiguous()
        start = 0
        main.wait_stream(side)
        for i, shard in enumerate(reduced):
            if i + 1 < parts:
                comm.reduce_scatter(reduced[i + 1], packed[i + 1], stream=side)
            end = start + shard.shape[0]
            state, xn = _hc_combine_norm(
                residual[start:end],
                shard,
                injection[start:end],
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            projected = torch.mm(xn, down)
            lowrank = _hc_silu(projected[:, : self.hc_lowrank], self.hc_count)
            if parts == 4:
                lowrank = lowrank.T.contiguous().T
            gate = torch.mm(lowrank, up)
            mixed.append(_hc_gate_mix(xn, gate, self.hc_count))
            # Join the next reduction before enqueueing this gather, so
            # computing tile i+1 can overlap the transfer of tile i.
            side.wait_stream(main)
            main.wait_stream(side)
            comm.all_gather(gathered[i], mixed[i], stream=side)
            states.append(state)
            rank = self.hc_lowrank
            logits.append(projected[:, rank : rank + self.hc_count])
            start = end
        local_state = torch.cat(states)
        local_injection = torch.cat(logits)
        main.wait_stream(side)
        full_input = torch.cat(gathered, dim=1).view(-1, width)[:tokens]
        return local_state, full_input, local_injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm.
        """
        native = self._native_decode_mix(
            hidden_states, prev_block_output, prev_injection
        )
        if native is not None:
            return native
        if (
            self.hc_two_stage_max_tokens
            # LoRA wraps the projections after __init__, and the op reads their
            # weights directly, which would skip the adapter's delta.
            and isinstance(self.input_mix_weight_up, ReplicatedLinear)
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
        ):
            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.input_mix_weight_down_block_inject.weight,
                self.w_down_inject_folded,
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                self.hc_count,
                self.hc_lowrank,
                self.hc_two_stage_max_tokens,
            )

        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    def _native_decode_mix(
        self,
        residual: torch.Tensor,
        block: torch.Tensor | None = None,
        injection: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        hidden, count, rank = self.hidden_size, self.hc_count, self.hc_lowrank
        # Changing the graph before an unfused QK norm and RoPE can change
        # Inductor's FP16 rounding in the query projection.
        if self.preserve_compiled_graph and torch.compiler.is_compiling():
            return None
        if self.preserve_compiled_graph and residual.shape[0] > 4:
            return None
        mode = envs.VLLM_QWEN4EXP_NATIVE_HC_MIX
        if mode == "auto":
            # Full wave tiles avoid masked loads. Long projections use the
            # combined down/injection layout, including the padded tail.
            if count != 4 or hidden % 256 or rank % 64:
                return None
            if hidden > 2048 and not self.use_combine:
                return None
        elif mode != "1":
            return None
        if (
            envs.VLLM_BATCH_INVARIANT
            or residual.ndim != 2
            or residual.shape[1] != self.hyper_hidden_size
            or residual.dtype != torch.float16
            or not residual.is_cuda
            or not hasattr(torch.ops._rocm_C, "qwen4exp_hc_mix")
        ):
            return None

        # One wave handles up to 64 vectors of eight FP16 values. The norm
        # block keeps up to 16 elements per thread, with four streams per mix.
        if (
            not 1 <= count <= 4
            or not 0 < hidden <= 4096
            or hidden % 8
            or not 0 < rank <= 512
            or rank % 8
        ):
            return None

        down = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        up = self.input_mix_weight_up
        # The fused path reads weights directly. Let quantized layers, LoRA
        # wrappers and other linear methods execute their own forward.
        down_type = MergedColumnParallelLinear if self.use_combine else ReplicatedLinear
        if (
            type(down) is not down_type
            or type(up) is not ReplicatedLinear
            or type(down.quant_method)
            not in (UnquantizedLinearMethod, Qwen4ExpHCGemvMethod)
            or type(up.quant_method) is not UnquantizedLinearMethod
            or down.bias is not None
            or up.bias is not None
        ):
            return None

        rows = rank + count + self.pad_size if self.use_combine else rank
        norm = self.hc_norm.weight
        if (
            down.weight.shape != (rows, self.hyper_hidden_size)
            or up.weight.shape != (self.hyper_hidden_size, rank)
            or norm.numel() not in (hidden, self.hyper_hidden_size)
            or any(
                t.device != residual.device
                or t.dtype != torch.float16
                or not t.is_contiguous()
                for t in (norm, down.weight, up.weight)
            )
        ):
            return None
        if block is not None and (
            injection is None
            or block.shape != (residual.shape[0], hidden)
            or injection.shape != (residual.shape[0], count)
            or any(
                t.device != residual.device
                or t.dtype != torch.float16
                or t.stride(1) != 1
                for t in (block, injection)
            )
        ):
            return None

        state, mixed, logits = _hc_decode_mix_op(
            residual,
            block,
            injection,
            norm,
            down.weight,
            up.weight,
            self.config.rms_norm_eps,
            count,
            type(down.quant_method) is Qwen4ExpHCGemvMethod,
        )
        return (
            residual if block is None else state,
            mixed,
            logits if self.use_combine else None,
        )

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
