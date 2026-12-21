# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.qwen4_exp.amd.ops.qsa_decode import run_qsa_decode
from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata
from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadata
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="HIP native QSA submission"
)


@triton.jit
def _add_views(x, y, output, stride: tl.constexpr, N: tl.constexpr):
    offsets = tl.arange(0, N)
    tl.store(
        output + offsets, tl.load(x + offsets * stride) + tl.load(y + offsets * stride)
    )


@torch.inference_mode()
def test_native_qsa_replay_revalidates_aliases_offsets_strides_and_dtype():
    """A recorded view must follow its new owner or rebuild before writing."""
    from vllm.models.qwen4_exp.amd.ops.qsa_decode import QSADecodePlans, launch_qsa

    plans = QSADecodePlans()
    stream = torch.cuda.Stream()
    for active_stream in (torch.cuda.current_stream(), stream):
        with torch.cuda.stream(active_stream):
            for dtype in (torch.float16, torch.float32):
                for stride in (1, 2):
                    for alias_offset in (16, 16, None, 32, None, 16):
                        base = torch.arange(96, device="cuda", dtype=dtype)
                        x = base[: 16 * stride : stride]
                        y = (
                            base[alias_offset : alias_offset + 16 * stride : stride]
                            if alias_offset is not None
                            else (base + 100)[: 16 * stride : stride]
                        )
                        output = torch.full(
                            (16,), float("nan"), device="cuda", dtype=dtype
                        )

                        def body(x=x, y=y, output=output, stride=stride):
                            # New views force the recorder to resolve storage
                            # aliasing rather than Python object identity.
                            launch_qsa(
                                _add_views,
                                (1,),
                                x[:],
                                y[:],
                                output,
                                stride=stride,
                                N=16,
                            )

                        plans.run([x, y, output], (16,), body)
                        torch.testing.assert_close(output, x + y, atol=0, rtol=0)
    stream.synchronize()


def _attention(
    tmp_path,
    mrope,
    token_topk,
    context_length,
    compilation_config=None,
    kv_cache_dtype="auto",
    interleaved=False,
):
    from transformers import Qwen4ExpTextConfig

    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention

    rope = {
        "rope_type": "default",
        "rope_theta": 1000000.0,
        "partial_rotary_factor": 0.25,
    }
    if mrope:
        rope["mrope_section"] = [11, 11, 10]
        rope["mrope_interleaved"] = interleaved
    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        hidden_size=640,
        num_attention_heads=12,
        num_key_value_heads=1,
        head_dim=256,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=token_topk,
        indexer_compress_ratio=4,
        max_position_embeddings=8192,
        rope_parameters=rope,
        eos_token_id=1,
        ple_layer_ids=[],
    )
    config.save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="half", max_model_len=8192),
        cache_config=CacheConfig(cache_dtype=kv_cache_dtype),
        compilation_config=compilation_config or CompilationConfig(),
        scheduler_config=SchedulerConfig(
            max_model_len=8192,
            max_num_batched_tokens=8192,
            max_num_seqs=1,
            is_encoder_decoder=False,
        ),
    )
    with set_current_vllm_config(vllm_config):
        attn = Qwen4ExpQSAAttention(
            vllm_config=vllm_config,
            config=config,
            layer_id=0,
            prefix="model.layers.0.self_attn",
        ).to(device="cuda", dtype=torch.float16)
    for parameter in attn.parameters():
        parameter.normal_(std=0.01)
    # Bind cache storage just as the model runner does, using real owners.
    pages = (context_length + 7) // 16 + 1
    kv = torch.randn(pages, 1, 16, 512, device="cuda", dtype=torch.float16)
    if kv_cache_dtype == "int8_per_token_head":
        spec = attn.get_attn_backend().customize_spec(
            attn.get_kv_cache_config(vllm_config).spec
        )
        cache = torch.empty(
            pages,
            1,
            16,
            spec.state_content_size_bytes,
            dtype=torch.int8,
            device="cuda",
        )
        attn.bind_kv_cache(cache)
        k, v = kv.reshape(-1, 1, 512).split(256, dim=-1)
        slots = torch.arange(pages * 16, device="cuda")
        attn.impl.do_kv_cache_update(attn, k.contiguous(), v.contiguous(), cache, slots)
    else:
        attn.bind_kv_cache(kv)
    raw_cache = attn.indexer.raw_key_cache
    raw_cache.kv_cache = torch.randn(
        2, 4, 1, 140 if mrope else 128, device="cuda", dtype=torch.float16
    )
    if mrope:
        group_start = (context_length - 1) // 4 * 4
        raw_cache.kv_cache[..., 128:].zero_()
        raw_cache.kv_cache[1, :, 0, 128:].view(torch.int64).copy_(
            torch.arange(group_start, group_start + 4, device="cuda")[:, None].expand(
                4, 3
            )
        )
    attn.indexer.compressed_key_cache.kv_cache = torch.randn(
        pages, 4, 1, 128, device="cuda", dtype=torch.float16
    )
    return attn, vllm_config


@pytest.mark.parametrize("mrope", [False, True])
@pytest.mark.parametrize("token_topk", [32, 2048])
@pytest.mark.parametrize("context_length", [3, 32, 4096, 4097, 4608])
@torch.inference_mode()
def test_native_qsa_rebinds_inputs_metadata_and_preserves_cache_updates(
    tmp_path, dist_init, mrope, token_topk, context_length
):
    """Replay exact kernels over advancing state with freshly allocated inputs."""
    torch.manual_seed(4047)
    attn, _ = _attention(tmp_path, mrope, token_topk, context_length)
    reference, _ = _attention(tmp_path, mrope, token_topk, context_length)
    reference.load_state_dict(attn.state_dict())
    for step, position in enumerate(range(context_length - 1, context_length + 7)):
        reference.kv_cache = attn.kv_cache.clone()
        reference.indexer.raw_key_cache.kv_cache = (
            attn.indexer.raw_key_cache.kv_cache.clone()
        )
        reference.indexer.compressed_key_cache.kv_cache = (
            attn.indexer.compressed_key_cache.kv_cache.clone()
        )
        hidden = torch.randn(1, 640, device="cuda", dtype=torch.float16)
        qkv = torch.randn(1, 2 * 13 * 256, device="cuda", dtype=torch.float16)
        pos = torch.tensor([position], device="cuda")
        positions = pos.repeat(3, 1) if mrope else pos
        table = torch.arange(attn.kv_cache.shape[0], device="cuda", dtype=torch.int32)[
            None
        ]
        mapping = torch.tensor(
            [0 if step != 6 else -1], device="cuda", dtype=torch.int32
        )
        common_slot_mapping = torch.where(mapping >= 0, pos, -1)
        raw = QSAIndexerMetadata(
            num_actual_tokens=1,
            slot_mapping=torch.tensor([4 + position % 4], device="cuda"),
            common_slot_mapping=common_slot_mapping,
            block_table=torch.tensor([[1]], device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            logical_positions=pos,
            token_to_req=mapping,
            seq_lens=torch.tensor([position + 1], device="cuda", dtype=torch.int32),
            visible_blocks=torch.tensor([(position + 1) // 4], device="cuda"),
            k_work_metadata=torch.empty((0, 2), device="cuda", dtype=torch.int32),
            num_decodes=1,
            num_decode_tokens=1,
            num_prefills=0,
            num_prefill_tokens=0,
            max_query_len=1,
            decode_query_len=1,
            max_seq_len=position + 1,
            storage_block_size=4,
            compress_ratio=4,
        )
        compressed = QSAIndexerMetadata(
            slot_mapping=torch.tensor(
                [position // 4 if position % 4 == 3 else -1], device="cuda"
            ),
            k_work_metadata=torch.tensor([[0, 0]], device="cuda", dtype=torch.int32),
            common_slot_mapping=common_slot_mapping,
            block_table=table,
            token_to_req=mapping,
            logical_positions=pos,
            seq_lens=torch.tensor([position + 1], device="cuda", dtype=torch.int32),
            query_start_loc=raw.query_start_loc,
            visible_blocks=raw.visible_blocks,
            num_actual_tokens=1,
            num_decodes=1,
            num_decode_tokens=1,
            num_prefills=0,
            num_prefill_tokens=0,
            max_query_len=1,
            decode_query_len=1,
            max_seq_len=position + 1,
            storage_block_size=4,
            compress_ratio=4,
        )
        main = Qwen4ExpQSAMetadata(
            slot_mapping=pos,
            block_table=table,
            num_actual_tokens=1,
            max_query_len=1,
        )
        output = torch.full(
            (1, 12, 256), float("nan"), device="cuda", dtype=torch.float16
        )
        expected = torch.empty_like(output)
        gate = torch.empty_like(output)
        expected_gate = torch.empty_like(output)
        q, key = reference.indexer.project(hidden)
        iq, (mq, _) = reference.indexer._fused_prepare(
            q,
            key,
            positions,
            raw,
            compressed,
            reference,
            qkv,
            main.slot_mapping,
            expected_gate,
        )
        reference.indexer._select(iq, compressed, reference.topk_indices_buffer[:1])
        reference.impl.forward(
            reference, mq, reference.kv_cache, main, expected, token_to_req=mapping
        )
        run_qsa_decode(
            attn, hidden, positions, qkv, output, gate, main, raw, compressed
        )
        for actual, wanted in [
            (output, expected),
            (gate, expected_gate),
            (attn.kv_cache, reference.kv_cache),
            (attn.topk_indices_buffer[:1], reference.topk_indices_buffer[:1]),
            (
                attn.indexer.raw_key_cache.kv_cache,
                reference.indexer.raw_key_cache.kv_cache,
            ),
            (
                attn.indexer.compressed_key_cache.kv_cache,
                reference.indexer.compressed_key_cache.kv_cache,
            ),
        ]:
            if actual.dtype == torch.int32:
                # The existing atomic top-k emits an unordered selection.
                actual = actual.sort().values
                wanted = wanted.sort().values
            if actual is output and context_length > 32:
                # Different valid index orders change FP16 reduction rounding.
                torch.testing.assert_close(actual, wanted, rtol=2e-3, atol=2e-3)
            else:
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    # Compressed columns grow every four tokens, but only a capacity boundary
    # should rebuild the plan. Exact visible lengths still change on the GPU.
    builds = 2 if context_length in (4096, 4608) else 1
    assert attn._native_decode_plans.builds == builds
    assert attn._native_decode_plans.replays == 8 - builds


@pytest.mark.parametrize("token_topk", [32, 2048])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "int8_per_token_head"])
@torch.inference_mode()
def test_native_qsa_two_token_decode_matches_generic_path(
    tmp_path, dist_init, monkeypatch, token_topk, kv_cache_dtype
):
    """Speculative verification replays a recorded two-row chain over fresh
    inputs and keeps the generic path's outputs and cache updates."""
    from vllm.forward_context import set_forward_context

    torch.manual_seed(4047)
    attn, vllm_config = _attention(
        tmp_path, False, token_topk, 32, kv_cache_dtype=kv_cache_dtype
    )
    generic, _ = _attention(
        tmp_path, False, token_topk, 32, kv_cache_dtype=kv_cache_dtype
    )
    generic.load_state_dict(attn.state_dict())
    generic.kv_cache.copy_(attn.kv_cache)
    generic.indexer.raw_key_cache.kv_cache.copy_(attn.indexer.raw_key_cache.kv_cache)
    generic.indexer.compressed_key_cache.kv_cache.copy_(
        attn.indexer.compressed_key_cache.kv_cache
    )
    steps = 8
    for step in range(steps):
        first = 31 + 2 * step
        pos = torch.tensor([first, first + 1], device="cuda")
        mapping = torch.zeros(2, device="cuda", dtype=torch.int32)
        table = torch.arange(attn.kv_cache.shape[0], device="cuda", dtype=torch.int32)[
            None
        ]
        lengths = torch.tensor([first + 2], device="cuda", dtype=torch.int32)
        decode = dict(
            num_actual_tokens=2,
            num_decodes=1,
            num_decode_tokens=2,
            num_prefills=0,
            num_prefill_tokens=0,
            max_query_len=2,
            decode_query_len=2,
            max_seq_len=first + 2,
            storage_block_size=4,
            compress_ratio=4,
        )
        raw = QSAIndexerMetadata(
            slot_mapping=torch.tensor(
                [4 + first % 4, 4 + (first + 1) % 4], device="cuda"
            ),
            common_slot_mapping=pos.clone(),
            block_table=torch.tensor([[1]], device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], device="cuda", dtype=torch.int32),
            logical_positions=pos,
            token_to_req=mapping,
            seq_lens=lengths,
            visible_blocks=torch.tensor([(first + 2) // 4], device="cuda"),
            k_work_metadata=torch.empty((0, 2), device="cuda", dtype=torch.int32),
            **decode,
        )
        compressed = QSAIndexerMetadata(
            slot_mapping=torch.tensor(
                [p // 4 if p % 4 == 3 else -1 for p in (first, first + 1)],
                device="cuda",
            ),
            k_work_metadata=torch.tensor([[0, 0]], device="cuda", dtype=torch.int32),
            common_slot_mapping=pos.clone(),
            block_table=table,
            token_to_req=mapping,
            logical_positions=pos,
            seq_lens=lengths,
            query_start_loc=raw.query_start_loc,
            visible_blocks=raw.visible_blocks,
            **decode,
        )
        main = Qwen4ExpQSAMetadata(
            slot_mapping=pos,
            block_table=table,
            num_actual_tokens=2,
            max_query_len=2,
        )
        metadata = {
            attn.layer_name: main,
            attn.indexer.raw_key_cache.prefix: raw,
            attn.indexer.compressed_key_cache.prefix: compressed,
        }
        hidden = torch.randn(2, 640, device="cuda", dtype=torch.float16)
        qkv = torch.randn(2, 2 * 13 * 256, device="cuda", dtype=torch.float16)
        outputs = []
        for layer, native in ((attn, "1"), (generic, "0")):
            monkeypatch.setenv("VLLM_QWEN4EXP_NATIVE_QSA_DECODE", native)
            output = torch.full(
                (2, 12, 256), float("nan"), device="cuda", dtype=torch.float16
            )
            gate = torch.empty_like(output)
            with set_forward_context(metadata, vllm_config, num_tokens=2):
                layer._run_qsa(
                    hidden, pos, None, None, None, output, qkv=qkv, gate=gate
                )
            outputs.append((output, gate))
        for actual, wanted in zip(outputs[0], outputs[1]):
            torch.testing.assert_close(actual, wanted, rtol=2e-3, atol=2e-3)
    for actual, wanted in (
        (attn.kv_cache, generic.kv_cache),
        (attn.indexer.raw_key_cache.kv_cache, generic.indexer.raw_key_cache.kv_cache),
        (
            attn.indexer.compressed_key_cache.kv_cache,
            generic.indexer.compressed_key_cache.kv_cache,
        ),
    ):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    torch.testing.assert_close(
        attn.topk_indices_buffer[:2].sort(dim=1).values.int(),
        generic.topk_indices_buffer[:2].sort(dim=1).values.int(),
        rtol=0,
        atol=0,
    )
    # Every step allocates fresh inputs; only the recording should build.
    assert attn._native_decode_plans.builds == 1
    assert attn._native_decode_plans.replays == steps - 1


@torch.inference_mode()
def test_int8_visual_prefill_preserves_current_kv_precision(tmp_path, dist_init):
    """Use original KV for visual attention but commit the usual INT8 pages."""
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadataBuilder
    from vllm.platforms.rocm import on_gfx906

    torch.manual_seed(4047)
    n = 24
    attn, config = _attention(
        tmp_path, True, 32, n, kv_cache_dtype="int8_per_token_head", interleaved=True
    )
    reference, ref_config = _attention(tmp_path, True, 32, n, interleaved=True)
    assert attn.use_fused_qsa_prepare
    reference.load_state_dict(attn.state_dict())
    pos = torch.arange(n, device="cuda")
    positions = torch.stack((pos, pos // 4, pos % 4))
    common = create_common_attn_metadata(
        BatchSpec([n], [n]), 16, pos.device, arange_block_indices=True
    )
    # Reverse the physical pages so logical positions cannot stand in for slots.
    common.block_table_tensor = common.block_table_tensor.flip(1)
    common.slot_mapping = (1 - pos // 16) * 16 + pos % 16
    main = Qwen4ExpQSAMetadata(n, n, common.block_table_tensor, common.slot_mapping)
    metadata = {attn.layer_name: main}
    for cache in (attn.indexer.raw_key_cache, attn.indexer.compressed_key_cache):
        spec = cache.get_kv_cache_config(config).spec
        builder = QSAIndexerMetadataBuilder(spec, [cache.prefix], config, pos.device)
        metadata[cache.prefix] = builder.build(0, common)
    hidden = torch.randn(n, 640, device="cuda", dtype=torch.float16)

    def run(layer, cfg, visual):
        main.is_mm_prefill = visual
        with set_forward_context(metadata, cfg, num_tokens=n):
            return layer(positions, hidden)

    expected = run(reference, ref_config, True)
    attn.kv_cache.fill_(-42)
    quantized = run(attn, config, False)
    expected_cache = attn.kv_cache.clone()
    attn.kv_cache.fill_(-42)
    actual = run(attn, config, True)
    assert not torch.equal(quantized, expected)
    torch.testing.assert_close(
        actual, expected if on_gfx906() else quantized, rtol=0, atol=0
    )
    assert torch.equal(attn.kv_cache, expected_cache)


@torch.inference_mode()
def test_eager_qsa_forward_preserves_compiled_boundary(tmp_path, dist_init):
    """Eager profile calls and Dynamo graphs use their intended QSA entry."""
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
    from vllm.forward_context import set_forward_context
    from vllm.platforms.rocm import on_gfx906

    attn, config = _attention(
        tmp_path,
        False,
        32,
        3,
        CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE),
    )
    hidden = torch.randn(1, 640, device="cuda", dtype=torch.float16)
    positions = torch.tensor([0], device="cuda", dtype=torch.int64)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    with set_forward_context(None, config):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile:
            expected = attn(positions, hidden)
        opaque = any(
            event.key == "vllm::qwen4_exp_qsa_prepare_with_output"
            for event in profile.key_averages()
        )
        assert opaque == (not on_gfx906())
        compiled = torch.compile(attn, backend=backend, fullgraph=True)
        actual = compiled(positions, hidden)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert graphs
    assert all(
        any("qwen4_exp_qsa_prepare_with_output" in str(n.target) for n in g.graph.nodes)
        for g in graphs
    )
