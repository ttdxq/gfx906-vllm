# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gguf
import pytest
import torch

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
    GGUFMoEExpertCache,
    GGUFResidentWorkspace,
    install_gguf_resident_workspace,
)
from vllm.model_executor.layers.quantization.gguf_moe_staging import GGUFMoEStaging
from vllm.model_executor.offloader import UVAOffloader
from vllm.platforms import current_platform


@torch.inference_mode()
def test_expert_cache_workspace_reload_and_failure(tmp_path, monkeypatch):
    from transformers import Qwen4ExpTextConfig

    from vllm.config import CUDAGraphMode, DeviceConfig, ModelConfig, VllmConfig
    from vllm.forward_context import (
        ForwardContext,
        get_forward_context,
        override_forward_context,
    )
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"], eos_token_id=1, ple_layer_ids=[]
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="half",
            max_model_len=4096,
            quantization="gguf",
            enforce_eager=True,
        ),
        device_config=DeviceConfig(device="cpu"),
    )

    class MoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_qweight = torch.nn.Parameter(
                torch.arange(16, dtype=torch.uint8), requires_grad=False
            )

        def load_weights(self, weights):
            for name, tensor in weights:
                param = self.get_parameter(name)
                param.weight_loader(param, tensor)
            return {"w13_qweight"}

        def forward(self, during_loan=None):
            kwargs = get_forward_context().additional_kwargs
            workspace = kwargs.get("gguf_resident_workspace")
            if workspace is None:
                return False
            scratch = workspace.borrow(self.w13_qweight, 8)
            assert scratch is not None
            scratch.zero_()
            if during_loan is not None:
                during_loan()
            return True

    model = MoE()
    record_metadata_for_reloading(model)
    weight = model.w13_qweight
    monkeypatch.delenv("VLLM_GGUF_MOE_RESIDENT_WORKSPACE", raising=False)
    install_gguf_resident_workspace(model, config)
    with override_forward_context(ForwardContext({}, {}, {}, is_decode=False)):
        assert not model()
    GGUFResidentWorkspace(weight, weight[:8].clone()).install(model)
    assert list(model.state_dict()) == ["w13_qweight"]

    def reload(value, fail=False, checkpoint=False):
        def updates():
            yield "w13_qweight", torch.full_like(weight, value)
            if fail:
                raise ValueError("partial reload")

        reload_weights(config, model, updates(), None, is_checkpoint_format=checkpoint)

    context = ForwardContext({}, {}, {}, is_decode=False)
    with override_forward_context(context):
        reload(7)
        assert model()
        assert torch.equal(weight, torch.full_like(weight, 7))
        with pytest.raises(RuntimeError, match="during a forward"):
            model(lambda: reload(8))
        assert not context.additional_kwargs
        assert torch.equal(weight, torch.full_like(weight, 7))
        with pytest.raises(ValueError, match="partial reload"):
            reload(9, fail=True)
        assert not model()
        assert torch.equal(weight, torch.full_like(weight, 9))
        reload(11, checkpoint=True)
        assert model()
        assert torch.equal(weight, torch.full_like(weight, 11))
        context.cudagraph_runtime_mode = CUDAGraphMode.FULL
        assert not model()
        context.cudagraph_runtime_mode = CUDAGraphMode.NONE
        context.is_decode = True
        assert not model()
        assert not context.additional_kwargs


@torch.inference_mode()
def test_expert_cache_workspace_survives_exception_and_graph_replay():
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.quantization import gguf as gg

    torch.manual_seed(732)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    experts, tokens, width, top_k = 8, 64, 256, 2
    kind = gguf.GGMLQuantizationType.Q8_0

    def weight(rows):
        w = torch.randn(experts, rows, width) * 0.01
        return torch.from_numpy(gguf.quantize(w.numpy(), kind)).to(device)

    w1, w2 = weight(2 * width), weight(width)
    original = w1.clone()
    routes = torch.randint(experts, (tokens, top_k), dtype=torch.int32, device=device)
    routes[::4, 0] = -1
    gains = torch.full((tokens, top_k), 0.5, device=device)
    x = torch.randn(tokens, width, dtype=torch.float16, device=device)

    class MoE(torch.nn.Module):
        def forward(self, rows, fail=False):
            result = gg.fused_moe_gguf(
                x[:rows], w1, w2, gains[:rows], routes[:rows], kind, kind, "silu"
            )
            if fail:
                assert not torch.equal(w1, original)
                raise ValueError("after down projection")
            return result

    model = MoE()
    expected = model(tokens)
    expected_decode = model(1).clone()
    GGUFResidentWorkspace(w1, w1.cpu().flatten().pin_memory()).install(model)
    with override_forward_context(ForwardContext({}, {}, {}, is_decode=False)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            decoded = model(1)
        with pytest.raises(ValueError, match="after down projection"):
            model(tokens, fail=True)
        assert torch.equal(w1, original)
        actual = model(tokens)
        graph.replay()
        torch.testing.assert_close(decoded, expected_decode, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(w1, original)


@pytest.mark.parametrize(
    "variant",
    ["supported", "qwen3_5", "non_gguf", "float32", "non_eager", "batch", "dbo"],
)
def test_flash_gguf_default_policy_uses_text_config(tmp_path, variant):
    from transformers import Qwen4ExpTextConfig

    from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
    from vllm.model_executor.layers.quantization.gguf_moe_staging import (
        use_gfx906_qwen4exp_decode_defaults,
    )

    Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"], eos_token_id=1, ple_layer_ids=[]
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="half",
            max_model_len=4096,
            quantization="gguf",
            enforce_eager=True,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1, max_model_len=4096, is_encoder_decoder=False
        ),
    )
    assert config.model_config.hf_text_config.model_type == "qwen4_exp_text"
    if variant == "qwen3_5":
        config.model_config.hf_text_config.model_type = "qwen3_5"
    elif variant == "non_gguf":
        config.model_config.quantization = None
    elif variant == "float32":
        config.model_config.dtype = torch.float32
    elif variant == "non_eager":
        config.model_config.enforce_eager = False
    elif variant == "batch":
        config.scheduler_config.max_num_seqs = 2
    elif variant == "dbo":
        config.parallel_config.enable_dbo = True
    supported = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        supported = on_gfx906()
    assert use_gfx906_qwen4exp_decode_defaults(config) == (
        variant in ("supported", "batch") and supported
    )


@pytest.mark.parametrize(
    "variant",
    [
        "default",
        "disabled",
        "eager",
        "batch",
        "batch5",
        "mtp1",
        "no_mtp",
        "no_mtp_batch",
    ],
)
def test_expert_graph_default_respects_execution_overrides(
    tmp_path, monkeypatch, variant
):
    from transformers import Qwen4ExpTextConfig

    from vllm.config import (
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        SpeculativeConfig,
    )
    from vllm.model_executor.layers.quantization.gguf_moe_staging import (
        gfx906_gguf_expert_graph_fallback,
        supports_gfx906_gguf_expert_graph,
    )

    monkeypatch.delenv("VLLM_GGUF_MOE_EXPERT_GRAPH", raising=False)
    monkeypatch.delenv("VLLM_GGUF_MOE_EXPERT_CACHE", raising=False)
    Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        eos_token_id=1,
        ple_layer_ids=[],
        num_nextn_predict_layers=1,
    ).save_pretrained(tmp_path)
    model = ModelConfig(
        model=str(tmp_path),
        dtype="half",
        max_model_len=4096,
        quantization="gguf",
        enforce_eager=variant == "eager",
    )
    parallel = ParallelConfig()
    scheduler = SchedulerConfig(
        max_num_seqs={"batch": 2, "batch5": 5, "no_mtp_batch": 256}.get(variant, 1),
        max_model_len=4096,
        is_encoder_decoder=False,
    )
    spec = (
        None
        if variant in ("no_mtp", "no_mtp_batch")
        else SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1 if variant == "mtp1" else 2,
            target_model_config=model,
            target_parallel_config=parallel,
        )
    )
    if variant == "disabled":
        monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_GRAPH", "0")
    supported = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        supported = on_gfx906()
    expected = variant in ("default", "no_mtp", "no_mtp_batch") and supported
    assert (
        supports_gfx906_gguf_expert_graph(model, parallel, scheduler, spec) == expected
    )
    if supported and variant in ("default", "no_mtp", "no_mtp_batch"):
        reason = gfx906_gguf_expert_graph_fallback(model, parallel, scheduler, None)
        assert reason is None


@pytest.mark.parametrize("top_k", [2, 10])
@pytest.mark.parametrize(
    "num_tokens,experts",
    [(1, 16), (2, 16), (3, 16), (5, 16), (8, 16), (9, 16), (12, 96)],
)
@pytest.mark.parametrize("cache_env", [None, "1"])
@torch.inference_mode()
def test_cached_fused_moe_matches_original(
    monkeypatch, top_k, num_tokens, experts, cache_env
):
    from vllm.model_executor.layers.quantization import gguf as gg
    from vllm.model_executor.layers.quantization import gguf_moe_expert_cache as ec
    from vllm.model_executor.layers.quantization import gguf_moe_staging as gs

    device = torch.device("cuda", torch.accelerator.current_device_index())
    module = torch.nn.Module()
    for name, shape in [("w1", (experts, 512, 256)), ("w2", (experts, 256, 256))]:
        packed = gguf.quantize(
            (torch.randn(shape) * 0.01).numpy(), gguf.GGMLQuantizationType.Q8_0
        )
        module.register_parameter(
            name,
            torch.nn.Parameter(torch.from_numpy(packed).cuda(), requires_grad=False),
        )
    UVAOffloader(2**30, {"w1", "w2"}).wrap_modules(iter([module]))
    pool = GGUFMoEStaging(device, 2**20)
    cache = GGUFMoEExpertCache(device, pool)
    monkeypatch.setitem(gs._STAGING, device, pool)
    monkeypatch.setitem(ec._CACHES, device, cache)
    prompt = torch.randint(experts, (32, top_k), device=device, dtype=torch.int32)
    x = torch.randn(num_tokens, 256, device=device, dtype=torch.float16)
    routes = prompt[:num_tokens]
    weights = torch.softmax(torch.randn(num_tokens, top_k, device=device), dim=-1)
    args = (x, module.w1, module.w2, weights, routes, 8, 8, "silu", True, True)
    monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE", "0")
    cache_supported = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        cache_supported = on_gfx906()
    sparse = 4 * num_tokens * top_k <= experts
    with monkeypatch.context() as reference:
        if sparse and cache_supported:
            # Compare the same MMVQ arithmetic with and without resident pointers.
            reference.setattr(gg, "_gguf_moe_mmq_min_tokens", lambda: num_tokens + 1)
        expected = gg.fused_moe_gguf(*args, expert_cache_default=True).clone()
    assert cache.steps == 0
    if cache_env is None:
        monkeypatch.delenv("VLLM_GGUF_MOE_EXPERT_CACHE", raising=False)
    else:
        monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE", cache_env)
    cache.observe(module.w1, module.w2, prompt)
    for _ in range(3):
        actual = gg.fused_moe_gguf(
            *args,
            expert_cache_default=True,
            expert_cache_decode_tokens=num_tokens,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    use_mmvq = num_tokens < gg._gguf_moe_mmq_min_tokens() or sparse
    assert cache.steps == (3 if cache_supported and use_mmvq else 0)


@pytest.mark.parametrize("interval", [1, 4])
@pytest.mark.parametrize("async_routes", [False, True])
@pytest.mark.parametrize("fused_refresh_pointers", [False, True])
@torch.inference_mode()
def test_expert_cache_retains_refreshes_and_rebuilds(
    monkeypatch, interval, async_routes, fused_refresh_pointers
):
    """Exercise real UVA misses, retained HBM hits and prefill scratch reuse."""
    monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH", str(interval))
    monkeypatch.setenv("VLLM_GGUF_MOE_ASYNC_ROUTES", str(int(async_routes)))
    monkeypatch.setenv(
        "VLLM_GGUF_MOE_REFRESH_POINTERS", str(int(fused_refresh_pointers))
    )
    device = torch.device("cuda", torch.accelerator.current_device_index())
    layers = []
    for i in range(2):
        layer = torch.nn.Module()
        for name in ("w1", "w2"):
            data = gguf.quantize(
                (torch.randn(8, 32, 256) * (0.01 + i)).numpy(),
                gguf.GGMLQuantizationType.Q8_0,
            )
            layer.register_parameter(
                name,
                torch.nn.Parameter(torch.from_numpy(data).cuda(), requires_grad=False),
            )
        UVAOffloader(2**30, {"w1", "w2"}).wrap_modules(iter([layer]))
        layers.append(layer)
    pair_bytes = sum(w[0].numel() for w in layers[0].parameters())
    pool = GGUFMoEStaging(device, 4 * pair_bytes)
    cache = GGUFMoEExpertCache(device, pool)
    prompt = torch.tensor([[7, 2]] * 32, device=device, dtype=torch.int32)
    for layer in layers:
        assert cache.observe(layer.w1, layer.w2, prompt) is None
    routes = prompt[:1]
    x = torch.randn(1, 256, device=device, dtype=torch.float16)
    quant_x = ops.ggml_quantize_row_q8_1(x)

    def check(layer, ids):
        entry = cache.observe(layer.w1, layer.w2, ids)
        assert entry is not None
        assert entry.slots == 2
        for weight, pointers in zip(entry.weights, entry.pointers):
            expected = ops.ggml_moe_q8_vec(
                quant_x, weight, ids, 2, 8, 32, 1, 256, x.dtype
            )
            actual = torch.ops._C.ggml_moe_q8_vec_indirect(
                quant_x, pointers, ids, 8, 32, 1, 256, x.dtype
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return entry

    for _ in range(3):
        for layer in layers:
            entry = check(layer, routes)
            assert entry.resident[7] and entry.resident[2]
    assert cache.refreshes == (3 if interval == 1 else 1)
    for entry in cache.entries.values():
        # Periodic refresh must not copy experts already in the same slots.
        assert entry.stats[3].item() == 2 * pair_bytes
    refreshes = cache.refreshes
    miss = torch.tensor([[0, 6]], device=device, dtype=torch.int32)
    for layer in layers:
        entry = check(layer, miss)
        assert entry.stats[0].item() == 8
        assert entry.stats[1].item() == 6
        assert entry.stats[2].item() == 2 * pair_bytes
    # Invalidate before the prefill staging lease overwrites every cached byte.
    new_prompt = torch.tensor([[1, 5]] * 32, device=device, dtype=torch.int32)
    for layer in layers:
        assert cache.observe(layer.w1, layer.w2, new_prompt) is None
        with pool.lease():
            assert pool.buffer is not None
            pool.buffer.fill_(255)
    for layer in layers:
        entry = check(layer, new_prompt[:1])
        assert entry.resident[1] and entry.resident[5]
        assert entry.stats[0].item() == 2
        assert entry.stats[1].item() == 2
    assert cache.refreshes == refreshes + (2 if interval == 1 else 1)
    # Another staging user can invalidate the allocation without observing routes.
    with pool.lease():
        assert pool.buffer is not None
        pool.buffer.fill_(255)
    refreshes = cache.refreshes
    check(layers[0], new_prompt[:1])
    assert cache.refreshes == refreshes + 1
    tiny = GGUFMoEExpertCache(device, GGUFMoEStaging(device, 1))
    assert tiny.observe(layers[0].w1, layers[0].w2, prompt) is None
    assert tiny.observe(layers[0].w1, layers[0].w2, routes) is None
    entry = next(iter(tiny.entries.values()))
    assert entry.slots == 0
    assert entry.stats[3].item() == 0
    for weight, pointers in zip(entry.weights, entry.pointers):
        expected = (
            torch.arange(8, device=device) * weight[0].numel() + weight.data_ptr()
        )
        torch.testing.assert_close(pointers, expected)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(RuntimeError, match="one eager model stream"),
    ):
        cache.observe(layers[0].w1, layers[0].w2, routes)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 4])
@torch.inference_mode()
def test_expert_graph_replays_after_staging_reuses_resident_memory(
    monkeypatch, batch_size
):
    """Captured MMVQ must read the refreshed addresses after prefill reuse."""
    from vllm.model_executor.layers.quantization import gguf as gg
    from vllm.model_executor.layers.quantization import gguf_moe_expert_cache as ec
    from vllm.model_executor.layers.quantization import gguf_moe_staging as gs

    if not current_platform.is_rocm():
        pytest.skip("expert graph uses the ROCm GGUF kernels")
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906():
        pytest.skip("expert graph requires gfx906")
    monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE", "1")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    torch.manual_seed(713)
    layer = torch.nn.Module()
    for name, shape in (("w1", (8, 512, 256)), ("w2", (8, 256, 256))):
        data = gguf.quantize(
            (torch.randn(shape) * 0.01).numpy(), gguf.GGMLQuantizationType.Q8_0
        )
        layer.register_parameter(
            name, torch.nn.Parameter(torch.from_numpy(data).to(device), False)
        )
    UVAOffloader(2**30, {"w1", "w2"}).wrap_modules(iter([layer]))
    pool = GGUFMoEStaging(device, 2 * (layer.w1[0].numel() + layer.w2[0].numel()))
    cache = GGUFMoEExpertCache(device, pool)
    monkeypatch.setitem(gs._STAGING, device, pool)
    monkeypatch.setitem(ec._CACHES, device, cache)
    routes = torch.tensor([[2, 3]] * batch_size, device=device, dtype=torch.int32)
    x = torch.randn(batch_size, 256, device=device, dtype=torch.float16)
    gains = torch.full((batch_size, 2), 0.5, device=device)

    def forward():
        return gg._fused_moe_gguf(
            x, layer.w1, layer.w2, gains, routes, 8, 8, "silu", True, True
        )

    def replay_and_check():
        expected = torch.ops._C.ggml_moe_decode_silu(
            x, layer.w1, layer.w2, routes, gains, 8, 8, None, None
        )
        cache.prepare_graph_replay(batch_size)
        graph.replay()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    current = torch.cuda.current_stream()
    capture = torch.cuda.Stream()
    with cache.capture_decode():
        capture.wait_stream(current)
        with torch.cuda.stream(capture):
            forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture):
            output = forward()

    entry = next(iter(cache.entries.values()))
    addresses = tuple(p.data_ptr() for p in entry.pointers)
    replay_and_check()
    assert entry.resident[2] and entry.resident[3]
    updated = [[1, 5]] * batch_size
    if batch_size > 1:
        updated[-1] = [-1, 5]
    routes.copy_(torch.tensor(updated, device=device))
    cache.observe(layer.w1, layer.w2, routes, offloaded=(True, True), is_decode=False)
    with pool.lease():
        assert pool.buffer is not None
        pool.buffer.fill_(255)
    replay_and_check()
    assert entry.resident[1] and entry.resident[5]
    assert cache.steps == 1
    assert tuple(p.data_ptr() for p in entry.pointers) == addresses

    assert pool.buffer is not None
    replacement = torch.full_like(pool.buffer, 255)
    cache.restore_pool(replacement, replacement.numel())
    replay_and_check()
    assert tuple(p.data_ptr() for p in entry.pointers) == addresses

    cache.restore_pool(torch.empty(0, device=device, dtype=torch.uint8), 0)
    replay_and_check()
    assert not entry.resident.any()
    assert tuple(p.data_ptr() for p in entry.pointers) == addresses


@torch.inference_mode()
def test_padding_routes_survive_compact_staging_without_counting_as_experts():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    w1 = torch.arange(8, dtype=torch.uint8, device=device).view(8, 1, 1)
    w2 = w1.clone()
    pool = GGUFMoEStaging(device, 2**20)
    cache = GGUFMoEExpertCache(device, pool)
    routes = torch.tensor([[3, -1], [-1, 0]], dtype=torch.int32, device=device)
    cache.observe(w1, w2, routes, is_decode=False)
    (entry,) = cache.entries.values()
    torch.testing.assert_close(
        entry.counts,
        torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], device=device),
    )

    with pool.lease(routes, 8, compact=True):
        staged = pool.stage(w1, True)
        remapped = pool.remap_topk_ids(routes)
        torch.testing.assert_close(remapped >= 0, routes >= 0)
        valid = routes >= 0
        torch.testing.assert_close(staged[remapped[valid]], w1[routes[valid]])


def test_decode_staging_widths(monkeypatch):
    from vllm.model_executor.layers.quantization.gguf import _decode_staging_widths

    flag = "VLLM_GGUF_MOE_DECODE_STAGING"
    monkeypatch.delenv(flag, raising=False)
    assert _decode_staging_widths(True, 4) == (3,)
    assert _decode_staging_widths(False, 4) == ()
    monkeypatch.setenv(flag, "0")
    assert _decode_staging_widths(True, 4) == ()
    monkeypatch.setenv(flag, "1")
    assert _decode_staging_widths(False, 3) == (2, 3)
    assert _decode_staging_widths(True, 8) == (2, 3, 4)


def test_staging_rejects_scratch_without_a_lease():
    weights = torch.arange(1024, dtype=torch.uint8).view(4, 8, 32)
    pool = GGUFMoEStaging(weights.device, weights.nbytes)
    staged = pool.stage(weights, offloaded=True)
    assert staged.data_ptr() != weights.data_ptr()
    assert torch.equal(staged, weights)
    assert pool.scratch_after(weights[:, :1], offloaded=True, size=256) is None
    assert pool.scratch_after(weights, offloaded=False, size=256) is None


def test_decode_staging_workspace_is_reserved_per_offloaded_projection():
    device = torch.device("cpu")
    cache = GGUFMoEExpertCache(device, GGUFMoEStaging(device, 1 << 20))
    entry = cache._get_entry(
        torch.empty((80, 4, 8), dtype=torch.float16),
        torch.empty((80, 8, 4), dtype=torch.float16),
        (True, False),
    )
    entry.slots = 8
    entry.routes_per_token = 16
    assert cache.decode_staging_workspace_bytes() == 0
    cache.decode_staging_widths.update((2, 3, 4))

    # 64 packed rows, 80 expert pointers, route IDs, and the miss count.
    assert cache.decode_staging_workspace_bytes() == 64 * 64 + 80 * 8 + 64 * 4 + 4

    cache.decode_scratch[0] = torch.empty(64 * 64, dtype=torch.uint8)
    cache.decode_pointers[0] = torch.empty(80, dtype=torch.int64)
    cache.decode_misses = torch.empty(64, dtype=torch.int32)
    cache.decode_miss_count = torch.empty(1, dtype=torch.int32)
    assert cache.decode_staging_workspace_bytes() == 0

    # Scratch must cover every unique route even if a prefill refresh has
    # invalidated more residents than the still allocated slots suggest.
    entry.slots = 78
    entry.resident[:78] = True
    cache.decode_scratch = [None, None]
    cache.decode_pointers = [None, None]
    cache.decode_misses = None
    cache.decode_miss_count = None
    assert cache.decode_staging_workspace_bytes() == 64 * 64 + 80 * 8 + 64 * 4 + 4
    cache.graph_decode_widths.add(4)
    assert cache.decode_staging_workspace_bytes() == 48 * 64 + 80 * 8 + 48 * 4 + 4
    entry.routes_per_token = 24
    assert cache.decode_staging_workspace_bytes() == 48 * 64 + 80 * 8 + 48 * 4 + 4
    cache.graph_decode_widths.add(2)
    assert cache.decode_staging_workspace_bytes() == 0
    cache.graph_decode_widths.clear()
    entry.slots = 80
    assert cache.decode_staging_workspace_bytes() == 0


@pytest.mark.parametrize("offloaded", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("fused_refresh_pointers", [False, True])
@pytest.mark.parametrize(
    ("pool_slots", "invalidate_residents"), [(6, False), (7, False), (18, True)]
)
@torch.inference_mode()
def test_decode_stages_unique_misses_with_padding(
    monkeypatch, offloaded, fused_refresh_pointers, pool_slots, invalidate_residents
):
    from vllm.platforms.rocm import on_gfx906

    if not current_platform.is_rocm() or not on_gfx906():
        pytest.skip("Requires gfx906 fused GGUF MoE decode")
    monkeypatch.setenv(
        "VLLM_GGUF_MOE_REFRESH_POINTERS", str(int(fused_refresh_pointers))
    )
    device = torch.device("cuda", torch.accelerator.current_device_index())
    layer = torch.nn.Module()
    quant_types = (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q5_0)
    for name, shape, quant in zip(
        ("w1", "w2"), ((20, 64, 256), (20, 256, 32)), quant_types, strict=True
    ):
        packed = gguf.quantize((torch.randn(shape) * 0.01).numpy(), quant)
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.from_numpy(packed).to(device), requires_grad=False
            ),
        )
    UVAOffloader(
        2**30,
        {name for name, host in zip(("w1", "w2"), offloaded, strict=True) if host},
    ).wrap_modules(iter([layer]))
    pair_bytes = sum(
        weight[0].nbytes
        for weight, host in zip(layer.parameters(), offloaded, strict=True)
        if host
    )
    cache = GGUFMoEExpertCache(device, GGUFMoEStaging(device, pool_slots * pair_bytes))
    prompt = torch.tensor(
        [[0, 1], [0, 2], [3, 4], [5, 6], [0, 7]], device=device, dtype=torch.int32
    )
    cache.observe(layer.w1, layer.w2, prompt, offloaded=offloaded, is_decode=False)
    ids = torch.tensor([[0, 11, -1], [11, 12, 0]], dtype=torch.int32, device=device)
    entry = cache.observe(layer.w1, layer.w2, ids, offloaded=offloaded, is_decode=True)
    assert entry is not None
    assert cache.prefers_decode_staging() == (pool_slots == 6)
    x = torch.randn(2, 256, device=device, dtype=torch.float16)
    routing_weights = torch.full(ids.shape, 1 / 3, device=device)
    args = (x, layer.w1, layer.w2, ids, routing_weights, *map(int, quant_types))
    expected = torch.ops._C.ggml_moe_decode_silu(*args, *entry.pointers).clone()
    if invalidate_residents:
        # Model the partially invalidated residency map left by a staging
        # lease while the full slot allocation remains in place.
        entry.resident.zero_()
    staged = cache.stage_decode_misses(entry, ids)
    actual = torch.ops._C.ggml_moe_decode_silu(*args, *staged)

    assert cache.decode_miss_count is not None
    assert cache.decode_misses is not None
    expected_misses = [0, 11, 12] if invalidate_residents else [11, 12]
    assert cache.decode_miss_count.item() == len(expected_misses)
    assert cache.decode_misses[: len(expected_misses)].tolist() == expected_misses
    for pointers, original, host in zip(staged, entry.pointers, offloaded, strict=True):
        changed = (pointers != original).nonzero().flatten().tolist()
        assert changed == (expected_misses if host else [])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_expert_cache_adapts_after_long_prefill(monkeypatch):
    monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH", "256")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    w1 = torch.zeros((8, 32, 16), dtype=torch.uint8, device=device)
    w2 = torch.ones_like(w1)
    cache = GGUFMoEExpertCache(device, GGUFMoEStaging(device, 2 * 1024))
    prompt = torch.tensor([[0, 1]] * 16384, device=device, dtype=torch.int32)
    cache.observe(w1, w2, prompt)
    decode = torch.tensor([[6, 7]], device=device, dtype=torch.int32)
    for _ in range(17):
        entry = cache.observe(w1, w2, decode)
    assert entry is not None
    assert entry.resident[6] and entry.resident[7]
    assert not entry.resident[0] and not entry.resident[1]


@pytest.mark.parametrize("interval", [32, 256])
@torch.inference_mode()
def test_expert_cache_tracks_changing_early_decode_routes(monkeypatch, interval):
    """Adapt after the first short decode sample, then back off when stable."""
    monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH", str(interval))
    device = torch.device("cuda", torch.accelerator.current_device_index())
    weights = tuple(
        torch.full((8, 32, 16), value, dtype=torch.uint8, device=device)
        for value in (19, 37)
    )
    pair_bytes = sum(w[0].numel() for w in weights)
    pool = GGUFMoEStaging(device, 2 * pair_bytes)
    cache = GGUFMoEExpertCache(device, pool)
    prompt = torch.tensor([[0, 1]] * 16384, device=device, dtype=torch.int32)
    initial = torch.tensor([[6, 7]], device=device, dtype=torch.int32)
    changed = torch.tensor([[2, 3]], device=device, dtype=torch.int32)
    cache.observe(weights[0], weights[1], prompt)
    for _ in range(17):
        entry = cache.observe(weights[0], weights[1], initial)
    assert entry is not None
    assert entry.resident[6] and entry.resident[7]
    for _ in range(32):
        entry = cache.observe(weights[0], weights[1], changed)
    assert entry is not None
    assert entry.resident[2] and entry.resident[3]
    # Exactly three pairs of experts were copied; steady refreshes retain them.
    copied = 6 * pair_bytes
    assert entry.stats[3].item() == copied
    for _ in range(1024 - 49):
        cache.observe(weights[0], weights[1], changed)
    assert cache.refreshes <= (1024 + interval - 1) // interval + 4
    assert cache.next_refresh - cache.steps <= interval
    assert entry.stats[3].item() == copied
    assert entry.stats[0].item() - entry.stats[1].item() <= 2 * (16 + 32)
    # A new prompt resets the adaptation window and staging invalidation.
    cache.observe(weights[0], weights[1], prompt)
    with pool.lease():
        assert pool.buffer is not None
        pool.buffer.zero_()
    cache.observe(weights[0], weights[1], initial)
    assert cache.steps == 1
    assert cache.next_refresh == 17
    assert entry.stats[3].item() == 2 * pair_bytes


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("w1_rows,w2_rows,cols", [(32, 16, 256), (31, 17, 257)])
@torch.inference_mode()
def test_prefill_reuses_uncovered_residents_and_refills_overwritten_slots(
    compact, w1_rows, w2_rows, cols
):
    """Staging keeps safe HBM sources across chunks and refills only lost slots."""
    device = torch.device("cuda", torch.accelerator.current_device_index())
    layers = []
    for index in range(2):
        layer = torch.nn.Module()
        for name, rows in (("w1", w1_rows), ("w2", w2_rows)):
            data = torch.arange(8 * rows * cols, device=device).to(torch.uint8)
            layer.register_parameter(
                name,
                torch.nn.Parameter(
                    data.view(8, rows, cols)
                    + torch.arange(8, device=device, dtype=torch.uint8).view(8, 1, 1)
                    * 17
                    + index * 13,
                    requires_grad=False,
                ),
            )
        UVAOffloader(2**30, {"w1", "w2"}).wrap_modules(iter([layer]))
        layers.append(layer)
    pair_bytes = sum(w[0].numel() for w in layers[0].parameters())
    pool = GGUFMoEStaging(device, 8 * pair_bytes)
    cache = GGUFMoEExpertCache(device, pool)
    prompt = torch.tensor([[7, 2, 1, 5]] * 32, device=device, dtype=torch.int32)
    for layer in layers:
        cache.observe(layer.w1, layer.w2, prompt)
    for layer in layers:
        cache.observe(layer.w1, layer.w2, prompt[:1])
    entries = list(cache.entries.values())
    generation = pool.generation
    scratch = max(w.numel() for layer in layers for w in layer.parameters())
    # Include a UVA miss, and enough experts to keep the compact route sparse.
    routes = torch.tensor([[7, 2, 0]] * 32, device=device, dtype=torch.int32)
    for _ in range(2):
        for layer in layers:
            cache.observe(layer.w1, layer.w2, prompt)
            with pool.lease(
                routes, 8, compact=compact, cache=cache, scratch_bytes=scratch
            ):
                assert pool.generation == generation
                staged = pool.stage(layer.w1, True)
                expected = layer.w1[torch.unique(routes)] if compact else layer.w1
                torch.testing.assert_close(staged, expected, rtol=0, atol=0)
                down_bytes = staged.shape[0] * layer.w2[0].nbytes
                room = staged.nbytes - (down_bytes + 255) // 256 * 256
                assert pool.scratch_after(layer.w2, True, room + 1) is None
                activation = pool.scratch_after(layer.w2, True, room)
                assert activation is not None
                assert activation.data_ptr() == staged.data_ptr() + staged.nbytes - room
                activation.fill_(93)
                staged = pool.stage(layer.w2, True)
                expected = layer.w2[torch.unique(routes)] if compact else layer.w2
                torch.testing.assert_close(staged, expected, rtol=0, atol=0)
                assert activation.eq(93).all()
            assert pool.scratch_after(layer.w2, True, room) is None
    # A three-row compact write only touches the first three W1 slots.
    # A full write reaches the second layer's W1 slots as well.
    assert [entry.resident.sum().item() for entry in entries] == (
        [1, 4] if compact else [0, 2]
    )
    retained = [entry.resident.clone() for entry in entries]
    pointers = [tuple(p.clone() for p in entry.pointers) for entry in entries]
    for layer, entry, keep, old_pointers in zip(layers, entries, retained, pointers):
        cache.observe(layer.w1, layer.w2, prompt[:1])
        assert entry.stats[3].item() == (4 - keep.sum().item()) * pair_bytes
        for actual, old in zip(entry.pointers, old_pointers):
            torch.testing.assert_close(actual[keep], old[keep], rtol=0, atol=0)
    # Read all experts through the same pointer gather used by prefill.
    with pool.lease(cache=cache, scratch_bytes=scratch):
        for layer in layers:
            for weight in layer.parameters():
                torch.testing.assert_close(
                    pool.stage(weight, True), weight, rtol=0, atol=0
                )
    # An unprotected writer must invalidate even surviving pointers.
    with pool.lease():
        assert pool.buffer is not None
        pool.buffer.fill_(255)
    with pool.lease(cache=cache, scratch_bytes=scratch):
        assert pool.generation > generation
        torch.testing.assert_close(pool.stage(layers[1].w1, True), layers[1].w1)
    cache.observe(layers[0].w1, layers[0].w2, prompt[:1])
    generation = pool.generation
    with pool.lease(cache=cache, scratch_bytes=scratch // 2):
        torch.testing.assert_close(pool.stage(layers[1].w1, True), layers[1].w1)
        assert pool.generation == generation + 1


@pytest.mark.parametrize("host_index", [0, 1])
def test_only_host_projection_uses_expert_pool(host_index):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    weights = tuple(
        torch.arange(64, dtype=torch.uint8, device=device).reshape(4, 4, 4)
        for _ in range(2)
    )
    cache = GGUFMoEExpertCache(device, GGUFMoEStaging(device, 32))
    ids = torch.tensor([[0, 3]], dtype=torch.int32, device=device)
    flags = (host_index == 0, host_index == 1)
    assert (
        cache.observe(weights[0], weights[1], ids, offloaded=flags, is_decode=False)
        is None
    )
    assert cache.steps == 0
    entry = cache.observe(weights[0], weights[1], ids, offloaded=flags, is_decode=True)
    assert entry is not None
    assert entry.pair_bytes == 16 and entry.slots == 2
    resident = weights[1 - host_index]
    expected = torch.arange(4, device=device) * 16 + resident.data_ptr()
    torch.testing.assert_close(entry.pointers[1 - host_index], expected)
    assert entry.stats[3].item() == 32


def test_expert_cache_prefers_saved_bytes_to_hit_count():
    from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
        _allocate_slots,
        estimate_saved_read_fraction,
    )

    # One large expert saves 1.5 units of host reads per step. The three
    # smaller ones yield more hits but only save 0.8 units per step.
    rates = [[0.28, 0.27, 0.25], [0.50]]
    assert _allocate_slots(rates, [1, 3], 3, [3, 0], 32) == [0, 1]
    assert _allocate_slots(rates, [1, 3], 3, [3, 0], 1) == [3, 0]
    assert estimate_saved_read_fraction(rates, [1, 3], 3) == pytest.approx(1.5 / 2.3)


@torch.inference_mode()
def test_expert_cache_refresh_reuses_plan_across_packed_sizes():
    """Changing packed expert size must not compile another refresh plan."""
    from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
        _plan_cache_update,
    )

    device = torch.device("cuda", torch.accelerator.current_device_index())
    selected = torch.arange(2, device=device, dtype=torch.int64)
    resident = torch.ones(2, device=device, dtype=torch.bool)
    slot_experts = torch.empty(2, device=device, dtype=torch.int32)
    old_slots = torch.full((2,), -1, device=device, dtype=torch.int32)
    new_slots = torch.empty_like(old_slots)
    pending = torch.empty(5, device=device, dtype=torch.int32)
    stats = torch.zeros(4, device=device, dtype=torch.int64)
    kernels = []
    for pair_bytes in (64, 96):
        kernels.append(
            _plan_cache_update[(1,)](
                selected,
                resident,
                slot_experts,
                old_slots,
                new_slots,
                pending,
                stats,
                SLOTS=2,
                PAIR_BYTES=pair_bytes,
                REUSE=False,
                BLOCK=2,
            )
        )
    assert kernels[0] is kernels[1]
    assert stats[3].item() == 2 * (64 + 96)


@torch.inference_mode()
def test_expert_cache_spreads_refresh_and_invalidates_pending_pointers():
    """Read weights through host pointers until each layer's refresh completes."""
    device = torch.device("cuda", torch.accelerator.current_device_index())
    layers = [
        tuple(
            torch.full((2, 1024, 32768), value, dtype=torch.uint8, device=device)
            for value in (i + 1, i + 2)
        )
        for i in (0, 2)
    ]
    layer_bytes = sum(w.nbytes for w in layers[0])
    pool = GGUFMoEStaging(device, 2 * layer_bytes)
    cache = GGUFMoEExpertCache(device, pool)
    prompt = torch.tensor([[0, 1]] * 32, dtype=torch.int32, device=device)
    routes = prompt[:1]
    for weights in layers:
        cache.observe(weights[0], weights[1], prompt)

    for expected_copied in (0, layer_bytes):
        first, second = [
            cache.observe(weights[0], weights[1], routes) for weights in layers
        ]
        assert first is not None and second is not None
        assert first.resident.all() and not second.resident.any()
        assert second.stats[3].item() == expected_copied
        for pointers, weight in zip(second.pointers, second.weights, strict=True):
            expected = torch.arange(2, device=device) * weight[0].nbytes
            torch.testing.assert_close(pointers, expected + weight.data_ptr())
        cache.observe(layers[0][0], layers[0][1], routes)
        cache.observe(layers[1][0], layers[1][1], routes)
        assert second.resident.all()
        assert second.stats[3].item() == expected_copied + layer_bytes
        assert pool.buffer is not None
        assert pool.buffer[0].item() == 1 and pool.buffer[layer_bytes].item() == 3
        with pool.lease():
            pool.buffer.fill_(255)


@torch.inference_mode()
def test_expert_refresh_budgets_only_incoming_pairs():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    weights = [
        tuple(
            torch.zeros(4, 32, 16, dtype=torch.uint8, device=device) for _ in range(2)
        )
        for _ in range(3)
    ]
    pair = sum(w[0].nbytes for w in weights[0])
    cache = GGUFMoEExpertCache(device, GGUFMoEStaging(device, 6 * pair))
    prompt = torch.tensor([[0, 1]] * 32, device=device, dtype=torch.int32)
    for layer in weights:
        cache.observe(layer[0], layer[1], prompt, is_decode=False)
    stream = torch.cuda.current_stream()
    cache._fill(stream)
    cache._refresh_budget = 2 * pair
    entries = list(cache.entries.values())
    for entry in entries[1:]:
        entry.counts.zero_()
        entry.counts[1:3] = 4
    cache._fill(stream)
    assert not cache._pending_refresh
    assert [e.stats[3].item() for e in entries] == [2 * pair, 3 * pair, 3 * pair]
    assert all(e.resident[2] for e in entries[1:])


@pytest.mark.parametrize("interval,expected_slots", [(1, [4, 2]), (256, [6, 1])])
@torch.inference_mode()
def test_expert_cache_allocates_bytes_to_hot_layers(
    monkeypatch, interval, expected_slots
):
    monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH", str(interval))
    device = torch.device("cuda", torch.accelerator.current_device_index())
    weights = [
        tuple(
            torch.zeros((8, 32, n), dtype=torch.uint8, device=device) for _ in range(2)
        )
        for n in (16, 32)
    ]
    # Six cheap experts and one expensive expert cover all observed routes.
    pool = GGUFMoEStaging(device, 8 * 1024)
    cache = GGUFMoEExpertCache(device, pool)
    prompts = [
        torch.tensor([[0, 1], [2, 3], [4, 5]] * 128, device=device, dtype=torch.int32),
        torch.zeros((256, 2), device=device, dtype=torch.int32),
    ]
    for pair, prompt in zip(weights, prompts):
        cache.observe(pair[0], pair[1], prompt)
    for pair, prompt in zip(weights, prompts):
        cache.observe(pair[0], pair[1], prompt[:1])
    entries = list(cache.entries.values())
    # With only one step to repay it, moving the partition costs more than
    # its expected saved reads; the existing capacity must be retained.
    assert [e.slots for e in entries] == expected_slots
    assert pool.buffer is not None
    assert sum(e.slots * e.pair_bytes for e in entries) <= pool.buffer.numel()


@pytest.mark.parametrize(
    ("current", "spare", "free", "limit", "expected"),
    [
        (64, 64, 96, None, 64),
        (64, 64, 128, None, 128),
        (128, 64, 64, None, 128),
        (64, 0, 512, None, 64),
        (64, -64, 512, None, 64),
        (64, 512, 512, 128, 128),
        (64, 512, 1024, None, 512),
    ],
)
def test_expert_cache_growth_accounts_for_old_and_new_storage(
    current, spare, free, limit, expected
):
    from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
        _cache_growth_target,
    )

    mib = 1 << 20
    target = _cache_growth_target(
        current * mib,
        512 * mib,
        spare * mib,
        free * mib,
        capacity_limit=None if limit is None else limit * mib,
    )
    assert target == expected * mib
    if target > current * mib:
        assert target <= free * mib
        assert target - current * mib <= spare * mib


@torch.inference_mode()
def test_expert_cache_growth_respects_spare_bytes_and_rebuilds():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    free_bytes = 512 << 20
    weights = tuple(
        torch.full((8, 1024, 8192), value, dtype=torch.uint8, device=device)
        for value in (19, 37)
    )
    pool = GGUFMoEStaging(device, 64 << 20)
    cache = GGUFMoEExpertCache(device, pool)
    prompt = torch.arange(8, device=device, dtype=torch.int32).view(4, 2)
    cache.observe(weights[0], weights[1], prompt)
    cache.observe(weights[0], weights[1], prompt[:1])
    assert pool.buffer is not None
    old_storage = pool.buffer.data_ptr()
    assert cache.reserve_extra_memory(0, free_bytes=free_bytes) == 0
    assert cache.reserve_extra_memory(16 << 20, free_bytes=free_bytes) == 0
    assert (
        cache.reserve_extra_memory(
            1 << 30, free_bytes=free_bytes, capacity_limit=64 << 20
        )
        == 0
    )
    assert pool.buffer is not None
    assert pool.buffer.data_ptr() == old_storage
    assert cache.reserve_extra_memory(64 << 20, free_bytes=free_bytes) == 64 << 20
    assert pool.buffer is not None
    assert pool.buffer.numel() == 128 << 20
    assert not cache.ready
    entry = cache.observe(weights[0], weights[1], prompt[:1])
    assert entry is not None
    assert entry.slots == 8
    assert entry.resident.all()
    assert cache.reserve_extra_memory(1 << 30, free_bytes=free_bytes) == 0
    assert pool.buffer is not None
    assert pool.buffer[: 64 << 20].eq(19).all()
    assert pool.buffer[64 << 20 :].eq(37).all()


@pytest.mark.parametrize("slots", [1, 3, 8])
@torch.inference_mode()
def test_expert_cache_refresh_copies_only_incoming_experts(monkeypatch, slots):
    """Mixed packed weights keep exact outputs as hot experts change slots."""
    monkeypatch.setenv("VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH", "1")
    torch.manual_seed(4)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    layer = torch.nn.Module()
    quant_types = (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q5_0)
    for name, quant in zip(("w1", "w2"), quant_types):
        packed = gguf.quantize((torch.randn(8, 32, 256) * 0.01).numpy(), quant)
        layer.register_parameter(
            name,
            torch.nn.Parameter(torch.from_numpy(packed).cuda(), requires_grad=False),
        )
    UVAOffloader(2**30, {"w1", "w2"}).wrap_modules(iter([layer]))
    pair_bytes = sum(w[0].numel() * w.element_size() for w in layer.parameters())
    pool = GGUFMoEStaging(device, slots * pair_bytes)
    cache = GGUFMoEExpertCache(device, pool)
    prompt = torch.tensor([[7, 2]] * 32, device=device, dtype=torch.int32)
    cache.observe(layer.w1, layer.w2, prompt)
    all_experts = torch.arange(8, device=device, dtype=torch.int32).view(1, -1)
    x = torch.randn(1, 256, device=device, dtype=torch.float16)
    quant_x = ops.ggml_quantize_row_q8_1(x)
    expected = [
        ops.ggml_moe_q8_vec(
            quant_x, weight, all_experts, 8, int(q), 32, 1, 256, x.dtype
        )
        for weight, q in zip(layer.parameters(), quant_types)
    ]
    previous: set[int] = set()
    pointers = None
    copied = 0
    changes = 0
    for step, expert in enumerate([7, 7, 1, 1, 1, 5, 5, 5, 2, 2]):
        if step == 6:
            # Invalidation must restore even experts that remain selected.
            with pool.lease():
                assert pool.buffer is not None
                pool.buffer.fill_(255)
            previous = set()
        ids = torch.tensor([[expert, expert]], device=device, dtype=torch.int32)
        entry = cache.observe(layer.w1, layer.w2, ids)
        assert entry is not None
        selected = set(entry.resident.nonzero().flatten().tolist())
        assert len(selected) == slots
        incoming = selected - previous
        changes += bool(previous and incoming)
        copied += len(incoming) * pair_bytes
        assert entry.stats[3].item() == copied
        retained = sorted(selected & previous)
        for i, (actual_ptrs, quant) in enumerate(zip(entry.pointers, quant_types)):
            if retained:
                assert pointers is not None
                torch.testing.assert_close(
                    actual_ptrs[retained], pointers[i][retained], rtol=0, atol=0
                )
            actual = torch.ops._C.ggml_moe_q8_vec_indirect(
                quant_x, actual_ptrs, all_experts, int(quant), 32, 1, 256, x.dtype
            )
            torch.testing.assert_close(actual, expected[i], rtol=0, atol=0)
        pointers = tuple(p.clone() for p in entry.pointers)
        previous = selected
    if slots < 8:
        assert changes > 0
    # Discovering another layer shrinks both allocations and changes their bases.
    second_layer = torch.nn.Module()
    for name, weight in layer.named_parameters():
        second_layer.register_parameter(
            name, torch.nn.Parameter(weight.clone(), requires_grad=False)
        )
    UVAOffloader(2**30, {"w1", "w2"}).wrap_modules(iter([second_layer]))
    for current_layer in (layer, second_layer):
        cache.observe(current_layer.w1, current_layer.w2, prompt)
    for current_layer in (layer, second_layer):
        cache.observe(current_layer.w1, current_layer.w2, prompt[:1])
    for entry in cache.entries.values():
        assert entry.slots == slots // 2
        for i, (actual_ptrs, quant) in enumerate(zip(entry.pointers, quant_types)):
            actual = torch.ops._C.ggml_moe_q8_vec_indirect(
                quant_x, actual_ptrs, all_experts, int(quant), 32, 1, 256, x.dtype
            )
            torch.testing.assert_close(actual, expected[i], rtol=0, atol=0)
