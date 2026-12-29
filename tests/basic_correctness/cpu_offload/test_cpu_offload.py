# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from operator import attrgetter

import pytest
import torch
import torch.nn as nn
from gguf import GGMLQuantizationType, quantize

import vllm.envs as envs
from vllm.model_executor.layers.quantization.gguf import (
    GGUFConfig,
    GGUFUninitializedParameter,
    fused_moe_gguf,
)
from vllm.model_executor.layers.quantization.gguf_moe_staging import (
    GGUFMoEStaging,
    get_gguf_moe_staging,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.utils import device_loading_context
from vllm.model_executor.offloader import (
    PrefetchOffloader,
    UVAOffloader,
    get_offloader,
    set_offloader,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from ...models.utils import check_logprobs_close
from ...utils import compare_two_settings, create_new_process_for_each_test


@pytest.mark.parametrize("filter_name", ["embed_tokens", "experts"])
@torch.inference_mode()
def test_gguf_embedding_offload_respects_parameter_filter(
    default_vllm_config, dist_init, filter_name
):
    with torch.device("cuda"):
        embedding = VocabParallelEmbedding(
            256, 256, params_dtype=torch.float16, quant_config=GGUFConfig()
        )
    offloader = UVAOffloader(2**20, {filter_name})
    offloader.wrap_modules(iter([embedding]), prefix="model.embed_tokens")
    qtype = GGMLQuantizationType.Q8_0
    torch.manual_seed(7319)
    packed = torch.from_numpy(quantize(torch.randn(256, 256).numpy(), qtype))
    embedding.weight_loader(embedding.qweight_type, torch.tensor(int(qtype)))
    embedding.weight_loader(embedding.qweight, packed)
    embedding.quant_method.process_weights_after_loading(embedding)
    ids = torch.tensor([0, 3, 128, 255], device="cuda")
    actual = embedding(ids)
    from gguf import dequantize

    expected = torch.from_numpy(dequantize(packed.numpy(), qtype))[ids.cpu()].half()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    selected = filter_name == "embed_tokens"
    assert bool(getattr(embedding.qweight, "_vllm_is_uva_offloaded", False)) == selected
    if selected:
        assert offloader.cpu_offload_bytes >= packed.numel()
    else:
        assert offloader.cpu_offload_bytes == 0


def test_gguf_staging_grows_from_actual_matrices_across_streams():
    mib = 1 << 20
    module = nn.Module()
    for name, size, value in (("small", mib, 19), ("large", 65 * mib, 37)):
        module.register_parameter(
            name,
            nn.Parameter(
                torch.full((size,), value, device="cuda", dtype=torch.uint8),
                requires_grad=False,
            ),
        )
    UVAOffloader(128 * mib).wrap_modules(iter([module]))
    staging = GGUFMoEStaging(module.small.device, 256 * mib)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    outputs = []
    for i, (name, expected_mib) in enumerate(
        (("small", 64), ("large", 128), ("small", 128))
    ):
        weight = getattr(module, name)
        with (
            torch.cuda.stream(streams[i % 2]),
            staging.lease(scratch_bytes=weight.numel()),
        ):
            outputs.append(staging.stage(weight, True).clone())
        assert staging.buffer.numel() == expected_mib * mib
        assert staging.max_bytes == 256 * mib
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for output, value in zip(outputs, (19, 37, 19)):
        assert output.eq(value).all()


@create_new_process_for_each_test("spawn")
def test_gguf_staging_allocation_failure_restores_original_routes():
    mib = 1 << 20
    module = nn.Module()
    for name, shape in (("small", (mib,)), ("large", (4, 65 * mib))):
        module.register_parameter(
            name,
            nn.Parameter(
                torch.ones(shape, device="cuda", dtype=torch.uint8),
                requires_grad=False,
            ),
        )
    UVAOffloader(512 * mib).wrap_modules(iter([module]))
    # Release the original device weights before allocating smaller objects,
    # so a split cached weight block cannot bypass the allocator quota.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    staging = GGUFMoEStaging(module.small.device, 512 * mib)
    with staging.lease(scratch_bytes=module.small.numel()):
        staging.stage(module.small, True)
    ids = torch.full((32, 1), 2, device="cuda", dtype=torch.int32)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    device = module.small.device
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    _, total = torch.cuda.mem_get_info(device)
    # Exercise a real allocator rejection without exhausting physical VRAM.
    limit = torch.cuda.memory_allocated(device) + 32 * mib
    torch.cuda.set_per_process_memory_fraction(limit / total, device)
    try:
        with staging.lease(ids, 4, compact=True, scratch_bytes=module.large.numel()):
            assert staging.max_bytes == 64 * mib
            assert staging.remap_topk_ids(ids) is ids
            assert staging.effective_expert_count(4) == 4
            assert staging.stage(module.large, True) is module.large
        assert staging.buffer.numel() == 64 * mib
    finally:
        torch.cuda.set_per_process_memory_fraction(fraction, device)


def test_gguf_prefill_staging_reuses_bounded_storage_across_streams():
    module = nn.Module()
    for index, size in enumerate([4096, 2048, 8192]):
        data = torch.arange(size, device="cuda").to(torch.uint8)
        module.register_parameter(
            f"weight{index}", nn.Parameter(data, requires_grad=False)
        )
    UVAOffloader(16384).wrap_modules(iter([module]))
    staging = GGUFMoEStaging(module.weight0.device, 4096)
    assert staging.stage(module.weight2, True) is module.weight2
    assert staging.stage(module.weight0, False) is module.weight0
    assert staging.buffer is None

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    outputs = []
    pointers = []
    for index in range(8):
        weight = getattr(module, f"weight{index % 2}")
        with torch.cuda.stream(streams[index % 2]), staging.lease():
            staged = staging.stage(weight, True)
            pointers.append(staged.data_ptr())
            outputs.append(staged.clone())
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    assert len(set(pointers)) == 1
    assert staging.buffer.numel() == 4096
    for index, output in enumerate(outputs):
        weight = getattr(module, f"weight{index % 2}")
        torch.testing.assert_close(output, weight, rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [5, 64, 2050])
@torch.inference_mode()
def test_gguf_moe_q2_0_grouped_mmq_matches_vec(num_tokens: int):
    # The per-token vec (MMVQ) path is already verified; grouped MMQ must
    # produce the same outputs once batches reach the MMQ token threshold.
    torch.manual_seed(0)
    E, N, H = 8, 256, 256
    q2_0 = int(GGMLQuantizationType.Q2_0)
    w1 = torch.from_numpy(
        quantize((torch.randn(E, 2 * N, H) * 0.01).numpy(), GGMLQuantizationType.Q2_0)
    ).cuda()
    w2 = torch.from_numpy(
        quantize((torch.randn(E, N, H) * 0.01).numpy(), GGMLQuantizationType.Q2_0)
    ).cuda()
    x = torch.randn((num_tokens, H), device="cuda", dtype=torch.float16)
    ids = torch.randint(E, (num_tokens, 2), device="cuda", dtype=torch.int32)
    weights = torch.softmax(torch.randn(num_tokens, 2, device="cuda"), dim=-1)

    mmq = fused_moe_gguf(
        x, w1, w2, weights, ids, q2_0, q2_0, "silu", w1_offloaded=False
    )
    vec = fused_moe_gguf(
        x[:4], w1, w2, weights[:4], ids[:4], q2_0, q2_0, "silu", w1_offloaded=False
    )
    assert torch.isfinite(mmq).all()
    # Both kernels accumulate in different orders; allow small fp drift.
    torch.testing.assert_close(mmq[:4], vec, rtol=1e-3, atol=1e-2)


def test_gguf_prefill_staging_compacts_routed_experts():
    weight = torch.arange(8 * 4 * 2, device="cuda", dtype=torch.uint8).reshape(8, 4, 2)
    topk_ids = torch.tensor(
        [[1, 1], [5, 1], [5, 1], [1, 5]], device="cuda", dtype=torch.int32
    )
    staging = GGUFMoEStaging(weight.device, 4096)

    with staging.lease(topk_ids, expert_count=8, compact=True):
        staged = staging.stage(weight, True)
        remapped = staging.remap_topk_ids(topk_ids)
        assert staged.shape == (2, 4, 2)
        assert staging.effective_expert_count(8) == 2
        torch.testing.assert_close(staged, weight[[1, 5]], rtol=0, atol=0)
        torch.testing.assert_close(
            remapped,
            torch.tensor(
                [[0, 0], [1, 0], [1, 0], [0, 1]],
                device="cuda",
                dtype=torch.int32,
            ),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("host_weights", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize(
    "w1_type", [GGMLQuantizationType.Q4_0, GGMLQuantizationType.IQ4_NL]
)
@torch.inference_mode()
def test_gguf_prefill_staging_matches_uva_moe_exactly(
    monkeypatch, host_weights, w1_type
):
    monkeypatch.setenv("VLLM_GGUF_MOE_PREFILL_STAGING_MB", "1")
    torch.manual_seed(0)
    module = nn.Module()
    for name, shape, quant_type in [
        ("w1", (8, 512, 256), GGMLQuantizationType.Q4_0),
        ("w2", (8, 256, 256), GGMLQuantizationType.Q8_0),
    ]:
        # IQ4_NL has the same scale/nibble layout as Q4_0. Interpreting
        # these finite blocks as IQ4_NL also exercises the MMVQ path.
        packed = quantize((torch.randn(shape) * 0.01).numpy(), quant_type)
        module.register_parameter(
            name, nn.Parameter(torch.from_numpy(packed).cuda(), requires_grad=False)
        )
    original = [weight.cpu() for weight in module.parameters()]
    host_names = {name for name, host in zip(["w1", "w2"], host_weights) if host}
    UVAOffloader(2**30, host_names).wrap_modules(iter([module]))
    x = torch.randn((64, 256), device="cuda", dtype=torch.float16)
    ids = torch.randint(8, (64, 2), device="cuda", dtype=torch.int32)
    weights = torch.softmax(torch.randn(64, 2, device="cuda"), dim=-1)
    args = (x, module.w1, module.w2, weights, ids, int(w1_type), 8, "silu")
    reference = fused_moe_gguf(*args).clone()
    assert torch.isfinite(reference).all()
    actual = fused_moe_gguf(*args, *host_weights)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    # A later layer may reuse the scratch, but not the returned output.
    second = nn.Module()
    second.register_parameter("w1", module.w1)
    second.register_parameter(
        "w2", nn.Parameter(module.w2.clone(), requires_grad=False)
    )
    if host_weights[1]:
        UVAOffloader(2**30, {"w2"}).wrap_modules(iter([second]))
    fused_moe_gguf(
        x * 0.5,
        second.w1,
        second.w2,
        weights,
        ids,
        int(w1_type),
        8,
        "silu",
        *host_weights,
    )
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for weight, expected in zip(module.parameters(), original):
        torch.testing.assert_close(weight.cpu(), expected, rtol=0, atol=0)

    # Decode and device-only weights must not acquire the prefill scratch.
    assert (
        get_gguf_moe_staging(x[:1], module.w1, module.w2, ids[:1], *host_weights)
        is None
    )
    assert get_gguf_moe_staging(x, module.w1, module.w2, ids, False, False) is None


@pytest.mark.parametrize("disable_uva", [False, True])
def test_gguf_lazy_offload_preserves_hot_weights_and_counts_loaded_bytes(
    monkeypatch, disable_uva
):
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", str(int(disable_uva)))
    module = nn.Module()
    module.register_parameter(
        "expert", GGUFUninitializedParameter(device="cuda", requires_grad=False)
    )
    module.add_module("hot", nn.Linear(32, 32, bias=False, device="cuda"))
    offloader = UVAOffloader(4096, {"expert"})
    offloader.wrap_modules(iter([module]))

    assert not getattr(module.expert, "_vllm_is_uva_offloaded", False)
    assert offloader.cpu_offload_bytes == 0
    before = torch.cuda.memory_allocated()
    module.expert.materialize((4096,), dtype=torch.uint8)
    assert offloader.cpu_offload_bytes == 4096
    assert torch.cuda.memory_allocated() == before
    expected = torch.arange(4096).to(torch.uint8)
    module.expert.data.copy_(expected)
    torch.testing.assert_close(module.expert.cpu(), expected, rtol=0, atol=0)
    assert module.hot.weight.is_cuda
    assert not getattr(module.hot.weight, "_vllm_is_uva_offloaded", False)


def test_gguf_lazy_offload_stops_at_materialized_budget():
    module = nn.Module()
    for name in ["first", "second"]:
        module.register_parameter(
            name, GGUFUninitializedParameter(device="cuda", requires_grad=False)
        )
    offloader = UVAOffloader(4096)
    offloader.wrap_modules(iter([module]))
    module.first.materialize((4096,), dtype=torch.uint8)
    before = torch.cuda.memory_allocated()
    module.second.materialize((4096,), dtype=torch.uint8)
    assert offloader.cpu_offload_bytes == 4096
    assert torch.cuda.memory_allocated() - before == 4096
    assert getattr(module.first, "_vllm_is_uva_offloaded", False)
    assert not getattr(module.second, "_vllm_is_uva_offloaded", False)


def test_uva_postload_restores_replaced_storage_with_retained_marker():
    module = nn.Linear(32, 32, bias=False, device="cuda")
    expected = module.weight.detach().cpu()
    UVAOffloader(4096).wrap_modules(iter([module]))
    before = torch.cuda.memory_allocated()
    with device_loading_context(module, torch.device("cuda")):
        module.weight.data = module.weight.data.clone()
    assert torch.cuda.memory_allocated() == before
    torch.testing.assert_close(module.weight.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("disable_pin_memory", [False, True])
@pytest.mark.parametrize("disable_uva", [False, True])
def test_cpu_offload(disable_pin_memory, disable_uva):
    env_vars = {
        "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY": str(int(disable_pin_memory)),
        "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": str(int(disable_uva)),
    }

    args = ["--cpu-offload-gb", "1"]

    # cuda graph only works with UVA offloading
    if disable_uva:
        args.append("--enforce-eager")

    compare_two_settings(
        model="vllm/tiny-random-LlamaForCausalLM",
        arg1=[],
        arg2=args,
        env1=None,
        env2=env_vars,
    )


def test_cpu_offload_online_quantization():
    """Serving with online quantization and CPU offloading must not raise.

    Online quantization creates its weights on the meta device, which the
    offloader leaves for the online method to materialize: online-quantized
    weights are not offloaded (see `test_uva_offloader_skips_meta_weights`).
    """
    compare_two_settings(
        model="hmellor/tiny-random-LlamaForCausalLM",
        arg1=["--quantization", "fp8_per_tensor"],
        arg2=["--quantization", "fp8_per_tensor", "--cpu-offload-gb", "1"],
    )


def test_uva_offloader_skips_meta_weights():
    """Weights online quantization will create are not offloaded."""
    offloader = UVAOffloader(cpu_offload_max_bytes=1 << 30)
    layer = nn.Linear(8, 8, device="meta")
    offloader.wrap_modules(iter([layer]))
    assert layer.weight.is_meta and offloader.cpu_offload_bytes == 0


@pytest.mark.parametrize(
    ("offload_kwargs", "offloader_type"),
    [
        ({"cpu_offload_gb": 1}, UVAOffloader),
        (
            {
                "offload_group_size": 1,
                "offload_num_in_group": 1,
                "offload_prefetch_step": 1,
            },
            PrefetchOffloader,
        ),
    ],
)
def test_mrv2_weight_offloading(
    vllm_runner, monkeypatch, offload_kwargs, offloader_type
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    original_offloader = get_offloader()

    try:
        with vllm_runner(
            "vllm/tiny-random-LlamaForCausalLM",
            enforce_eager=True,
            gpu_memory_utilization=0.03,
            max_model_len=128,
            max_num_seqs=1,
            **offload_kwargs,
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner
            assert isinstance(model_runner, GPUModelRunner)

            offloader = get_offloader()
            assert isinstance(offloader, offloader_type)
            if isinstance(offloader, UVAOffloader):
                assert offloader.cpu_offload_bytes > 0
            else:
                assert offloader.total_offloaded_bytes > 0
                assert offloader.buffer_pool is not None
    finally:
        set_offloader(original_offloader)
        envs.disable_envs_cache()


def _is_offloaded(p: nn.Parameter) -> bool:
    return p.device.type == "cpu" or getattr(p, "_vllm_is_uva_offloaded", False)


@pytest.mark.parametrize(
    ("model", "model_impl", "tower_name"),
    [
        ("Qwen/Qwen3.5-0.8B", "auto", "visual"),
        # Transformers backend builds towers on the meta device
        ("HuggingFaceTB/SmolVLM-256M-Instruct", "transformers", "vision_model"),
    ],
)
@pytest.mark.parametrize("disable_uva", [False, True])
def test_tower_weight_offloading(
    vllm_runner, monkeypatch, model, model_impl, tower_name, disable_uva
):
    """`cpu_offload_params` segments must reach towers built outside make_layers.

    Regression test: `wrap_modules` was only called from `make_layers`, so a
    directly-constructed vision tower never reached the offloader and segments
    targeting it silently matched nothing.
    """
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if disable_uva:
        monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
    envs.disable_envs_cache()
    original_offloader = get_offloader()

    try:
        with vllm_runner(
            model,
            model_impl=model_impl,
            enforce_eager=True,
            # allocate more vram as Qwen 3.5 has 1.6 GiB of weights
            gpu_memory_utilization=0.3,
            max_model_len=128,
            max_num_seqs=1,
            enable_prefix_caching=False,
            cpu_offload_gb=1,
            cpu_offload_params={tower_name},
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner

            offloader = get_offloader()
            assert isinstance(offloader, UVAOffloader)
            assert offloader.cpu_offload_bytes > 0

            model = model_runner.get_model()
            assert model._tower_model_names
            for name in model._tower_model_names:
                tower = attrgetter(name)(model)
                params = list(tower.parameters())
                assert params
                assert all(_is_offloaded(p) for p in params)
                if disable_uva:
                    # non-UVA fallback: weights live on CPU and are moved
                    # back on first forward
                    assert "forward" in vars(tower)

            # Everything outside the towers must stay resident.
            towers = tuple(f"{name}." for name in model._tower_model_names)
            offloaded = {
                _is_offloaded(p)
                for n, p in model.named_parameters()
                if not n.startswith(towers)
            }
            assert offloaded == {False}
    finally:
        set_offloader(original_offloader)
        envs.disable_envs_cache()


@pytest.mark.parametrize(
    ("model", "tied"),
    [("vllm/tiny-random-LlamaForCausalLM", False), ("Qwen/Qwen3.5-0.8B", True)],
)
def test_embedding_weight_offloading(vllm_runner, monkeypatch, model, tied):
    """`cpu_offload_params` segments must reach token embeddings built outside
    make_layers. A tied output head shares the offloaded table; an untied one
    stays resident.
    """
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    original_offloader = get_offloader()
    prompts = ["The capital of France is"]
    kwargs = dict(
        enforce_eager=True,
        gpu_memory_utilization=0.3,
        max_model_len=128,
        max_num_seqs=1,
        enable_prefix_caching=False,
    )

    try:
        with vllm_runner(model, **kwargs) as vllm_model:
            expected = vllm_model.generate_greedy_logprobs(
                prompts, max_tokens=8, num_logprobs=5
            )

        with vllm_runner(
            model, cpu_offload_gb=1, cpu_offload_params={"embed_tokens"}, **kwargs
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner
            params = dict(
                model_runner.get_model().named_parameters(remove_duplicate=False)
            )
            embed = next(
                p for n, p in params.items() if n.endswith("embed_tokens.weight")
            )
            head = next(p for n, p in params.items() if n.endswith("lm_head.weight"))
            offloaded = {n for n, p in params.items() if _is_offloaded(p)}
            assert _is_offloaded(embed)
            assert (head is embed) == tied
            assert _is_offloaded(head) == tied
            assert all(params[n] is embed for n in offloaded)
            offloader = get_offloader()
            assert isinstance(offloader, UVAOffloader)
            assert offloader.cpu_offload_bytes == embed.nbytes

            check_logprobs_close(
                outputs_0_lst=expected,
                outputs_1_lst=vllm_model.generate_greedy_logprobs(
                    prompts, max_tokens=8, num_logprobs=5
                ),
                name_0="resident",
                name_1="offloaded",
            )
    finally:
        set_offloader(original_offloader)
        envs.disable_envs_cache()


@pytest.mark.parametrize(
    "model", ["vllm/tiny-random-LlamaForCausalLM", "TitanML/tiny-mixtral"]
)
def test_transformers_backend_weight_offloading(vllm_runner, monkeypatch, model):
    """Transformers backend decoder layers (including MoE experts) are offloaded as
    each one is built."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    original_offloader = get_offloader()
    original_wrap_modules = UVAOffloader.wrap_modules

    # Device memory as each layer reaches the offloader, and after all are offloaded
    on_arrival: list[int] = []
    layer_bytes: list[int] = []
    after_offload: list[int] = []

    def wrap_modules(self, modules_generator, prefix=""):
        def spy():
            for module in modules_generator:
                on_arrival.append(torch.accelerator.memory_allocated())
                layer_bytes.append(
                    sum(p.numel() * p.element_size() for p in module.parameters())
                )
                yield module

        modules = original_wrap_modules(self, spy(), prefix)
        after_offload.append(torch.accelerator.memory_allocated())
        return modules

    monkeypatch.setattr(UVAOffloader, "wrap_modules", wrap_modules)
    num_layers = 8

    try:
        with vllm_runner(
            model,
            model_impl="transformers",
            # Random weights, so the layers can be made large enough to measure
            load_format="dummy",
            hf_overrides={
                "num_hidden_layers": num_layers,
                "hidden_size": 1024,
                "intermediate_size": 4096,
            },
            enforce_eager=True,
            gpu_memory_utilization=0.1,
            max_model_len=128,
            max_num_seqs=1,
            # More than the decoder layers, so every one of them is offloaded
            cpu_offload_gb=4,
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner
            layers = model_runner.get_model().model.get_decoder().layers
            assert all(_is_offloaded(p) for p in layers.parameters())
    finally:
        set_offloader(original_offloader)
        envs.disable_envs_cache()

    assert len(on_arrival) == num_layers, on_arrival
    assert len(after_offload) == 1, after_offload
    # About one layer is on the device at a time, not the whole decoder
    peak_above_resident = max(on_arrival) - after_offload[0]
    assert peak_above_resident <= 1.5 * max(layer_bytes), (
        peak_above_resident,
        layer_bytes,
    )


PREFETCH_ARGS = [
    "--offload-group-size",
    "1",
    "--offload-num-in-group",
    "1",
    "--offload-prefetch-step",
    "1",
]


@pytest.mark.parametrize(
    ("offload_args", "env"),
    [
        pytest.param(["--cpu-offload-gb", "1"], None, id="uva"),
        pytest.param(
            # cuda graph only works with UVA offloading
            ["--cpu-offload-gb", "1", "--enforce-eager"],
            {"VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": "1"},
            id="no-uva",
        ),
        pytest.param(PREFETCH_ARGS, None, id="prefetch"),
    ],
)
def test_transformers_backend_cpu_offload_outputs(offload_args, env):
    """The Transformers backend gives the same outputs with weights offloaded."""
    compare_two_settings(
        model="vllm/tiny-random-LlamaForCausalLM",
        arg1=["--model-impl", "transformers"],
        arg2=["--model-impl", "transformers", *offload_args],
        env1=None,
        env2=env,
    )
