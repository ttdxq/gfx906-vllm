# GGUF

!!! warning
    Please note that GGUF support in vLLM is highly experimental and under-optimized at the moment, it might be incompatible with other features. Currently, you can use GGUF as a way to reduce memory footprint. If you encounter any issues, please report them to the vLLM team.

!!! note
    This fork includes a GGUF loader with model-specific adapters. Upstream
    vLLM provides GGUF support through
    [vllm-gguf-plugin](https://github.com/vllm-project/vllm-gguf-plugin).

The built-in loader requires the GGUF Python package:

```bash
uv pip install 'gguf>=0.19.0'
```

The PyPI package works for ordinary Safetensors models and GGUF formats it
supports. To load a checkpoint containing `Q2_0` tensors (GGML type 42), use a
`gguf-py` wheel or source revision that supports that type. PyPI's
`gguf 0.19.0` predates this support. In your vLLM environment, install the
compatible wheel or install this pinned upstream revision:

```bash
uv pip install --reinstall \
  'gguf @ git+https://github.com/ggml-org/llama.cpp.git@9a278b02b83d476d7c9758c8c91e32392f896e66#subdirectory=gguf-py'
```

Confirm the reader can recognize the format:

```bash
python -c 'import gguf; print(gguf.GGMLQuantizationType.Q2_0.name)'
```

To run a GGUF model with vLLM, you can use the `repo_id:quant_type` format to load directly from HuggingFace. For example, to load a Q4_K_M quantized model from [unsloth/Qwen3-0.6B-GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF):

```bash
# We recommend using the tokenizer from base model to avoid long-time and buggy tokenizer conversion.
vllm serve unsloth/Qwen3-0.6B-GGUF:Q4_K_M --tokenizer Qwen/Qwen3-0.6B
```

You can also add `--tensor-parallel-size 2` to enable tensor parallelism inference with 2 GPUs:

```bash
vllm serve unsloth/Qwen3-0.6B-GGUF:Q4_K_M \
   --tokenizer Qwen/Qwen3-0.6B \
   --tensor-parallel-size 2
```

Alternatively, you can download and use a local GGUF file:

```bash
wget https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf
vllm serve ./Qwen3-0.6B-Q4_K_M.gguf --tokenizer Qwen/Qwen3-0.6B
```

## Qwen4Exp on ROCm

The built-in adapter supports `qwen4exp` GGUF checkpoints such as
Swift-1.5-Qwen3.8-Flash-Next. Pass the first file of a numbered split; the
loader finds the remaining files in the same directory. The config and text
tokenizer are constructed from the GGUF metadata.

Place a matching `mmproj-*.gguf` beside the model to enable Qwen4Exp images
and video. The adapter reads the vision architecture and normalization values
from the projector file, creates a local Qwen3-VL processor configuration,
and loads the vision tower and merger. No separate processor download is
needed. The projector output width must match the language model's hidden
size. The split temporal patch kernels are combined during loading, and
F32, F16 and BF16 vision weights retain their declared layout before casting
to the runtime dtype.

For example, add `--limit-mm-per-prompt '{"image": 2, "video": 1}'` to allow
two images or one video per request. Set pixel and frame limits through
`--mm-processor-kwargs` to fit the available memory. Device-side input
normalization uses the same GGUF processor metadata as CPU preprocessing.
Use `--language-model-only` to select the text architecture and omit the
vision tower even when a projector file is present.

The AMD QSA backend supports FP16 activations and FP16 main and indexer caches.
On gfx906, long prefills with four 128-wide FP16 indexer heads reuse paged keys
across query rows while scoring the full visible history of each row.
The scorer specializes single-request tiles and pads aligned score rows to
spread writes across memory partitions within the same workspace budget.
Native single-token QSA decode reuses submission plans within bounded workspace
capacity buckets. Exact visible lengths remain GPU inputs, preserving sparse
selection as the context grows and rebuilding at capacity or layout changes.
Use `--dtype half` on gfx906. FP32 accumulation remains enabled for attention
and normalization, and no BF16 opt-in is required.

PLE stays enabled. Its table uses pinned host memory by default and retains
the GGUF quantization format; only requested rows are dequantized on the GPU.
For the IQ2_XS checkpoint, the Q4_0 PLE table occupies about 26.8 GiB of host
memory across the tensor-parallel ranks, rather than about 95.4 GiB as FP16.
GGUF checkpoints with more than one PLE table are currently unsupported.

On gfx906, eager FP16 GGUF MoE can cache CPU-offloaded expert projections in
the prefill staging allocation. Profiling starts with a 512 MiB allocation.
Without speculative decoding or microbatching, startup can grow it using
per-rank free memory after reserving KV and measured execution workspaces.
Automatic KV sizing keeps room for the configured context and concurrency
before assigning excess memory to the expert pool. A fixed KV reservation
keeps its specified budget.
For static KV, startup measures a prefill step with the KV cache in place
and accounts for allocator reservation growth before expanding the pool.
An explicit `VLLM_GGUF_MOE_PREFILL_STAGING_MB` fixes the capacity and disables
automatic growth. The cache uses actual packed expert sizes and route frequencies
to distribute space across layers, changing partitions only when predicted
saved host reads exceed the cost of rebuilding displaced residents. Periodic
refreshes retain selected experts in their existing slots and copy only newly
selected experts, preserving packed quantization bytes. Reusing staging for
prefill or changing the cache layout triggers a rebuild. The maximum refresh
interval is controlled by `VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH` (default: 256 decode steps).
Early decode starts with an interval of at most 16 steps, then doubles the
observation window until the configured limit. With the default setting,
refreshes happen at steps 1, 17, 49, 113, 241, then every 256 steps. This adapts
to changing routes after a long prompt without retaining an early short sample
for a full steady-state interval. Partition changes must repay their copy cost
within the next refresh window. A small route-count readback occurs
only during refresh, not on every token;
`VLLM_GGUF_MOE_EXPERT_CACHE=0` disables the cache.

```bash
vllm serve /path/to/Swift-1.5-Qwen3.8-Flash-Next-IQ2_XS-00001-of-00002.gguf \
  --tensor-parallel-size 2 \
  --dtype half \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --mamba-ssm-cache-dtype float32 \
  --attention-config '{"indexer_kv_dtype": "fp16"}' \
  --engram-config '{"cpu_offload": true}' \
  --enforce-eager
```

The FP32 recurrent cache is independent of the FP16 QSA caches. On gfx906,
[automatic prefill sizing](../../configuration/optimization.md#performance-tuning-with-chunked-prefill)
applies to local text generation and chunkable multimodal models without
speculative decoding or LoRA. The scheduler aligns chunks to recurrent cache
boundaries where required. Set `--max-num-batched-tokens` to use a fixed value.

On gfx906, Qwen4Exp uses the parallel FLA chunk algorithm for GDN prefill,
including continuation from FP32 recurrent state. Packed recurrent decode
is preserved. Set `VLLM_QWEN4EXP_GDN_CHUNK_PREFILL=0` before starting the
server to use the previous recurrent prefill implementation.

FP16 HC down projections with input widths above 8192 and up to 16384 use
a dedicated GEMV for batches of 1–16 tokens on gfx906. Larger batches,
biased projections, batch invariant mode, and explicitly selected linear
backends retain their existing implementation. Set `VLLM_QWEN4EXP_HC_GEMV=0`
to disable this optimization. The FP16 GDN output projection with shape
`[2560, 3072]` also uses the GEMV for single-token decode on gfx906. Set
`VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV=0` to disable that dispatch. These switches
apply to Qwen4Exp; Qwen3.5 models such as Qwen3.8-27B retain their existing GDN
path.

On gfx906, Qwen4Exp GDN with 128-wide key and value heads keeps its recurrent
state in K×V order. This enables the existing warp-cooperative single-token
decode kernel and lets chunk prefill write the same cache layout. Mixed
prefill/decode and recurrent fallback calls receive a V×K view of that cache.
Set `VLLM_QWEN4EXP_GDN_KV_STATE=0` before starting the server to restore V×K
storage.

IQ2_XS, IQ3_S, and IQ4_NL experts use grouped quantized matrix multiplication for
prefill batches at or above `VLLM_GGUF_IQ_MOE_MMQ_MIN_TOKENS` (default: 192 on
gfx906, 256 on other GPUs).
The general `VLLM_GGUF_MOE_MMQ_MIN_TOKENS` threshold also applies. The IQ path
supports models with more than 256 experts and IQ4_NL input widths such as 320.
Smaller batches and decode keep MMVQ.
Set `VLLM_GGUF_IQ_MOE_MMQ=0` before starting the server to use MMVQ for these
experts during prefill as well.

GGUF MoE selects the prefill algorithm independently for the gate/up and down
projections. A supported down projection can use grouped MMQ while gate/up
keeps MMVQ, and vice versa. Token alignment is shared only when both products
use the same tile size. Decode retains its MMVQ path.

On gfx906, short MoE projections use groups of 16 or 32 lanes per output
row, including the fused down projection and weighted sum. The local input
width and the quantization block determine how many lanes the dot product
needs. Longer rows use a full wave. Set `VLLM_GGUF_MOE_SMALL_K_SUBWARP=0`
to use full waves for all rows.

For small FP16 batches on gfx906, gate/up MMVQ can process the same 128
output rows across all routes before moving to the next group of rows.
This improves cache locality when tokens share experts. Both resident
weights and expert address tables use the same schedule. Selection uses
the local projection widths and the number of dot products per wave.
IQ2_XXS and IQ2_XS support one to four tokens. Q5_1, Q4_K, Q5_K and IQ4_XS
use this schedule for two to four tokens. Partial groups of 128 output
rows use the regular schedule.

On gfx906, FP16 grouped MMQ prefill can select wider 32- or 64-token tiles
according to the number of routes per expert and the projection shape.
The kernels reuse packed weights across more tokens and cover Q4_0/Q4_1,
Q5_0/Q5_1, Q8_0, Q2_K through Q6_K, IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S,
IQ4_NL/IQ4_XS, and Q2_0. Selection uses each projection's actual quantization
type, including mixed-quantization models. Small groups retain the original
tiles to limit padding. Other devices, activation dtypes, and unsupported
formats retain their existing dispatch. Q8_0 keeps the original tile.
Automatic selection requires input and output widths of at least 256 and
an average of at least 24 routes per expert (48 for Q4_0/Q4_1,
Q2_K/Q4_K/Q5_K/Q6_K, and IQ4_NL/IQ4_XS, or 32 for IQ4_NL with input width
up to 512). For Q4_K and Q5_K, 32-token tiles reuse activations across
128 output rows when the local output width is a multiple of 128. Other
widths keep the original tile for Q4_K and use 32-row tiles for Q5_K.
Automatic selection uses 64 tokens for Q4_0/Q4_1 and
Q5_0/Q5_1, and 32 for other enabled formats. Set
`VLLM_GGUF_MOE_WIDE_MMQ=0` before starting the server to disable the wider tiles.

Grouped GGUF MoE prefill fuses SiLU-and-multiply with Q8_1 quantization for the
down projection. It preserves the intermediate activation dtype's rounding
and avoids materializing the separate activated tensor. This applies to
supported grouped MMQ formats, including mixed gate/up and down quantization.
Other activations retain the separate path. Set
`VLLM_GGUF_MOE_PREFILL_FUSED_ACT=0` to disable this fusion.

When the eager expert cache is active, prefill staging preserves resident
experts beyond its overwritten prefix and reads those packed weights from HBM.
Overwritten slots fall back to UVA and are refilled before decode uses them.
This shares the existing allocation without reserving additional memory.
Packed-weight copies are format independent; resident experts still follow
the cache's supported quantization formats, device, stream, and serving limits. Set
`VLLM_GGUF_MOE_PREFILL_REUSE=0` to restore full invalidation on each staging lease.

Single-request eager GGUF hybrid models with chunked prefill and prefix caching
can opt into cache pages aligned to the prefill token budget with
`VLLM_GGUF_PREFILL_BLOCK_ALIGN=1`. The planner chooses the
smallest legal page that divides the budget, respects all attention backend
and SSM checkpoint alignments, and grows the minimum page by at most 50%.
For example, a 4096-token budget and a 1600-token minimum page can use 2048-token
pages, allowing full 4096-token chunks. Explicit `--block-size`, packed hybrid
layouts, and heterogeneous KV cache dtypes keep their existing page selection.
If no suitable page exists, the original size is retained. The scheduler still
honors a smaller budget selected later by memory profiling, using private
running state when a cache page requires multiple chunks. This policy is
independent of the weight quantization format. It is disabled by default:
larger pages consume more KV capacity, and fewer chunks do not guarantee
better throughput. Measure both before enabling it for a workload.

Eager prefill batches larger than four tokens share the W1 MMVQ output and
Q8 activation scratch across layers and tail shapes. This scratch belongs
to each runner execution slot and grows only during warmup. Larger unwarmed
shapes use temporary storage, and GPU events protect reuse across streams.
Returned outputs have independent storage. Decode and CUDA Graph capture
retain their existing caches. This reduces persistent memory when increasing
`--max-num-batched-tokens`; attention and other temporary allocations still
need sufficient free memory.

UVA-offloaded GGUF experts use a shared prefill staging buffer when a batch
has at least 32 tokens and at least twice as many expert routes as experts.
Each eligible matrix is copied to the buffer immediately before its product;
W1, W2, and successive layers reuse the same storage. Packed weights and
quantized arithmetic are unchanged. CUDA Graph capture and smaller batches
keep direct UVA reads.

`VLLM_GGUF_MOE_PREFILL_STAGING_MB` fixes this buffer's capacity per device
(initial default: 512 MiB; set to `0` to disable). Eligible expert-cache workers
can grow the default allocation after warmup as described above.
Matrices larger than the budget or with
noncontiguous storage keep direct UVA reads. The buffer is allocated lazily
and counted by the normal memory profiling run. If allocation fails, staging
is disabled for that device. Leave sufficient space for this scratch buffer
when choosing `--cpu-offload-gb`; the setting does not increase the offload
budget automatically.

Qwen4Exp FP16 QSA on gfx906 uses narrow 16-token attention tiles for prefill
with 256-wide heads and 12 query heads per KV head. This avoids the register
pressure of the wider GPU profile; single-token decode and other head or cache
formats retain their existing dispatch.

!!! warning
    We recommend using the tokenizer from base model instead of GGUF model. Because the tokenizer conversion from GGUF is time-consuming and unstable, especially for some models with large vocab size.

GGUF assumes that HuggingFace can convert the metadata to a config file. In case HuggingFace doesn't support your model you can manually create a config and pass it as hf-config-path

```bash
# If your model is not supported by HuggingFace you can manually provide a HuggingFace compatible config path
vllm serve unsloth/Qwen3-0.6B-GGUF:Q4_K_M \
   --tokenizer Qwen/Qwen3-0.6B \
   --hf-config-path Qwen/Qwen3-0.6B
```

You can also use the GGUF model directly through the LLM entrypoint:

??? code

      ```python
      from vllm import LLM, SamplingParams

      # In this script, we demonstrate how to pass input to the chat method:
      conversation = [
         {
            "role": "system",
            "content": "You are a helpful assistant",
         },
         {
            "role": "user",
            "content": "Hello",
         },
         {
            "role": "assistant",
            "content": "Hello! How can I assist you today?",
         },
         {
            "role": "user",
            "content": "Write an essay about the importance of higher education.",
         },
      ]

      # Create a sampling params object.
      sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

      # Create an LLM using repo_id:quant_type format.
      llm = LLM(
         model="unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
         tokenizer="Qwen/Qwen3-0.6B",
      )
      # Generate texts from the prompts. The output is a list of RequestOutput objects
      # that contain the prompt, generated text, and other information.
      outputs = llm.chat(conversation, sampling_params)

      # Print the outputs.
      for output in outputs:
         prompt = output.prompt
         generated_text = output.outputs[0].text
         print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
      ```
