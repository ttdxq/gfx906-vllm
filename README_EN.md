[简体中文](./README.md)

# vLLM for AMD gfx906

[![vLLM](https://img.shields.io/badge/vLLM-gfx906-red)](https://github.com/vllm-project/vllm)
[![ROCm](https://img.shields.io/badge/ROCm-6.3+-purple)](https://rocm.docs.amd.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](https://github.com/vllm-project/vllm/blob/main/LICENSE)

**An LLM inference engine optimized for AMD gfx906 GPUs (Radeon VII, Radeon Pro VII, Instinct MI50/MI60)**

## Copyright Notice

This project is based on [vLLM](https://github.com/vllm-project/vllm). We thank all contributors to the original project.

- **Original project**: [vLLM](https://github.com/vllm-project/vllm) by the UC Berkeley Sky Computing Lab
- **License**: Apache License 2.0
- **This project**: Includes optimizations and fixes for AMD gfx906 GPUs
- **Derived and referenced work**: This branch incorporates and references existing community ROCm/gfx906 adaptation work under the Apache-2.0 license. See [NOTICE](NOTICE) for attribution.

See [NOTICE](NOTICE) for the complete attribution statement.

## Project Status

⚠️ **This project is community-maintained.** The original author has archived their work, but this branch continues to be updated for compatibility with recent vLLM versions.

## Latest Updates

### ✅ December 2026 Update

- **Qwen4-35B-A3B GGUF support** has been verified for text inference and image input.

### ✅ November 2026 Update

- **Experimental Qwen4Exp architecture GGUF support** - Adds GGUF loading for the qwen4exp architecture (Hyper-Connections, gated DeltaNet, QSA; sharded checkpoints and quantized PLE included), grouped-quantized MoE kernels (IQ2_XS / IQ3_XXS / IQ3_S / IQ4_XS / Q2_0 / Q5_0), and the expert cache with offload staging, plus a push-based custom all-reduce kernel for two-GPU PCIe TP2. Verified models are listed below.

### ✅ October 2026 Update

- **Upstream vLLM synced to 08a65e287e (two merge rounds, 1382 upstream commits)** - Measured on Qwen3.8-27B GGUF: real prefill of a 9.2k-token prompt improves from 134.8 to ≥213 tok/s, decode stays at parity, and prefix caching is now on by default (warm prefill 3537 tok/s).
- **Specialized split-KV prefill attention kernel enabled by default on gfx906** - replaces the previous opt-in path, with automatic fallback for fp8 KV caches.
- **Security and compatibility** - both rounds of upstream security fixes and dependency floors; extended Python 3.10 compatibility shims; platform-safe flash-attention utils stubs; removal of cascade attention, Medusa/MLP speculator, torch.compile sequence parallelism / async TP, and the legacy Ray executor.

### ✅ September 2026 Update

- **Qwen3.5 MoE architecture GGUF support (multimodal and MTP working)** - Added model construction, expert weight loading, and the multimodal input pipeline for qwen35moe GGUF checkpoints; both `mmproj` image input and MTP speculative decoding are verified working on a single 32 GiB gfx906 GPU.

### ✅ August 2026 Update

- **Qwen3.5 multimodal GGUF support** - Added vision configuration, weight-name mapping, Conv3d patch-embedding merging, and multimodal input processing for Qwen3.5 GGUF main models and `mmproj` files.

### Supported Models

**⚠️ Important: model support status**

Many new model implementations (49+) have been synchronized from upstream vLLM, but they **have not been adapted or tested for ROCm/gfx906**. Their presence in the repository does not guarantee that they will run correctly on AMD gfx906 GPUs.

**Tested and confirmed working:**

- ✅ Qwen/Qwen3.5-0.8B (original F16 weights)
- ✅ Qwen/Qwen3.5-2B (original F16 weights)
- ✅ Qwen/Qwen3.5-4B (original F16 weights)
- ✅ Qwen/Qwen3.5-9B (original F16 weights)
- ✅ unsloth/Qwen3.5-27B-GGUF
- ✅ unsloth/Qwen3.6-27B-GGUF
- ✅ unsloth/Qwen3.8-27B-GGUF
- ✅ unsloth/Qwen3.6-35B-A3B-GGUF
- ✅ unsloth/Qwen3.8-Flash-Next-GGUF (UD-IQ4_XS)
- ✅ ukisai/Swift-1.5-Qwen3.8-Flash-Next-GGUF (IQ2_XS)
- ✅ unsloth/Qwen4-35B-A3B-GGUF

**Known not to work:**

- ❌ **Qwen/Qwen3.5-35B-A3B-GPTQ-Int4** - The MoE + GPTQ Int4 combination has compatibility problems that prevent normal startup or inference.
- ❌ **cyankiwi/Qwen3.5-35B-A3B-AWQ-4bit** - Testing on ROCm 6.4 + gfx906 still failed. Observed symptoms include output consisting entirely of `!` characters and crashes during engine initialization or inference.

**Untested models synchronized from upstream (may not work):**

- 🔄 Other MoE models, such as exaone_moe and glm4_moe_lite
- 🔄 Vision models, such as colqwen3 and molmo2
- 🔄 Audio models, such as whisper and funasr
- 🔄 Embedding models, such as colbert and voyage
- 🔄 Other new models

Test basic functionality before relying on these models. Please submit an issue if you encounter a problem.

## Overview

This is a modified version of [vLLM](https://github.com/vllm-project/vllm) for AMD gfx906 GPUs. It includes ROCm compatibility fixes, workarounds, and optimizations for the gfx906 architecture.

**Original author**: [nalanzeyu](https://github.com/nalanzeyu/vllm-gfx906)

## Requirements

The project now targets **ROCm 10.2** for builds and runtime.

| Component | Requirement |
| --- | --- |
| GPU | AMD gfx906, including Radeon VII, Radeon Pro VII, Instinct MI50, and MI60 |
| System | Linux x86_64, tested on Ubuntu 26.04 LTS. Requires a working AMDGPU kernel driver and access to `/dev/kfd` |
| ROCm | 10.2 with the HIP development toolchain and rocBLAS 5.8 with gfx906 Tensile files |
| Python | 3.11. The prebuilt vLLM, PyTorch, and Triton wheels are tagged `cp311` |
| PyTorch | Custom `2.15.0+rocm10.2.0.gfx906` build with TorchVision `0.29.2` and TorchAudio `2.11.1` built for the same stack |
| Triton | AMD Triton `3.9.0+git0a6e13e6.rocm10.2.0` |
| AMD SMI | `27.2.0` |
| RCCL | `2.32.3` with `gfx906` device kernels built using ROCm 10.2 |

vLLM built from the current source may be incompatible with older ROCm, PyTorch, or Triton environments. For earlier requirements and installation steps, see the [ROCm 7.2.4 README](https://github.com/ttdxq/gfx906-vllm/blob/rocm7.2.4/README_EN.md).

## Installation

### Install the prebuilt wheel (recommended)

The prebuilt package targets Linux x86_64, Python 3.11, ROCm 10.2, and AMD gfx906. Installation skips the vLLM C++ and HIP build.

1. Install uv, the ROCm 10.2 development components, and a C compiler for Triton at runtime (`gcc` on Ubuntu). [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
2. Download the matching vLLM, PyTorch, TorchVision, TorchAudio, and Triton wheels and the RCCL archive. Put them in the same directory with one version of the vLLM wheel. [GitHub Releases](https://github.com/ttdxq/gfx906-vllm/releases)
3. Run the installer from the repository directory.

```bash
bash tools/install-gfx906.sh
```

Enter the ROCm and download directories when prompted. Press Enter to use the default ROCm path, `/opt/rocm/core-10.2`. The installer looks for the RCCL archive in the download directory and asks for its path if needed. If gfx906 Tensile files are missing from the standard location, it asks where they are installed.

After installation, use `./.venv/bin/vllm-gfx906` from the repository directory. The launcher sets the library paths when you run it in a new terminal.

<details>
<summary>Advanced installation (build vLLM from source)</summary>

Use these steps to build local changes or use custom dependencies. The custom PyTorch build used here needs a compatible RCCL library even on a single GPU.

```bash
sudo apt update
sudo apt install build-essential git ninja-build pkg-config

git clone https://github.com/ttdxq/gfx906-vllm.git
cd gfx906-vllm
uv venv --python 3.11 .venv
```

Run this environment setup from the repository directory. You can use the entire block as written with the default paths. If you installed ROCm elsewhere, change only `ROCM_HOME`. If you installed the gfx906 Tensile files separately, also set `ROCBLAS_TENSILE_LIBPATH` to their directory. Run this block again from the repository directory before starting vLLM in a new terminal.

```bash
source .venv/bin/activate

export ROCM_HOME=/opt/rocm/core-10.2
RCCL_PREFIX="$HOME/.local/rccl-2.32.3-gfx906"
export ROCM_PATH="$ROCM_HOME"
export PATH="$ROCM_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$RCCL_PREFIX/lib:$ROCM_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_LIBHIP_PATH="$ROCM_HOME/lib/libamdhip64.so"
export ROCBLAS_TENSILE_LIBPATH="$ROCM_HOME/lib/rocblas/library"
export VLLM_NCCL_SO_PATH="$RCCL_PREFIX/lib/librccl.so"
```

Set `ASSET_DIR` to the directory containing the prebuilt packages and run the following commands.

```bash
ASSET_DIR=/path/to/rocm102-packages
mkdir -p "$RCCL_PREFIX"
tar -xzf "$ASSET_DIR/rccl-gfx906-2.32.3-rocm10.2.tar.gz" --strip-components=1 -C "$RCCL_PREFIX"

uv pip install -r requirements/rocm.txt "$ASSET_DIR"/torch*.whl "$ASSET_DIR"/triton-*.whl \
  'amdsmi==27.2.0' 'cmake==4.2.3' ninja 'setuptools-scm>=8' wheel jinja2
PYTORCH_ROCM_ARCH=gfx906 MAX_JOBS="$(nproc)" CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
  uv pip install --no-build-isolation --no-deps -e .
```

The `--no-build-isolation --no-deps` flags let vLLM use the custom dependencies already installed in the active environment. When building PyTorch from source, set `PYTORCH_ROCM_ARCH=gfx906`, `USE_ROCM=1`, `USE_NCCL=1`, `USE_SYSTEM_NCCL=1`, `USE_FLASH_ATTENTION=0`, and `USE_MEM_EFF_ATTENTION=0`.

To build RCCL from source, install CMake, run the environment setup above, and set `ASSET_DIR`. After installing RCCL from the `therock-10.2` tag, run the two `uv pip install` commands above. [RCCL source](https://github.com/ROCm/rocm-systems/tree/therock-10.2/projects/rccl)

```bash
git clone --depth 1 --branch therock-10.2 https://github.com/ROCm/rocm-systems.git
cmake -S rocm-systems/projects/rccl -B rccl-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ROCM_HOME" \
  -DCMAKE_C_COMPILER="$ROCM_HOME/lib/llvm/bin/amdclang" \
  -DCMAKE_CXX_COMPILER="$ROCM_HOME/lib/llvm/bin/amdclang++" \
  -DCMAKE_INSTALL_PREFIX="$RCCL_PREFIX" -DGPU_TARGETS=gfx906 -DBUILD_TESTS=OFF
cmake --build rccl-build --parallel
cmake --install rccl-build
```

</details>

## Usage

### Start the Server

For a manual installation, replace `./.venv/bin/vllm-gfx906` in the examples with `vllm` and run them in the configured terminal.

```bash
# Explicitly disable multimodal inputs for a text model or text-only workload
./.venv/bin/vllm-gfx906 serve Qwen/Qwen3.5-0.8B \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --reasoning-parser qwen3_5 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}'

# Set the GPU memory utilization explicitly
./.venv/bin/vllm-gfx906 serve Qwen/Qwen3.5-0.8B \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --reasoning-parser qwen3_5
```

### Dual-GPU Tensor Parallelism (TP=2)

Dual-GPU tensor parallelism uses the RCCL library configured during installation. Prefix the server command with `HIP_VISIBLE_DEVICES=0,1` and set `--tensor-parallel-size 2`. Adjust the device IDs to select a different pair.

### Qwen3.5 Family Multimodal GGUF Support

Place the main model and its matching `mmproj` file in the same directory and use recognizable paired filenames.

To constrain the dummy image size used during startup profiling, set `width` and `height` to values that match the largest images expected by the workload:

```bash
--limit-mm-per-prompt '{"image":{"count":1,"width":512,"height":512},"video":0}'
```

`width` and `height` constrain the dummy image used during startup profiling; they are not hard limits on runtime images. Production profiling should use dimensions that match the largest expected runtime image.

### Test the API

```bash
# List available models
curl http://localhost:8000/v1/models

# Send a chat completion request
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-0.8B",
    "messages": [{"role": "user", "content": "Hello! Please introduce yourself."}],
    "max_tokens": 100
  }'
```

### Python Client Example

```python
from openai import OpenAI

# Initialize the client
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="token-not-required"
)

# Send a chat completion request
response = client.chat.completions.create(
    model="Qwen/Qwen3.5-0.8B",
    messages=[
        {"role": "user", "content": "Write a haiku about programming."}
    ],
    max_tokens=100
)

print(response.choices[0].message.content)
```

## Core Changes

### 1. ROCm GEMM Optimization

- **Problem**: ROCm GEMM compatibility and performance on gfx906 vary with batch size, matrix shape, and dtype.
- **Solution**: Select an implementation based on the input shape. Eligible single-token FP16 operations use `LLMM1`, some small non-gfx9 batches use Triton, and other gfx906 cases use the PyTorch/ROCm GEMM fallback.
- **Modified file**: `vllm/model_executor/layers/utils.py`

### 2. CacheConfig Compatibility

- Fixed the `mamba_cache_mode` attribute for hybrid models.
- Updated Qwen3.5 model-loading logic.

### 3. Platform Detection

- Improved ROCm platform detection for gfx906.
- Improved attention backend selection.

## Quantization Support

Based on testing from the original project:

- ⚠️ **GPTQ** - Some models work, but kernel, tensor-shape, and MoE combinations may still have compatibility or performance problems.
- ⚠️ **AWQ** - Some dense models work. Dense linear layers on gfx906 use the W4A16 HIP kernel selected by the mixed-precision backend, but some models may still produce invalid output or fail during startup.
- ⚠️ **W4A16 INT** - Some models do not work (via llm-compressor).
- ⚠️ **Quantized MoE models** - Significantly slower and not recommended.
- ⚠️ **Unquantized models** - Slightly slower, but usable.

Dense AWQ layers on gfx906 convert checkpoint weights to the shared packed format and use the gfx906 W4A16 HIP kernel selected by the mixed-precision backend; Marlin hardware support is not required.

See [Issue #29](https://github.com/nlzy/vllm-gfx906/issues/29) for more information.

## Known Limitations

1. **Slow first inference** - Triton kernels must be compiled on their first use.
2. **High memory usage** - KV cache preallocation can consume a large amount of GPU memory.
3. **Experimental software** - Use at your own risk.
4. **MoE + GPTQ compatibility** - Large MoE + GPTQ Int4 models such as Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 have known problems:
   - Triton kernels can encounter memory access errors with specific tile sizes.
   - The AITER backend is unstable in complex MoE routing scenarios.
   - Prefer an unquantized MoE model or a smaller MoE + GPTQ model.

## Performance Tuning

1. **Reduce `max-model-len`** - Saves memory, especially for smaller models.
2. **Set `--gpu-memory-utilization`** - Controls memory allocation explicitly.
3. **Keep the default eager decode path** - CUDA/HIP Graph paths for Qwen3.5/Qwen3.8 GGUF are intended only for troubleshooting and experimental validation.
4. **Constrain multimodal profiling dimensions** - Use `--limit-mm-per-prompt` to match the expected image count and maximum test dimensions.
5. **Check process ownership before restarting** - Use `rocm-smi` and `ps` to inspect GPU usage and avoid terminating processes that belong to another GPU workstream.

## Troubleshooting

### The Server Appears to Hang on the First Request

This is expected while Triton compiles kernels. Wait one or two minutes.

### GPU Out-of-Memory Errors

- Use `rocm-smi` to inspect memory use and process ownership on the target GPU.
- Reduce `--max-model-len`, `--max-num-batched-tokens`, or the KV cache size.
- Reduce the profiling image dimensions for multimodal models with `--limit-mm-per-prompt`.
- If the OOM occurs during vision profiling at startup, temporarily use `--skip-mm-profiling` to determine whether the profiling peak is the cause.

## Contributing

Contributions are welcome. You can:

- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation

## Acknowledgments

- **Original vLLM**: [UC Berkeley Sky Computing Lab](https://sky.cs.berkeley.edu)
- **ROCm port**: [Said-Akbar/vllm-rocm](https://github.com/Said-Akbar/vllm-rocm)
- **gfx906 branch**: [nalanzeyu/vllm-gfx906](https://github.com/nalanzeyu/vllm-gfx906)
- **gfx906 community adaptation**: [ai-infos/vllm-gfx906-mobydick](https://github.com/ai-infos/vllm-gfx906-mobydick)
- **Triton for gfx906**: [nlzy/triton-gfx906](https://github.com/nlzy/triton-gfx906)

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Citation

If you use this branch in research, cite the original vLLM paper and mention the gfx906 adaptation:

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact

- **Issue tracker**: [GitHub Issues](https://github.com/ttdxq/gfx906-vllm/issues)
- **Discussions**: [GitHub Discussions](https://github.com/ttdxq/gfx906-vllm/discussions)

---

**Note**: This is a community-maintained branch. Use it at your own risk, especially when making hardware purchasing decisions.
