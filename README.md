# vLLM for AMD gfx906

[English](./README_EN.md)

[![vLLM](https://img.shields.io/badge/vLLM-gfx906-red)](https://github.com/vllm-project/vllm)
[![ROCm](https://img.shields.io/badge/ROCm-10.2-purple)](https://rocm.docs.amd.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](https://github.com/vllm-project/vllm/blob/main/LICENSE)

专为 **AMD gfx906 GPU（Radeon VII、Radeon Pro VII、Instinct MI50/MI60）** 优化的 LLM 推理引擎

## 版权声明

本项目基于 [vLLM](https://github.com/vllm-project/vllm) 开发，感谢原项目所有贡献者。

- **原始项目**: [vLLM](https://github.com/vllm-project/vllm) by UC Berkeley Sky Computing Lab
- **许可证**: Apache License 2.0
- **本项目**: 包含针对AMD gfx906 GPU的优化和修复
- **衍生与参考来源**: 本分支在遵循 Apache-2.0 的前提下，吸收并参考了社区已有的 ROCm/gfx906 适配工作，相关归属见 [NOTICE](NOTICE)

详见 [NOTICE](NOTICE) 文件了解完整的归属声明。

## 项目状态

⚠️ **本项目由社区维护中。** 原作者已归档其工作，但本分支持续更新以保持与最新 vLLM 版本的兼容性。

## 最新更新

### ✅ 2026年12月更新

- **ROCm 10.2 与一键安装**：迁移 PyTorch、Triton 和 RCCL 运行栈，提供交互式安装脚本。[PR #34](https://github.com/ttdxq/gfx906-vllm/pull/34)
- **Qwen4-35B-A3B GGUF**：支持文本、图片、内嵌及独立 MTP。[PR #35](https://github.com/ttdxq/gfx906-vllm/pull/35)
- **自适应显存规划与专家驻留**：联合安排 prefill 工作区、KV 与专家缓存，改进 MTP 验证批次的专家访问。[PR #36](https://github.com/ttdxq/gfx906-vllm/pull/36)
- **启动与上下文优化**：双卡清空编译缓存的启动对照从 454.3 秒缩短到 294.0 秒（35.3%）。[PR #38](https://github.com/ttdxq/gfx906-vllm/pull/38)
- **INT8 / INT4 KV Cache**：新增 Qwen4Exp AMD QSA 逐 token-head INT8 与 INT4 KV Cache 量化及 gfx906 加速路径，显著降低长上下文 KV 显存占用。[PR #39](https://github.com/ttdxq/gfx906-vllm/pull/39)、[PR #40](https://github.com/ttdxq/gfx906-vllm/pull/40)
- **HiSparse 1M 上下文**：引入实验性 HiSparse 分层 KV 机制（锁页主存保存全量历史、GPU 保留索引与热页），在单张 32 GiB MI50 上实现 Qwen4-35B-A3B 1M（1,048,576 tokens）上下文推理。[PR #42](https://github.com/ttdxq/gfx906-vllm/pull/42)
- **256K GPU 常驻上下文与 HiSparse 预填充加速**：压缩投影存储并复用临时缓冲，单卡 32 GiB MI50 上 Qwen4（视觉 + MTP=2）的 GPU 常驻 FP16 KV 自动上下文上限从 206,784 提升至 263,232 tokens（约 256K，+27.3%），同时提升 1M HiSparse 预填充与解码吞吐。[PR #43](https://github.com/ttdxq/gfx906-vllm/pull/43)

### ✅ 2026年11月更新

- **Qwen4Exp 架构 GGUF 实验性支持** - 补齐 qwen4exp（Hyper-Connections、门控 DeltaNet、QSA）架构的 GGUF 加载（含分片 checkpoint 与量化 PLE）、分组量化 MoE 内核（IQ2_XS / IQ3_XXS / IQ3_S / IQ4_XS / Q2_0 / Q5_0）、专家缓存与 offload staging；双卡 PCIe TP2 下新增推送式 custom all-reduce 内核。已实测模型见下方列表。

### 支持的模型

⚠️ **重要提示：模型支持状态**

本项目已从上游 vLLM 同步了大量新模型文件（49+ 个模型），但这些模型**未经 ROCm/gfx906 架构的适配和测试**。虽然文件已包含在代码库中，但不保证在 AMD gfx906 GPU 上能正常运行。

**已测试并确认可用：**

- ✅ Qwen/Qwen3.5-0.8B(原始F16权重)
- ✅ Qwen/Qwen3.5-2B(原始F16权重)
- ✅ Qwen/Qwen3.5-4B(原始F16权重)
- ✅ Qwen/Qwen3.5-9B(原始F16权重)
- ✅ unsloth/Qwen3.5-27B-GGUF
- ✅ unsloth/Qwen3.6-27B-GGUF
- ✅ unsloth/Qwen3.8-27B-GGUF
- ✅ unsloth/Qwen3.6-35B-A3B-GGUF
- ✅ unsloth/Qwen3.8-Flash-Next-GGUF（UD-IQ4_XS）
- ✅ ukisai/Swift-1.5-Qwen3.8-Flash-Next-GGUF（IQ2_XS）
- ✅ unsloth/Qwen4-35B-A3B-GGUF

**已知无法运行：**

- ❌ **Qwen/Qwen3.5-35B-A3B-GPTQ-Int4** - MoE + GPTQ Int4 量化组合存在兼容性问题，导致服务无法正常启动或推理失败
- ❌ **cyankiwi/Qwen3.5-35B-A3B-AWQ-4bit** - 在 ROCm 6.4 + gfx906 上实测仍无法正常运行，现象包括返回整串 `!` 或在引擎初始化/推理阶段崩溃

**未经测试的模型（同步自上游，可能不工作）：**

- 🔄 其他 MoE 模型（exaone_moe, glm4_moe_lite 等）
- 🔄 视觉模型（colqwen3, molmo2 等）
- 🔄 音频模型（whisper, funasr 等）
- 🔄 嵌入模型（colbert, voyage 等）
- 🔄 其他新模型

如需使用这些模型，建议先测试基本功能。遇到问题请提交 issue。

## 项目简介

这是 [vLLM](https://github.com/vllm-project/vllm) 的修改版本，专门用于 AMD gfx906 系列 GPU。它包含了针对 gfx906 架构的 ROCm 兼容性优化和变通方案。

**原作者**: [nalanzeyu](https://github.com/nalanzeyu/vllm-gfx906)

## 系统要求

项目的构建和运行基线迁移到 **ROCm 10.2**。

| 项目 | 要求 |
| --- | --- |
| GPU | AMD gfx906，包括 Radeon VII、Radeon Pro VII、Instinct MI50 和 MI60 |
| 系统 | Linux x86_64，已在 Ubuntu 26.04 LTS 验证。需要可用的 AMDGPU 内核驱动和 `/dev/kfd` 访问权限 |
| ROCm | 10.2，包含 HIP 开发工具链和带 gfx906 Tensile 文件的 rocBLAS 5.8 |
| Python | 3.11，预编译的 vLLM、PyTorch 和 Triton wheel 均为 `cp311` |
| PyTorch | `2.15.0+rocm10.2.0.gfx906` 自编版，配套 TorchVision `0.29.2` 和 TorchAudio `2.11.1` 的同栈自编版 |
| Triton | AMD Triton `3.9.0+git0a6e13e6.rocm10.2.0` |
| AMD SMI | `27.2.0` |
| RCCL | `2.32.3`，使用 ROCm 10.2 工具链编译 `gfx906` 设备内核 |

使用当前代码构建的 vLLM 无法保证在旧版 ROCm、PyTorch 或 Triton 环境中运行。旧版系统要求和安装方式请查阅 [ROCm 7.2.4 历史 README](https://github.com/ttdxq/gfx906-vllm/blob/rocm7.2.4/README.md)。

## 安装方式

### 安装预编译 wheel（推荐）

预编译包适用于 Linux x86_64、Python 3.11、ROCm 10.2 和 AMD gfx906，安装时跳过 vLLM 的 C++ 和 HIP 编译。

1. 安装 uv、ROCm 10.2 开发组件，以及 Triton 运行时需要的 C 编译器（Ubuntu 上可安装 `gcc`）。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)
2. 下载 vLLM、PyTorch、TorchVision、TorchAudio 和 Triton 的五个配套 wheel，以及 RCCL 归档。将下载的文件放在同一目录，其中只放一个要安装的 vLLM 版本。[GitHub Releases](https://github.com/ttdxq/gfx906-vllm/releases)
3. 在仓库目录运行安装脚本。

```bash
bash tools/install-gfx906.sh
```

按提示输入 ROCm 和下载目录。ROCm 路径直接回车使用 `/opt/rocm/core-10.2`。脚本会自动查找同目录的 RCCL 归档，找不到时会询问归档路径。如果标准位置缺少 gfx906 Tensile 文件，脚本会询问它们所在的目录。

安装完成后，在仓库目录使用 `./.venv/bin/vllm-gfx906` 启动。新终端可以直接用这个入口，库路径会自动加载。

<details>
<summary>高级安装 · 从源码构建 vLLM</summary>

需要编译本地修改或使用自定义依赖时，按以下步骤从源码安装。即使只用单卡，本文使用的自编 PyTorch 也需要加载兼容的 RCCL。

```bash
sudo apt update
sudo apt install build-essential git ninja-build pkg-config

git clone https://github.com/ttdxq/gfx906-vllm.git
cd gfx906-vllm
uv venv --python 3.11 .venv
```

在仓库目录执行这段环境配置。标准路径可以整段复制。如果 ROCm 安装在其他位置，只需修改 `ROCM_HOME` 那一行。如果 gfx906 Tensile 文件单独安装，则再修改 `ROCBLAS_TENSILE_LIBPATH`。以后从新终端启动 vLLM 时，回到仓库目录重新执行这一段。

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

将 `ASSET_DIR` 设置为预构建包所在的目录，再执行以下命令。

```bash
ASSET_DIR=/path/to/rocm102-packages
mkdir -p "$RCCL_PREFIX"
tar -xzf "$ASSET_DIR/rccl-gfx906-2.32.3-rocm10.2.tar.gz" --strip-components=1 -C "$RCCL_PREFIX"

uv pip install -r requirements/rocm.txt "$ASSET_DIR"/torch*.whl "$ASSET_DIR"/triton-*.whl \
  'amdsmi==27.2.0' 'cmake==4.2.3' ninja 'setuptools-scm>=8' wheel jinja2
PYTORCH_ROCM_ARCH=gfx906 MAX_JOBS="$(nproc)" CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
  uv pip install --no-build-isolation --no-deps -e .
```

`--no-build-isolation --no-deps` 让 vLLM 使用当前环境中预先安装的自编依赖。自行编译 PyTorch 时，设置 `PYTORCH_ROCM_ARCH=gfx906`、`USE_ROCM=1`、`USE_NCCL=1`、`USE_SYSTEM_NCCL=1`、`USE_FLASH_ATTENTION=0` 和 `USE_MEM_EFF_ATTENTION=0`。

也可以先从源码构建 RCCL。安装 CMake，执行上面的环境配置和 `ASSET_DIR` 赋值，再从 `therock-10.2` 标签构建。安装 RCCL 后直接执行上面的两条 `uv pip install` 命令。 [RCCL 源码](https://github.com/ROCm/rocm-systems/tree/therock-10.2/projects/rccl)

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

## 使用方法

### 启动 Qwen4-35B-A3B

Qwen4-35B-A3B UD-Q4_K_XL 已在单张 32 GiB MI50 上运行。将路径替换为模型目录；分片文件放在一起，启动时指定第一片。

使用高级安装的用户，在已配置的终端中将示例里的 `./.venv/bin/vllm-gfx906` 换成 `vllm`。

```bash
QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-GGUF

./.venv/bin/vllm-gfx906 serve \
  "$QWEN4_MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --served-model-name qwen4-35b \
  --port 8000 \
  --max-model-len auto \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 --enable-auto-tool-choice
```

默认单卡、MTP 关闭。`auto` 按启动时可用显存适配上下文，最终长度见日志。复现上述约 223K 容量时，另加 `--max-num-seqs 1`、下文的 MTP=2 和单图配置。

Qwen4-35B-A3B GGUF 通常应保留 CUDA/HIP Graph，不主动添加 `--enforce-eager`。

### 双卡张量并行（TP=2）

双卡复用安装时配置的 RCCL。选择两张 GPU，并将张量并行大小设为 `2`：

```bash
HIP_VISIBLE_DEVICES=0,1 ./.venv/bin/vllm-gfx906 serve \
  "$QWEN4_MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --served-model-name qwen4-35b \
  --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len auto \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 --enable-auto-tool-choice
```

使用其他两张卡时修改设备编号。双张 16 GiB gfx906 也有 Qwen4 Q4_K_M、图片与 MTP=2 的社区实测，见性能报告。

### MTP 投机解码

MTP 默认关闭。Qwen4 可先使用深度 2：主 GGUF 含 MTP 权重时，在启动命令中追加：

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

使用独立 MTP GGUF 时，指定匹配的草稿文件，并显式填写 `"quantization":"gguf"`：

```bash
--speculative-config '{"method":"mtp","model":"/path/to/MTP-Qwen4-35B-A3B-Q8_0.gguf","quantization":"gguf","num_speculative_tokens":2}'
```

`num_speculative_tokens` 是每轮提出的草稿 token 数。Qwen4 的 4K/512 单请求实测中，MTP=2 将 decode 从 69.72 提升到 93.78 tok/s。

### GGUF 多模态输入

把匹配的视觉投影文件放在主 GGUF 同一目录，文件名包含 `mmproj`：

- 目录只有一组主模型和一个投影文件时，`mmproj-F16.gguf` 或 `mmproj-BF16.gguf` 即可自动识别。
- 混放不同模型时，投影文件需带相同模型名称，例如 `mmproj-Qwen4-35B-A3B-F16.gguf`。

需要图片输入时，按实际需求设置图片数量与 profiling 尺寸，例如：

```bash
--limit-mm-per-prompt '{"image":{"count":1,"width":512,"height":512},"video":0}'
```

`width`、`height` 是启动 profiling 尺寸，运行时仍需为实际图片预留显存。同目录有 `mmproj`、本次只跑文本时，可追加 `--language-model-only`。`--limit-mm-per-prompt '{"image":0,"video":0}'` 也能禁止图片、视频输入；要让自动专家卸载生效，应使用前者。

### 测试 API

```bash
curl http://localhost:8000/v1/models

curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b",
    "messages": [{"role": "user", "content": "你好！请介绍一下你自己"}]
  }'
```

### Python 客户端示例

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="token-not-required",
)

response = client.chat.completions.create(
    model="qwen4-35b",
    messages=[{"role": "user", "content": "写一首关于编程的俳句"}],
)

message = response.choices[0].message
reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
if reasoning:
    print(reasoning)
print(message.content or "")
```

启用推理解析后，思考内容与最终回答分开返回：当前字段是 `reasoning`，旧版为 `reasoning_content`。只读 `content` 时，可能在思考期间看不到文本；流式客户端也应处理对应的 delta 字段。复杂推理应留足上下文与输出预算。

## 量化支持

| 格式 | 支持情况 |
| --- | --- |
| GGUF | ✅ 推荐；已验证 Qwen4-35B-A3B、Qwen3.8-27B、Qwen3.8-Flash-Next |
| FP16 | ✅ 支持；需要足够显存 |
| GPTQ / AWQ | ⚠️ 部分模型支持；AWQ 稠密层使用 gfx906 W4A16 HIP 内核 |

**已知无法运行：**

- ❌ **Qwen/Qwen3.5-35B-A3B-GPTQ-Int4** - MoE + GPTQ Int4 量化组合存在兼容性问题，导致服务无法正常启动或推理失败
- ❌ **cyankiwi/Qwen3.5-35B-A3B-AWQ-4bit** - 在 ROCm 6.4 + gfx906 上实测仍无法正常运行，现象包括返回整串 `!` 或在引擎初始化/推理阶段崩溃

## 已知限制

1. **上下文与并发共用显存。** 图像、文本和输出共同占用上下文；增加并发、视觉或 MTP 后，自动容量会变化。
2. **专家卸载需要足够主存。** Flash-Next 的 PLE 和部分专家可能位于主存，PCIe 带宽、主存与 swap 压力会影响速度。
3. **自动专家卸载有配置边界。** 本地 MoE GGUF、gfx906、FP16、单机 TP 等受支持配置才会估算；显式指定编译/Graph 模式、捕获尺寸或开启多模态会跳过该路径，详见下节。
4. **量化与视觉支持按模型区分。** GPTQ/AWQ 的已知失败模型见上表；图片功能需要匹配的 `mmproj`。

## 性能优化建议

### 通用建议

- 先用默认配置与 `--max-model-len auto`，查看日志中的上下文、prefill 分块、Graph 和卸载结果。
- **显存紧张且需要长上下文时，可以启用 INT8 KV 缓存。** 使用 `--kv-cache-dtype int8_per_token_head`，在相同的显存预算下可缓存更多 token。INT8 KV 量化可能造成精度损失，建议用实际业务输入验证输出质量。
- **专家能留在显存时保留默认 Graph，需要专家卸载时保留自动卸载路径。** 自动卸载时省略 `--cpu-offload-gb`、`--cpu-offload-params`、编译模式和 Graph 参数。纯文本与视觉模式均支持自动估算，装不下时程序会卸载 `experts`。视觉模式会计入配套视觉权重和前端多模态显存预留，再通过启动探测分配 KV 与专家池。gfx906、FP16 GGUF 的 Qwen4Exp 模型在单请求、MTP=2、DP/PP 各为 1 且关闭微批交叠时，默认使用 FULL decode Graph 和驻留专家缓存。其他自动卸载配置使用 eager。视觉输入规模通过 `--limit-mm-per-prompt` 配置，容量以实际启动日志为准。

### Qwen4-35B-A3B

- 保留默认 HIP Graph，不加 `--enforce-eager`；MTP 可使用深度 2。
- 单请求优先 `--max-num-seqs 1`。需要多并发时增大该值，并保留自动 Graph 捕获尺寸。
- **可将第 3、39 层的 KV 缓存保留为 FP16，以改善解码速度。** 在 FP16 计算配置下，启用 INT8 KV 后追加 `--kv-cache-dtype-skip-layers 3 39`。在 128K 上下文配置下，缓存相同数量的 token 时，混合方案的 **KV 缓存显存占用**比纯 INT8 约高 **16%**。

#### 用 HiSparse 分层 KV 扩展到 1M 上下文

显存足够时，优先让 KV 全部驻留在 GPU 上。上下文超过全显存容量时，可启用实验性的 HiSparse。它将 QSA 的完整 K/V 存入锁页主存，在 GPU 上保留索引和热页。访问未驻留的数据会增加 PCIe 传输开销。

在单张 32 GiB MI50 上运行 Qwen4-35B-A3B UD-Q4_K_XL 时，保留模型目录中的配套 `mmproj` 文件以启用视觉。沿用[单卡启动示例](#启动-qwen4-35b-a3b)中的 `QWEN4_MODEL_DIR`，用以下命令开启 MTP=2 和 1M 上下文。

```bash
./.venv/bin/vllm-gfx906 serve \
  "$QWEN4_MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --served-model-name qwen4-35b --port 8000 \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
  --max-model-len 1048576 --max-num-seqs 1 \
  --kv-cache-dtype float16 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":23}}'
```

`host_pool_gib` 是每个数据并行副本的 KV 主存预算。此例需为 KV 预留 23 GiB 可锁页主存，另需为模型权重和系统留出内存。启动后查看日志中的 `HiSparse HMA` 和 `GPU + host KV cache size`，确认分层已启用且容量足以容纳输入和输出。[HiSparse 设计与配置](docs/design/hisparse.md#qsa-models)

### Qwen3.8-27B

- 保留默认解码 Graph，prefill 分块用自动选择。

### Qwen3.8-Flash-Next

- UD-IQ4_XS 在双张 32 GiB 卡上通常需要专家卸载。纯文本和视觉模式均可使用自动预算，设置 `--max-num-seqs 1` 和 MTP=2 后，默认启用 FULL decode Graph 与专家驻留。FP16、INT8 KV 均支持。图捕获占用计入显存预算，自动分配的专家池和 KV 容量会相应变化。设置 `VLLM_GGUF_MOE_EXPERT_GRAPH=0` 可恢复自动卸载的 eager 路径，显式 `--enforce-eager` 同样生效。
- Swift IQ2_XS 已有专家全显存驻留的记录，可在权重量化质量、主存占用与速度之间选择。
- prefill 分块保留自动探测，避免大工作区挤压专家缓存；使用包含专家驻留与 MTP 验证修复的新版代码。

### 双卡 16 GiB 的可选省显存设置

[Issue #37 社区实测](https://github.com/ttdxq/gfx906-vllm/issues/37#issuecomment-7476317978)使用 Qwen4 Q4_K_M、TP2、单请求、MTP=2。可以在相同用途下追加：

```bash
--max-num-seqs 1 --compilation-config '{"cudagraph_capture_sizes":[1,3]}'
```

该配置每卡节省约 0.2 GiB；更换并发或 MTP 深度时恢复自动尺寸。独立 MTP 中与主模型完全相同的 `output.weight`、`token_embd.weight` 可由支持共享的加载器复用，社区使用去重文件每卡又节省约 0.33 GiB。不要删除不同的张量，保留原始文件。此 Graph 设置用于专家无需卸载的配置。

## 性能报告

以下为 ROCm 10.2 的近期记录，单位 tok/s，1K=1,024 tokens。主表均为单请求、FP16 计算、实际输出至少 512 tokens；各行列明配置与日期。

Qwen4 两项各取对应配置下输入最长的成功请求，沿用测速 CSV 的预填充速度和输出速度。两项的输入长度不同，速度差异不能单独归因于 KV 分层。其余各项的 Prefill 按输入长度除以客户端 TTFT 计算，Decode 按首 token 之后的输出数除以解码耗时计算。

| 模型 | GPU | 输入／实际输出 | 执行配置 | Prefill | Decode | 来源／日期 |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Qwen4-35B-A3B UD-Q4_K_XL | MI50 32 GiB ×1 | 204,800／1,024 | 视觉开启，MTP=2，FP16 全显存 KV，自动上限 206,784 | 1473.39 | 113.10 | 2026-12-21，单次 |
| Qwen4-35B-A3B UD-Q4_K_XL | MI50 32 GiB ×1 | 1,024,000／1,024 | 视觉开启，MTP=2，FP16 分层 KV（HiSparse），上限 1,048,576 | 852.50 | 76.47 | 2026-12-22，单次 |
| Qwen3.8-27B UD-Q6_K_XL | MI50 32 GiB ×1 | 16,384／1,024 | 解码 Graph，无 MTP，3 GiB KV，4,096 分块 | 238.57 | 18.88 | 2026-12-03，两轮均值 |
| Qwen3.8-Flash-Next UD-IQ4_XS | MI50 32 GiB ×2 | 16,384／1,024 | TP2，eager，无 MTP，9 GiB/卡专家卸载，8,192 分块 | 833.82 | 33.27 | [PR #35](https://github.com/ttdxq/gfx906-vllm/pull/35)，单次暖态 |
| Swift-1.5-Qwen3.8-Flash-Next IQ2_XS | MI50 32 GiB ×2 | 16,384／1,024 | TP2，eager，无 MTP，专家全驻留，1 GiB/卡 KV，8,192 分块 | 889.83 | 40.67 | 2026-12-02，两轮均值 |

### 长上下文与启动

- **Qwen4，PR #38**：单卡 32 GiB、单请求、允许一张图、MTP=2、HIP Graph，自动上下文 **228,672 tokens（约 223K）**。两次 131,072 输入／128 输出的文本请求，prefill 为 **949.7～949.9**、decode 为 **85.8～85.9 tok/s**。双卡 TP2、纯文本、无 MTP、263,168 上下文的启动对照中，清空编译缓存后的启动耗时 **454.3 → 294.0 秒（减少 35.3%）**，有缓存重启 **119.7 秒**，各一次。[PR #38](https://github.com/ttdxq/gfx906-vllm/pull/38)
- **Flash，256K 容量**：ROCm 10.2、TP2、eager、无 MTP、9 GiB/卡专家卸载下，262,105 输入／9 输出的检索请求正确返回编号，prefill **796.19 tok/s**。[PR #34](https://github.com/ttdxq/gfx906-vllm/pull/34)

### 双卡 16 GiB 社区参考

Qwen4-35B-A3B Q4_K_M，双张 16 GiB Radeon Pro VII / MI50、PCIe 3.0 ×8/×8、TP2、单请求。启用 Graph、MTP=2 和图片输入、上下文设为 64K 时，报告 prefill 约 **1,290 tok/s**，1.5K／22K 上下文的 decode 为 **97／96 tok/s**，64K 输入时约 **93 tok/s**。评论未提供输出长度，作为社区参考单列。[Issue #37](https://github.com/ttdxq/gfx906-vllm/issues/37#issuecomment-7476317978)

## 故障排除

先用 `rocm-smi` 查看显存、功耗和进程，用 `free -h` 查看主存与 swap，再结合服务日志定位：

| 症状 | 日志／检查重点 | 处理 |
| --- | --- | --- |
| 首次启动慢 | 权重加载、编译、autotune、Graph 捕获进度 | 保留编译缓存；若已初始化完成仍停顿，检查主存、swap 和 worker 错误 |
| Qwen4 decode 慢、功耗低 | 是否传了 `--enforce-eager` | 专家可驻留时移除该参数，保留默认 Graph |
| Flash 加载 OOM | 显式 Graph 参数、自动卸载日志、是否加载 `mmproj` | 去掉编译/Graph 覆盖；纯文本加 `--language-model-only`，需要视觉则手动设置专家卸载 |
| KV 或运行中 OOM | 实际上下文、并发、图片尺寸 | 用 `--max-model-len auto` 或较小固定长度，按需求降低 `--max-num-seqs`、图片 profiling 尺寸 |
| 旧版 GGUF 视觉 processor 路径报错 | 对照 processor 解析错误栈 | 可加 `--no-mm-device-do-normalize`，将归一化放在 CPU；该参数不是关闭归一化 |

## 贡献

欢迎贡献！你可以：

- 报告 bug
- 提出新功能建议
- 提交 pull request
- 改进文档

## 致谢

- **原始 vLLM**: [UC Berkeley Sky Computing Lab](https://sky.cs.berkeley.edu)
- **ROCm 移植**: [Said-Akbar/vllm-rocm](https://github.com/Said-Akbar/vllm-rocm)
- **gfx906 分支**: [nalanzeyu/vllm-gfx906](https://github.com/nalanzeyu/vllm-gfx906)
- **gfx906 社区适配分支**: [ai-infos/vllm-gfx906-mobydick](https://github.com/ai-infos/vllm-gfx906-mobydick)
- **Triton for gfx906**: [nlzy/triton-gfx906](https://github.com/nlzy/triton-gfx906)

## 许可证

Apache License 2.0 - 详见 [LICENSE](LICENSE)

## 引用

如果你在研究中使用了本分支，请同时引用原始 vLLM 论文并说明 gfx906 适配：

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## 联系方式

- **问题反馈**: [GitHub Issues](https://github.com/ttdxq/gfx906-vllm/issues)
- **讨论交流**: [GitHub Discussions](https://github.com/ttdxq/gfx906-vllm/discussions)

---

**注意**: 本项目为社区维护的分支。使用风险自负，特别是作为硬件购买的参考依据。
