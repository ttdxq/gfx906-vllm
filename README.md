[English](./README_EN.md)

# vLLM for AMD gfx906

[![vLLM](https://img.shields.io/badge/vLLM-gfx906-red)](https://github.com/vllm-project/vllm)
[![ROCm](https://img.shields.io/badge/ROCm-6.3+-purple)](https://rocm.docs.amd.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](https://github.com/vllm-project/vllm/blob/main/LICENSE)

**专为 AMD gfx906 GPU（Radeon VII、Radeon Pro VII、Instinct MI50/MI60）优化的 LLM 推理引擎**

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

- **Qwen4-35B-A3B GGUF 支持**已通过文本推理和图片输入验证。

### ✅ 2026年11月更新

- **Qwen4Exp 架构 GGUF 实验性支持** - 补齐 qwen4exp（Hyper-Connections、门控 DeltaNet、QSA）架构的 GGUF 加载（含分片 checkpoint 与量化 PLE）、分组量化 MoE 内核（IQ2_XS / IQ3_XXS / IQ3_S / IQ4_XS / Q2_0 / Q5_0）、专家缓存与 offload staging；双卡 PCIe TP2 下新增推送式 custom all-reduce 内核。已实测模型见下方列表。

### ✅ 2026年10月更新

- **上游 vLLM 同步至 08a65e287e（两轮合并，共 1382 个上游提交）** - 集成后 Qwen3.8-27B GGUF 实测：9.2k-token 长上下文真实 prefill 从 134.8 提升至 ≥213 tok/s，decode 持平，前缀缓存默认开启（热请求 prefill 3537 tok/s）。
- **gfx906 专用 split-KV prefill 注意力内核默认启用** - 取代上一版本的 opt-in 路径，并对 fp8 KV cache 自动回退。
- **安全与兼容性** - 合入两轮上游安全修复与依赖下限；扩展 Python 3.10 兼容；flash-attn 工具改为平台安全桩；移除 cascade attention、Medusa/MLP speculator、torch.compile 序列并行/异步 TP 与旧版 Ray executor。

### ✅ 2026年9月更新

- **Qwen3.5 MoE 架构 GGUF 支持（多模态、MTP 可用）** - 补齐 qwen35moe 架构 GGUF 的模型构建、专家权重加载与多模态输入链路；mmproj 图片输入与 MTP 投机解码均已在单张 32 GiB gfx906 GPU 上实测可用。

### ✅ 2026年8月更新

- **Qwen3.5 多模态 GGUF 支持** - 补齐 Qwen3.5 GGUF 主模型与 `mmproj` 的视觉配置、权重名称映射、Conv3d patch embedding 合并和多模态输入处理链路。

### 支持的模型

**⚠️ 重要提示：模型支持状态**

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
| Python | 3.11，本节使用的 PyTorch 和 Triton wheel 均为 `cp311` |
| PyTorch | `2.15.0+rocm10.2.0.gfx906` 自编版，配套 TorchVision `0.29.2` 和 TorchAudio `2.11.1` 的同栈自编版 |
| Triton | AMD Triton `3.9.0+git0a6e13e6.rocm10.2.0` |
| AMD SMI | `27.2.0` |
| RCCL | `2.32.3`，使用 ROCm 10.2 工具链编译 `gfx906` 设备内核 |

使用当前代码构建的 vLLM 无法保证在旧版 ROCm、PyTorch 或 Triton 环境中运行。旧版系统要求和安装方式请查阅 [ROCm 7.2.4 历史 README](https://github.com/ttdxq/gfx906-vllm/blob/rocm7.2.4/README.md)。

## 安装方式

在已克隆的仓库目录运行下面一条命令。请先装好 [uv](https://docs.astral.sh/uv/getting-started/installation/)、ROCm 10.2 开发组件和系统编译工具（Ubuntu 上为 `build-essential git pkg-config`），并准备四个 wheel 和 RCCL 归档。预构建包发布后可在 [GitHub Releases](https://github.com/ttdxq/gfx906-vllm/releases) 下载。

```bash
bash tools/install-gfx906.sh
```

ROCm 路径直接回车采用 `/opt/rocm/core-10.2`。按提示输入四个 wheel 所在的目录，可以放在任意位置。RCCL 归档放在同一目录时会自动找到，也可以在提示时输入归档路径。如果标准位置缺少 gfx906 Tensile 文件，脚本会询问它们所在的目录。

安装完成后，在仓库目录使用 `./.venv/bin/vllm-gfx906` 启动。新终端可以直接用这个入口，库路径会自动加载。

<details>
<summary>高级安装：手动构建与自定义依赖</summary>

即使只用单卡，本文使用的自编 PyTorch 也需要加载兼容的 RCCL。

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

uv pip install -r requirements/rocm.txt "$ASSET_DIR"/*.whl \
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

### 启动服务

使用高级安装的用户，在已配置的终端中将示例里的 `./.venv/bin/vllm-gfx906` 换成 `vllm`。

```bash
# 文本模型或仅使用文本功能时，可以显式禁用多模态输入
./.venv/bin/vllm-gfx906 serve Qwen/Qwen3.5-0.8B \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --reasoning-parser qwen3_5 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}'

# 指定 GPU 内存使用率
./.venv/bin/vllm-gfx906 serve Qwen/Qwen3.5-0.8B \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --reasoning-parser qwen3_5
```

### 双卡张量并行（TP=2）

双卡复用安装时配置的 RCCL。在服务命令前加 `HIP_VISIBLE_DEVICES=0,1`，并将 `--tensor-parallel-size` 设为 ````。使用其他两张卡时修改设备编号。

### Qwen3.5系列 多模态 GGUF支持

主模型和对应 `mmproj` 应放在同一目录，并保持可识别的配对命名。

为约束启动 profiling 使用的 dummy 图片尺寸，建议设置与业务图片上限相符的 `width` 和 `height`：

```bash
--limit-mm-per-prompt '{"image":{"count":1,"width":512,"height":512},"video":0}'
```

`width` 和 `height` 用于约束启动 profiling 的 dummy 图片尺寸，并不是运行时图片的硬限制。部署时应使用与实际最大图片尺寸匹配的 profiling 配置。

### 测试 API

```bash
# 检查模型可用性
curl http://localhost:8000/v1/models

# 发送对话请求
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-0.8B",
    "messages": [{"role": "user", "content": "你好！请介绍一下你自己"}],
    "max_tokens": 100
  }'
```

### Python 客户端示例

```python
from openai import OpenAI

# 初始化客户端
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="token-not-required"
)

# 发送对话请求
response = client.chat.completions.create(
    model="Qwen/Qwen3.5-0.8B",
    messages=[
        {"role": "user", "content": "写一首关于编程的俳句"}
    ],
    max_tokens=100
)

print(response.choices[0].message.content)
```

## 核心修改

### 1. ROCm GEMM 优化
- **问题**: gfx906 上不同 batch、矩阵形状和 dtype 对 ROCm GEMM 路径的兼容性与性能差异较大
- **解决方案**: 按输入形状选择实现；符合条件的单 token FP16 路径使用 `LLMM1`，部分非 gfx9 小 batch 使用 Triton，其余 gfx906 路径使用 PyTorch/ROCm GEMM fallback
- **修改文件**: `vllm/model_executor/layers/utils.py`

### 2. CacheConfig 兼容性
- 修复混合模型的 `mamba_cache_mode` 属性问题
- 更新 Qwen3.5 模型加载逻辑

### 3. 平台检测
- 改进 gfx906 的 ROCm 平台检测
- 优化注意力后端选择机制

## 量化支持

基于原项目测试结果：
- ⚠️ **GPTQ** - 部分模型可用，但 kernel、张量形状和 MoE 组合仍可能存在兼容性或性能问题
- ⚠️ **AWQ** - 部分 dense 模型可用；gfx906 稠密线性层通过混合精度内核选择使用 W4A16 HIP 内核，部分模型仍可能输出异常或启动失败
- ⚠️ **W4A16 INT** - 部分模型不可用（通过 llm-compressor）
- ⚠️ **MoE 量化模型** - 速度显著较慢，不推荐
- ⚠️ **非量化模型** - 略慢，但可用

gfx906 上的 AWQ 稠密线性层先转换为共享的打包权重格式，再由混合精度内核选择使用 gfx906 W4A16 HIP 内核；该路径不要求 Marlin 硬件支持。

详细信息请参阅 [Issue #29](https://github.com/nlzy/vllm-gfx906/issues/29)。

## 已知限制

1. **首次推理较慢** - Triton 内核首次运行时需要编译
2. **内存占用较大** - KV cache 预分配会占用大量 GPU 内存
3. **实验性质** - 使用风险自负
4. **MoE + GPTQ 量化兼容性** - Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 等大型 MoE + GPTQ Int4 量化模型存在已知问题：
   - Triton kernel 在处理特定分块大小时会出现内存访问错误
   - aiter 后端在复杂 MoE 路由场景下不稳定
   - 建议使用非量化 MoE 模型或较小的 MoE + GPTQ 模型

## 性能优化建议

1. **减小 `max-model-len`** - 对于小模型可以节省内存
2. **使用 `--gpu-memory-utilization`** - 显式管理内存使用
3. **保持默认 eager decode** - Qwen3.5/Qwen3.8 GGUF 的 CUDA/HIP Graph 路径仅用于排障和实验验证
4. **限制多模态 profiling 尺寸** - 通过 `--limit-mm-per-prompt` 设置与业务相符的图片数量和最大测试尺寸
5. **重启前确认进程归属** - 使用 `rocm-smi` 和 `ps` 检查占用，避免终止其他 GPU 工作线的进程

## 故障排除

### 服务在首次请求时挂起
这是正常现象 - Triton 正在编译内核。请等待 1-2 分钟。

### GPU 内存错误
- 使用 `rocm-smi` 检查目标 GPU 的显存占用和进程归属
- 降低 `--max-model-len`、`--max-num-batched-tokens` 或 KV cache 大小
- 多模态模型应通过 `--limit-mm-per-prompt` 降低 profiling 图片尺寸
- 如果 OOM 发生在启动阶段的视觉 profiling，可临时使用 `--skip-mm-profiling` 判断是否为 profiling 峰值导致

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
