# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF utility functions."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import gguf
import regex as re
from gguf.constants import Keys, VisionProjectorType
from transformers import (
    Gemma3Config,
    Gemma4VisionConfig,
    PreTrainedConfig,
    Qwen4ExpVisionConfig,
    SiglipVisionConfig,
    TokenizersBackend,
)

try:  # transformers >= 5.20 moved the GGUF converters to a package
    from transformers.integrations.gguf import convert_gguf_tokenizer
except ImportError:
    from transformers.integrations.ggml import convert_gguf_tokenizer
from transformers.modeling_gguf_pytorch_utils import (
    GGUF_TO_TRANSFORMERS_MAPPING,
    _gguf_parse_value,
)

from vllm.logger import init_logger

from .repo_utils import list_filtered_repo_files
from .utils import check_gguf_file

logger = init_logger(__name__)


class GGUFQ2_0UnsupportedError(ValueError):
    """The installed gguf package cannot read Q2_0 tensor metadata."""


_metadata_readers: ContextVar[dict[Path, gguf.GGUFReader] | None] = ContextVar(
    "gguf_metadata_readers", default=None
)


@contextmanager
def reuse_gguf_metadata() -> Iterator[None]:
    """Reuse read-only shard mappings for one config or weight load."""
    if _metadata_readers.get() is not None:
        yield
        return
    token = _metadata_readers.set({})
    try:
        yield
    finally:
        _metadata_readers.reset(token)


def read_gguf(path: str | Path, mode: Literal["r", "r+", "c"] = "r") -> gguf.GGUFReader:
    readers = _metadata_readers.get() if mode == "r" else None
    if readers is not None:
        key = Path(path).resolve()
        if key in readers:
            return readers[key]
    try:
        reader = gguf.GGUFReader(path, mode=mode)
    except ValueError as exc:
        if not hasattr(gguf.GGMLQuantizationType, "Q2_0") and str(exc) in (
            "42 is not a valid GGMLQuantizationType",
            "np.uint32(42) is not a valid GGMLQuantizationType",
        ):
            raise GGUFQ2_0UnsupportedError(
                f"{path} contains Q2_0 (GGML type 42). Install a gguf-py build "
                "that supports Q2_0. See the GGUF installation guide."
            ) from exc
        raise
    if readers is not None:
        readers[key] = reader
    return reader


def _gguf_special_token_kwargs(
    tokens: list[str], tokenizer_dict: dict, additional_kwargs: dict
) -> dict:
    """Special-token kwargs for TokenizersBackend from the GGUF ids.

    transformers >= 5.20 returns no additional kwargs from the GGUF
    converter, so the bos/eos/pad/unk strings are taken from the ids the
    file itself declares (setdefault: older converters may already have
    provided them).
    """
    for id_key, token_key in (
        ("bos_token_id", "bos_token"),
        ("eos_token_id", "eos_token"),
        ("pad_token_id", "pad_token"),
        ("unk_token_id", "unk_token"),
    ):
        token_id = tokenizer_dict.get(id_key)
        if token_id is not None:
            additional_kwargs.setdefault(token_key, tokens[token_id])
    return additional_kwargs


_GGUF_SHARD_SUFFIX_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def get_gguf_shard_files(path: str | Path) -> list[str]:
    """Return every file of a GGUF split, ordered by shard number.

    Plain (non-split) GGUF files yield themselves.  Split files follow the
    `<name>-NNNNN-of-NNNNN.gguf` convention; tensor data is striped
    across shards while only the first shard carries the full KV metadata.
    """
    model_path = Path(path)
    match = _GGUF_SHARD_SUFFIX_RE.search(model_path.name)
    if match is None:
        return [str(model_path)]
    shard_glob = _GGUF_SHARD_SUFFIX_RE.sub("-*-of-*.gguf", model_path.name)
    siblings = [
        f
        for f in model_path.parent.glob(shard_glob)
        if _GGUF_SHARD_SUFFIX_RE.search(f.name)
    ]
    siblings.sort(key=lambda f: int(_GGUF_SHARD_SUFFIX_RE.search(f.name).group(1)))
    if not siblings or str(model_path) not in {str(f) for f in siblings}:
        return [str(model_path)]
    return [str(f) for f in siblings]


def _gguf_model_family(path: Path) -> str:
    tokens = re.split(r"[-_.]+", path.stem.lower())
    if tokens and tokens[0] == "mmproj":
        tokens = tokens[1:]

    family_tokens = []
    for idx, token in enumerate(tokens):
        if token == "mmproj":
            break
        if token == "ud" and idx + 1 < len(tokens):
            next_token = tokens[idx + 1]
            if re.fullmatch(r"(?:i?q|tq)\d+", next_token):
                break
        if re.fullmatch(r"(?:i?q|tq)\d+|(?:bf|f|fp)\d+", token):
            break
        family_tokens.append(token)
    return "-".join(family_tokens)


def detect_gguf_multimodal(model: str) -> Path | None:
    """Check if GGUF model has multimodal projector file.

    Args:
        model: Model path string

    Returns:
        Path to mmproj file if found, None otherwise

    """
    if not model.endswith(".gguf"):
        return None

    try:
        model_path = Path(model)
        if not model_path.is_file():
            return None

        model_dir = model_path.parent
        mmproj_files = sorted(
            path for path in model_dir.glob("*.gguf") if "mmproj" in path.stem.lower()
        )
        model_family = _gguf_model_family(model_path)
        if model_family.startswith("mtp-"):
            return None
        for mmproj_file in mmproj_files:
            if _gguf_model_family(mmproj_file) == model_family:
                return mmproj_file

        model_families = {
            _gguf_model_family(path)
            for path in model_dir.glob("*.gguf")
            if "mmproj" not in path.stem.lower()
        }
        model_families.discard(f"mtp-{model_family}")
        if len(mmproj_files) == 1 and model_family and model_families == {model_family}:
            return mmproj_files[0]
        return None
    except Exception:
        return None


def extract_vision_config_from_gguf(mmproj_path: str) -> "SiglipVisionConfig | None":
    """Extract vision config parameters from mmproj.gguf metadata.

    Reads vision encoder configuration from GGUF metadata fields using
    standardized GGUF constants. Automatically detects the projector type
    (e.g., gemma3, llama4) and applies model-specific parameters accordingly.

    The function extracts standard CLIP vision parameters from GGUF metadata
    and applies projector-type-specific customizations. For unknown projector
    types, it uses safe defaults from SiglipVisionConfig.

    Args:
        mmproj_path: Path to mmproj.gguf file (str or Path)

    Returns:
        SiglipVisionConfig if extraction succeeds, None if any required
        field is missing from the GGUF metadata

    Raises:
        Exception: Exceptions from GGUF reading (file not found, corrupted
            file, etc.) propagate directly from gguf.GGUFReader

    """
    reader = read_gguf(str(mmproj_path))

    # Detect projector type to apply model-specific parameters
    projector_type = None
    projector_type_field = reader.get_field(Keys.Clip.PROJECTOR_TYPE)
    if projector_type_field:
        try:
            projector_type = bytes(projector_type_field.parts[-1]).decode("utf-8")
        except (AttributeError, UnicodeDecodeError) as e:
            logger.warning("Failed to decode projector type from GGUF: %s", e)

    # Map GGUF field constants to SiglipVisionConfig parameters.
    # Uses official GGUF constants from gguf-py for standardization.
    # Format: {gguf_constant: (param_name, dtype)}
    VISION_CONFIG_FIELDS = {
        Keys.ClipVision.EMBEDDING_LENGTH: ("hidden_size", int),
        Keys.ClipVision.FEED_FORWARD_LENGTH: ("intermediate_size", int),
        Keys.ClipVision.BLOCK_COUNT: ("num_hidden_layers", int),
        Keys.ClipVision.Attention.HEAD_COUNT: ("num_attention_heads", int),
        Keys.ClipVision.IMAGE_SIZE: ("image_size", int),
        Keys.ClipVision.PATCH_SIZE: ("patch_size", int),
        Keys.ClipVision.Attention.LAYERNORM_EPS: ("layer_norm_eps", float),
    }

    # Extract and validate all required fields
    config_params = {}
    for gguf_key, (param_name, dtype) in VISION_CONFIG_FIELDS.items():
        field = reader.get_field(gguf_key)
        if field is None:
            logger.warning(
                "Missing required vision config field '%s' in mmproj.gguf",
                gguf_key,
            )
            return None
        # Extract scalar value from GGUF field and convert to target type
        config_params[param_name] = dtype(field.parts[-1].item())

    # Apply model-specific parameters based on projector type
    if projector_type == VisionProjectorType.GEMMA3:
        # Gemma3 doesn't use the vision pooling head (multihead attention)
        # This is a vLLM-specific parameter used in SiglipVisionTransformer
        config_params["vision_use_head"] = False
        logger.info("Detected Gemma3 projector, disabling vision pooling head")
    # Add other projector-type-specific customizations here as needed
    # elif projector_type == VisionProjectorType.LLAMA4:
    #     config_params["vision_use_head"] = ...

    # Create config with extracted parameters
    # Note: num_channels and attention_dropout use SiglipVisionConfig defaults
    # (3 and 0.0 respectively) which are correct for all models
    config = SiglipVisionConfig(**config_params)
    config.projector_type = projector_type
    projection_dim = _read_gguf_scalar(reader, "clip.vision.projection_dim")
    if projection_dim is not None:
        config.projection_dim = int(projection_dim)
    spatial_merge_size = _read_gguf_scalar(reader, "clip.vision.spatial_merge_size")
    if spatial_merge_size is not None:
        config.spatial_merge_size = int(spatial_merge_size)

    if projector_type:
        logger.info(
            "Extracted vision config from mmproj.gguf (projector_type: %s)",
            projector_type,
        )
    else:
        logger.info("Extracted vision config from mmproj.gguf metadata")

    return config


def extract_gemma4_vision_config_from_gguf(
    mmproj_path: str,
) -> "Gemma4VisionConfig | None":
    """Extract the Gemma4 vision tower config from a `gemma4v` projector."""
    reader = read_gguf(str(mmproj_path))
    projector_type = _read_gguf_scalar(reader, "clip.vision.projector_type")
    if projector_type != "gemma4v":
        return None

    def scalar(key: str) -> object | None:
        return _read_gguf_scalar(reader, f"clip.vision.{key}")

    hidden_size = int(scalar("embedding_length"))
    num_heads = int(scalar("attention.head_count"))
    position_tensor = next(
        (
            tensor
            for tensor in reader.tensors
            if tensor.name == "v.position_embd.weight"
        ),
        None,
    )
    if position_tensor is None:
        return None
    config = Gemma4VisionConfig(
        hidden_size=hidden_size,
        intermediate_size=int(scalar("feed_forward_length")),
        num_hidden_layers=int(scalar("block_count")),
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=hidden_size // num_heads,
        rms_norm_eps=float(scalar("attention.layer_norm_epsilon")),
        patch_size=int(scalar("patch_size")),
        position_embedding_size=int(position_tensor.shape[1]),
        pooling_kernel_size=3,
        # The projector carries the learned standardization constants; without
        # this flag the tower never registers std_bias/std_scale and the
        # post-pooler rescaling is skipped.
        standardize=any(t.name == "v.std_bias" for t in reader.tensors),
    )
    config.default_output_length = 280
    config.projector_dim = int(_read_gguf_scalar(reader, "clip.vision.projection_dim"))
    return config


def _read_gguf_scalar(
    reader: gguf.GGUFReader,
    key: str,
    default: object | None = None,
) -> Any:
    field = reader.get_field(key)
    if field is None:
        return default

    value = field.contents()
    if isinstance(value, list):
        if len(value) == 1:
            return value[0]
        return value
    return value


def _gguf_vocab_size(reader: gguf.GGUFReader) -> int:
    field = reader.get_field("tokenizer.ggml.tokens")
    return len(field.data) if field is not None else 0


def qwen35_gguf_config_dict(model: str) -> dict | None:
    """Build a Qwen3.5 config dict from qwen35/qwen35moe GGUF metadata."""
    try:
        reader = read_gguf(str(model))
    except GGUFQ2_0UnsupportedError:
        raise
    except Exception:
        return None

    arch = _read_gguf_scalar(reader, "general.architecture")
    if arch not in ("qwen35", "qwen35moe"):
        return None
    prefix = str(arch)
    is_moe = arch == "qwen35moe"

    vocab_size = _gguf_vocab_size(reader)
    linear_key_head_dim = int(
        _read_gguf_scalar(reader, f"{prefix}.ssm.state_size", 128)
    )
    linear_value_head_dim = int(
        _read_gguf_scalar(reader, f"{prefix}.ssm.state_size", 128)
    )
    linear_num_key_heads = int(_read_gguf_scalar(reader, f"{prefix}.ssm.group_count"))
    qkv_tensor = next(
        (tensor for tensor in reader.tensors if tensor.name == "blk.0.attn_qkv.weight"),
        None,
    )
    if qkv_tensor is None:
        return None
    qkv_dim = int(qkv_tensor.shape[1])
    linear_num_value_heads = int(
        (qkv_dim - 2 * linear_num_key_heads * linear_key_head_dim)
        // linear_value_head_dim
    )
    num_nextn_predict_layers = int(
        _read_gguf_scalar(reader, f"{prefix}.nextn_predict_layers", 0)
    )
    num_hidden_layers = int(_read_gguf_scalar(reader, f"{prefix}.block_count"))
    # GGUF block_count includes the optional MTP/nextn blocks for both dense
    # and MoE Qwen3.5 models.  They are not part of the causal LM backbone.
    num_hidden_layers -= num_nextn_predict_layers
    tensor_names = {tensor.name for tensor in reader.tensors}
    layer_types = [
        (
            "linear_attention"
            if f"blk.{idx}.attn_qkv.weight" in tensor_names
            else "full_attention"
        )
        for idx in range(num_hidden_layers)
    ]

    text_config = {
        "model_type": "qwen3_5_moe_text" if is_moe else "qwen3_5_text",
        "vocab_size": vocab_size,
        "hidden_size": int(_read_gguf_scalar(reader, f"{prefix}.embedding_length")),
        "hidden_act": "silu",
        "intermediate_size": int(
            _read_gguf_scalar(reader, f"{prefix}.feed_forward_length", 0)
        ),
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": int(
            _read_gguf_scalar(reader, f"{prefix}.attention.head_count")
        ),
        "num_key_value_heads": int(
            _read_gguf_scalar(reader, f"{prefix}.attention.head_count_kv")
        ),
        "max_position_embeddings": int(
            _read_gguf_scalar(reader, f"{prefix}.context_length")
        ),
        "rms_norm_eps": float(
            _read_gguf_scalar(reader, f"{prefix}.attention.layer_norm_rms_epsilon")
        ),
        "head_dim": int(_read_gguf_scalar(reader, f"{prefix}.attention.key_length")),
        "linear_key_head_dim": linear_key_head_dim,
        "linear_value_head_dim": linear_value_head_dim,
        "linear_conv_kernel_dim": int(
            _read_gguf_scalar(reader, f"{prefix}.ssm.conv_kernel", 4)
        ),
        "linear_num_key_heads": linear_num_key_heads,
        "linear_num_value_heads": linear_num_value_heads,
        "full_attention_interval": int(
            _read_gguf_scalar(reader, f"{prefix}.full_attention_interval", 4)
        ),
        "layer_types": layer_types,
        "num_nextn_predict_layers": num_nextn_predict_layers,
        "mtp_num_hidden_layers": num_nextn_predict_layers,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": float(_read_gguf_scalar(reader, f"{prefix}.rope.freq_base")),
            "mrope_section": _read_gguf_scalar(
                reader, f"{prefix}.rope.dimension_sections", None
            ),
            "mrope_interleaved": True,
        },
        "bos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.bos_token_id"),
        "eos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.eos_token_id"),
        "pad_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.padding_token_id"),
        "tie_word_embeddings": not any(
            tensor.name == "output.weight" for tensor in reader.tensors
        ),
    }
    if is_moe:
        text_config.update(
            {
                "moe_intermediate_size": int(
                    _read_gguf_scalar(reader, f"{prefix}.expert_feed_forward_length")
                ),
                "shared_expert_intermediate_size": int(
                    _read_gguf_scalar(
                        reader, f"{prefix}.expert_shared_feed_forward_length", 0
                    )
                ),
                "num_experts_per_tok": int(
                    _read_gguf_scalar(reader, f"{prefix}.expert_used_count")
                ),
                "num_experts": int(_read_gguf_scalar(reader, f"{prefix}.expert_count")),
                "num_nextn_predict_layers": int(num_nextn_predict_layers),
                "mtp_num_hidden_layers": int(num_nextn_predict_layers),
                "norm_topk_prob": True,
            }
        )

    config_dict = {
        "architectures": [
            "Qwen3_5MoeForConditionalGeneration" if is_moe else "Qwen3_5ForCausalLM"
        ],
        "model_type": "qwen3_5_moe" if is_moe else "qwen3_5",
        "text_config": text_config,
    }
    if is_moe:
        config_dict.update(
            {
                key: value
                for key, value in text_config.items()
                if key
                in {
                    "hidden_size",
                    "hidden_act",
                    "moe_intermediate_size",
                    "shared_expert_intermediate_size",
                    "num_experts_per_tok",
                    "num_experts",
                    "norm_topk_prob",
                    "rms_norm_eps",
                }
            }
        )
    logger.info("Built Qwen3.5 config from %s GGUF metadata: %s", arch, model)
    return config_dict


def qwen4exp_gguf_config_dict(model: str) -> dict | None:
    """Build a Qwen4Exp config from the complete set of GGUF tensor headers."""
    shards = get_gguf_shard_files(model)
    try:
        reader = read_gguf(shards[0])
    except GGUFQ2_0UnsupportedError:
        raise
    except Exception:
        return None

    arch = _read_gguf_scalar(reader, "general.architecture")
    if arch != "qwen4exp":
        return None
    prefix = "qwen4exp"

    filename = Path(model).name
    split = _GGUF_SHARD_SUFFIX_RE.search(filename)
    if split is not None:
        expected_names = [
            f"{filename[: split.start()]}-{idx:05d}-of-{split[2]}.gguf"
            for idx in range(1, int(split[2]) + 1)
        ]
        if [Path(shard).name for shard in shards] != expected_names:
            raise ValueError(f"Incomplete or inconsistent Qwen4Exp GGUF split: {model}")

    tensors = {tensor.name: tensor for tensor in reader.tensors}
    for shard in shards[1:]:
        for tensor in read_gguf(shard).tensors:
            if tensor.name in tensors:
                raise ValueError(
                    f"Duplicate Qwen4Exp GGUF tensor {tensor.name} in {shard}"
                )
            tensors[tensor.name] = tensor

    vocab_size = _gguf_vocab_size(reader)
    block_count = int(_read_gguf_scalar(reader, f"{prefix}.block_count"))
    mtp_blocks = sorted(
        {
            int(match[1])
            for name in tensors
            if (match := re.match(r"blk\.(\d+)\.nextn\.", name))
        }
    )
    declared_mtp = _read_gguf_scalar(reader, f"{prefix}.nextn_predict_layers")
    mtp_count = len(mtp_blocks)
    if declared_mtp is not None and int(declared_mtp) != mtp_count:
        raise ValueError(
            f"Qwen4Exp GGUF declares {declared_mtp} MTP blocks, found {mtp_blocks}"
        )
    num_hidden_layers = mtp_blocks[0] if mtp_blocks else block_count
    if (
        num_hidden_layers < 1
        or block_count not in (num_hidden_layers, num_hidden_layers + mtp_count)
        or mtp_blocks != list(range(num_hidden_layers, num_hidden_layers + mtp_count))
    ):
        raise ValueError(
            f"Invalid Qwen4Exp GGUF block_count={block_count}, MTP blocks={mtp_blocks}"
        )

    qsa_blocks = set()
    gdn_blocks = set()
    for idx in range(num_hidden_layers + mtp_count):
        if f"blk.{idx}.attn_q.weight" in tensors:
            qsa_blocks.add(idx)
        if any(
            f"blk.{idx}.{name}.weight" in tensors
            for name in ("attn_qkv", "attn_qkv_gate")
        ):
            gdn_blocks.add(idx)
    backbone = set(range(num_hidden_layers))
    draft_only = bool(mtp_blocks) and not backbone.intersection(qsa_blocks | gdn_blocks)
    expected_blocks = mtp_blocks if draft_only else range(num_hidden_layers + mtp_count)
    for idx in expected_blocks:
        if (idx in qsa_blocks) == (idx in gdn_blocks) or (
            idx >= num_hidden_layers and idx in gdn_blocks
        ):
            raise ValueError(
                f"Invalid or unsupported Qwen4Exp GGUF attention at blk.{idx}"
            )

    state_size = int(_read_gguf_scalar(reader, f"{prefix}.ssm.state_size", 128))
    group_count = int(_read_gguf_scalar(reader, f"{prefix}.ssm.group_count"))
    inner_size = int(_read_gguf_scalar(reader, f"{prefix}.ssm.inner_size"))
    linear_num_value_heads = inner_size // state_size
    head_dim = int(_read_gguf_scalar(reader, f"{prefix}.attention.key_length"))
    rope_dim = int(
        _read_gguf_scalar(reader, f"{prefix}.rope.dimension_count", head_dim)
    )
    # QSA validation requires the rotary dim to fit the indexer head; the
    # checkpoint uses partial rope (64 of 256 here).
    partial_rotary_factor = rope_dim / head_dim

    indexer_n_heads = _read_gguf_scalar(
        reader, f"{prefix}.attention.indexer.head_count"
    )
    indexer_head_dim = _read_gguf_scalar(
        reader, f"{prefix}.attention.indexer.key_length"
    )
    indexer_budget = _read_gguf_scalar(reader, f"{prefix}.attention.indexer.top_k")
    if indexer_n_heads is None or indexer_head_dim is None or indexer_budget is None:
        raise RuntimeError(
            f"qwen4exp GGUF {model} lacks indexer metadata required by QSA"
        )
    compress_ratios = _read_gguf_scalar(
        reader, f"{prefix}.attention.compress_ratios", []
    )
    ratios = compress_ratios if isinstance(compress_ratios, list) else [compress_ratios]
    nonzero_ratios = {int(ratio) for ratio in ratios if ratio != 0}
    indexer_compress_ratio = max(nonzero_ratios, default=1)
    if (
        len(nonzero_ratios) > 1
        or indexer_compress_ratio < 1
        or indexer_budget % indexer_compress_ratio != 0
    ):
        raise ValueError(f"Unsupported Qwen4Exp GGUF QSA compression ratios: {ratios}")
    if draft_only:
        # Standalone drafts only use the backbone layout to describe the config.
        if len(ratios) >= num_hidden_layers:
            qsa_blocks.update(idx for idx in backbone if ratios[idx] > 0)
    elif len(ratios) >= num_hidden_layers:
        for idx in range(num_hidden_layers):
            if (idx in qsa_blocks) != (ratios[idx] > 0):
                raise ValueError(
                    f"Qwen4Exp GGUF QSA ratio {ratios[idx]} conflicts with blk.{idx}"
                )
    layer_types = [
        "indexed_attention" if idx in qsa_blocks else "linear_attention"
        for idx in range(num_hidden_layers)
    ]

    ple_layers = _read_gguf_scalar(reader, f"{prefix}.ple.layers", [])
    if isinstance(ple_layers, int):
        ple_layers = [ple_layers]
    ngram_size = int(_read_gguf_scalar(reader, f"{prefix}.ple.ngram_size", 3))
    heads_per_ngram = int(_read_gguf_scalar(reader, f"{prefix}.ple.heads_per_ngram", 8))
    ple_head_dim = int(
        _read_gguf_scalar(reader, f"{prefix}.embedding_length_per_layer_input", 0)
    )
    ple_sizes = _read_gguf_scalar(reader, f"{prefix}.ple.head_vocab_sizes", [])
    ple_offsets = _read_gguf_scalar(reader, f"{prefix}.ple.head_offsets", [])
    ple_multipliers = _read_gguf_scalar(reader, f"{prefix}.ple.layer_multipliers", [])
    ple_sizes = ple_sizes if isinstance(ple_sizes, list) else [ple_sizes]
    ple_offsets = ple_offsets if isinstance(ple_offsets, list) else [ple_offsets]
    if isinstance(ple_multipliers, int):
        ple_multipliers = [ple_multipliers]
    ple_heads = (ngram_size - 1) * heads_per_ngram
    ple_table = tensors.get("per_layer_token_embd.weight")
    if len(ple_layers) > 1:
        raise ValueError("Qwen4Exp GGUF supports a single PLE table")
    if bool(ple_layers) != (ple_table is not None):
        raise ValueError(
            "Qwen4Exp GGUF PLE layers and per_layer_token_embd.weight disagree"
        )
    if any(not 0 <= layer < num_hidden_layers for layer in ple_layers):
        raise ValueError(f"Qwen4Exp GGUF PLE layers are out of range: {ple_layers}")
    if ple_table is not None:
        if (
            len(ple_table.shape) != 2
            or int(ple_table.shape[0]) != ple_head_dim
            or ple_head_dim <= 0
            or ple_heads <= 0
        ):
            raise ValueError(
                f"Invalid Qwen4Exp PLE table shape {tuple(ple_table.shape)}"
            )
        if ple_sizes or ple_offsets:
            if len(ple_sizes) != ple_heads or len(ple_offsets) != ple_heads:
                raise ValueError(f"Qwen4Exp PLE needs {ple_heads} sizes and offsets")
            end = 0
            for offset, size in zip(ple_offsets, ple_sizes, strict=True):
                if size <= 0 or offset < end:
                    raise ValueError("Qwen4Exp PLE head ranges overlap or are empty")
                end = offset + size
            if end > int(ple_table.shape[1]):
                raise ValueError("Qwen4Exp GGUF PLE head ranges exceed the table")
        if ple_multipliers and len(ple_multipliers) != ngram_size:
            raise ValueError(f"Qwen4Exp GGUF PLE needs {ngram_size} multipliers")

    rope_parameters: dict[str, Any] = {
        "rope_type": "default",
        "rope_theta": float(_read_gguf_scalar(reader, f"{prefix}.rope.freq_base")),
        "partial_rotary_factor": partial_rotary_factor,
    }
    rope_sections = _read_gguf_scalar(reader, f"{prefix}.rope.dimension_sections", [])
    if rope_sections:
        sections = rope_sections if isinstance(rope_sections, list) else [rope_sections]
        if any(sections):
            if (
                len(sections) not in (3, 4)
                or any(sections[3:])
                or any(section < 0 for section in sections)
                or sum(sections) * 2 != rope_dim
            ):
                raise ValueError(f"Unsupported Qwen4Exp GGUF RoPE sections: {sections}")
            rope_parameters.update(mrope_section=sections[:3], mrope_interleaved=True)

    text_config: dict[str, Any] = {
        "model_type": "qwen4_exp_text",
        "vocab_size": vocab_size,
        "hidden_size": int(_read_gguf_scalar(reader, f"{prefix}.embedding_length")),
        "hidden_act": "silu",
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": int(
            _read_gguf_scalar(reader, f"{prefix}.attention.head_count")
        ),
        "num_key_value_heads": int(
            _read_gguf_scalar(reader, f"{prefix}.attention.head_count_kv")
        ),
        "head_dim": head_dim,
        "max_position_embeddings": int(
            _read_gguf_scalar(reader, f"{prefix}.context_length")
        ),
        "rms_norm_eps": float(
            _read_gguf_scalar(reader, f"{prefix}.attention.layer_norm_rms_epsilon")
        ),
        "rope_parameters": rope_parameters,
        "layer_types": layer_types,
        "mtp_num_hidden_layers": mtp_count,
        "output_gate_type": "sigmoid",
        "linear_conv_kernel_dim": int(
            _read_gguf_scalar(reader, f"{prefix}.ssm.conv_kernel", 4)
        ),
        "linear_num_key_heads": group_count,
        "linear_key_head_dim": state_size,
        "linear_num_value_heads": linear_num_value_heads,
        "linear_value_head_dim": state_size,
        "num_experts": int(_read_gguf_scalar(reader, f"{prefix}.expert_count")),
        "num_experts_per_tok": int(
            _read_gguf_scalar(reader, f"{prefix}.expert_used_count")
        ),
        "moe_intermediate_size": int(
            _read_gguf_scalar(reader, f"{prefix}.expert_feed_forward_length")
        ),
        "shared_expert_intermediate_size": int(
            _read_gguf_scalar(reader, f"{prefix}.expert_shared_feed_forward_length", 0)
        ),
        "norm_topk_prob": True,
        "hc_count": int(
            _read_gguf_scalar(reader, f"{prefix}.hyper_connection.count", 4)
        ),
        "hc_lowrank": int(
            _read_gguf_scalar(reader, f"{prefix}.hyper_connection.low_rank", 0)
        ),
        "indexer_n_heads": int(indexer_n_heads),
        "indexer_head_dim": int(indexer_head_dim),
        "indexer_kv_heads": 1,
        "indexer_budget": int(indexer_budget),
        "indexer_compress_ratio": indexer_compress_ratio,
        # GGUF layer indices are zero-based, and the exported width is per
        # n-gram head rather than the concatenated projection input.
        "ple_layer_ids": [int(layer) + 1 for layer in ple_layers],
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ple_embed_dim": ple_head_dim * (ngram_size - 1) * heads_per_ngram,
        "ple_layer_multipliers": ple_multipliers,
        "ple_head_offsets": ple_offsets,
        "ple_head_vocab_sizes": ple_sizes,
        "ple_conv_kernel_size": int(
            _read_gguf_scalar(reader, f"{prefix}.ple.conv_kernel", 4)
        ),
        "eos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.eos_token_id"),
        "bos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.bos_token_id"),
        "pad_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.padding_token_id"),
        "tie_word_embeddings": "output.weight" not in tensors,
    }
    if ple_table is not None:
        text_config["ple_gguf_table_rows"] = int(ple_table.shape[1])
        ple_eos = _read_gguf_scalar(reader, f"{prefix}.ple.eos_token_id")
        if ple_eos is not None:
            text_config["ple_eos_token_id"] = int(ple_eos)

    config_dict: dict[str, Any] = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4_exp",
        # Qwen3.8 Flash and Qwen4 share an architecture but use different
        # chat protocols. Preserve the discriminator for both frontends.
        "gguf_tokenizer_pre": _read_gguf_scalar(reader, "tokenizer.ggml.pre"),
        "text_config": text_config,
    }
    image_token = _read_gguf_scalar(reader, f"{prefix}.ple.image_token_id")
    if image_token is not None:
        config_dict["image_token_id"] = int(image_token)
    logger.info("Built Qwen4Exp config from %s GGUF metadata: %s", arch, model)
    return config_dict


def _qwen4exp_gguf_vision_config(mmproj_path: str) -> Qwen4ExpVisionConfig:
    reader = read_gguf(mmproj_path)
    projector = _read_gguf_scalar(reader, "clip.projector_type")
    if projector != "qwen3vl_merger":
        raise ValueError(f"Unsupported Qwen4Exp GGUF projector: {projector!r}")
    fields = {
        "depth": "block_count",
        "hidden_size": "embedding_length",
        "intermediate_size": "feed_forward_length",
        "num_heads": "attention.head_count",
        "patch_size": "patch_size",
        "spatial_merge_size": "spatial_merge_size",
        "out_hidden_size": "projection_dim",
    }
    values = {}
    for name, suffix in fields.items():
        value = _read_gguf_scalar(reader, f"clip.vision.{suffix}")
        if value is None:
            raise ValueError(f"Qwen4Exp mmproj lacks clip.vision.{suffix}")
        values[name] = int(value)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    position = tensors.get("v.position_embd.weight")
    if position is None:
        raise ValueError("Qwen4Exp mmproj lacks position embeddings")
    values["num_position_embeddings"] = int(position.shape[1])
    values["temporal_patch_size"] = 2 if "v.patch_embd.weight.1" in tensors else 1
    config = Qwen4ExpVisionConfig(
        **values,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    deepstack = _read_gguf_scalar(reader, "clip.vision.is_deepstack_layers", [])
    if isinstance(deepstack, bool):
        deepstack = [deepstack]
    config.deepstack_visual_indexes = [
        i for i, enabled in enumerate(deepstack) if enabled
    ]
    return config


def _write_qwen4exp_gguf_processor(model: str, tokenizer_dir: Path) -> None:
    mmproj = detect_gguf_multimodal(model)
    if mmproj is None:
        return
    vision = _qwen4exp_gguf_vision_config(str(mmproj))
    reader = read_gguf(str(mmproj))
    config = {
        "processor_class": "Qwen3VLProcessor",
        "patch_size": vision.patch_size,
        "temporal_patch_size": vision.temporal_patch_size,
        "merge_size": vision.spatial_merge_size,
        "do_resize": True,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "do_normalize": True,
        "do_convert_rgb": True,
    }
    for name in ("image_mean", "image_std"):
        value = _read_gguf_scalar(reader, f"clip.vision.{name}")
        if value is None:
            raise ValueError(f"Qwen4Exp mmproj lacks clip.vision.{name}")
        config[name] = value
    for filename, extra in (
        (
            "preprocessor_config.json",
            {
                "image_processor_type": "Qwen2VLImageProcessor",
                # Use Qwen4's minimum pixel area and retain the Qwen2-VL
                # processor's upper bound for the GGUF image token budget.
                "size": {"shortest_edge": 65_536, "longest_edge": 1_003_520},
            },
        ),
        (
            "video_preprocessor_config.json",
            {"video_processor_type": "Qwen3VLVideoProcessor"},
        ),
    ):
        path = tokenizer_dir / filename
        data = json.dumps(config | extra, indent=2) + "\n"
        if not path.is_file() or path.read_text() != data:
            path.write_text(data, encoding="utf-8")


def gemma4_gguf_config_dict(model: str) -> dict | None:
    """Build a Gemma4 config from the model GGUF metadata."""
    try:
        reader = read_gguf(str(model))
    except GGUFQ2_0UnsupportedError:
        raise
    except Exception:
        return None

    if _read_gguf_scalar(reader, "general.architecture") != "gemma4":
        return None

    def scalar(key: str, default: object | None = None) -> object | None:
        return _read_gguf_scalar(reader, f"gemma4.{key}", default)

    block_count = int(scalar("block_count"))
    head_dim_swa = int(scalar("attention.key_length_swa"))
    head_dim_full = int(scalar("attention.key_length"))
    # Derive the per-layer attention layout from the checkpoint tensors:
    # Gemma4 interleaves SWA layers (head_dim 256, separate V weights) with
    # full-attention layers (head_dim 512, V tied to K).  The
    # head_count_kv / sliding_window_pattern metadata does not describe this
    # per layer reliably, so the attn_q_norm shape and the attn_k output
    # width are the ground truth.
    tensor_shapes = {
        tensor.name: tuple(int(dim) for dim in tensor.shape)
        for tensor in reader.tensors
    }
    layer_types: list[str] = []
    kv_heads_swa: int | None = None
    kv_heads_full: int | None = None
    for idx in range(block_count):
        norm_shape = tensor_shapes.get(f"blk.{idx}.attn_q_norm.weight")
        k_shape = tensor_shapes.get(f"blk.{idx}.attn_k.weight")
        if norm_shape is None or k_shape is None:
            return None
        if norm_shape[0] == head_dim_full:
            layer_types.append("full_attention")
            if kv_heads_full is None:
                kv_heads_full = k_shape[1] // head_dim_full
        else:
            layer_types.append("sliding_attention")
            if kv_heads_swa is None:
                kv_heads_swa = k_shape[1] // head_dim_swa
    if kv_heads_swa is None or kv_heads_full is None:
        return None
    vocab_size = _gguf_vocab_size(reader)
    text_config = {
        "model_type": "gemma4_text",
        "architectures": ["Gemma4ForCausalLM"],
        "vocab_size": vocab_size,
        "hidden_size": int(scalar("embedding_length")),
        "intermediate_size": int(scalar("feed_forward_length")),
        "num_hidden_layers": block_count,
        "num_attention_heads": int(scalar("attention.head_count")),
        "num_key_value_heads": kv_heads_swa,
        "num_global_key_value_heads": kv_heads_full,
        "global_head_dim": int(scalar("attention.key_length")),
        "head_dim": int(scalar("attention.key_length_swa")),
        "max_position_embeddings": int(scalar("context_length")),
        "rms_norm_eps": float(scalar("attention.layer_norm_rms_epsilon")),
        "sliding_window": int(scalar("attention.sliding_window")),
        "layer_types": layer_types,
        # Gemma4 image soft tokens attend bidirectionally within each
        # image block on sliding-attention layers; without this the
        # vision embeddings integrate as plain causal tokens.
        "use_bidirectional_attention": "vision",
        "attention_k_eq_v": True,
        "vocab_size_per_layer_input": 0,
        "hidden_size_per_layer_input": 0,
        "final_logit_softcapping": float(scalar("final_logit_softcapping")),
        "num_experts": int(scalar("expert_count")),
        "top_k_experts": int(scalar("expert_used_count")),
        "moe_intermediate_size": int(scalar("expert_feed_forward_length")),
        "num_kv_shared_layers": int(scalar("attention.shared_kv_layers", 0)),
        "rope_parameters": {
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": float(scalar("rope.freq_base_swa")),
            },
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": float(scalar("rope.freq_base")),
            },
        },
        "bos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.bos_token_id"),
        "eos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.eos_token_id"),
        "pad_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.padding_token_id"),
        "tie_word_embeddings": not any(
            tensor.name == "output.weight" for tensor in reader.tensors
        ),
    }
    return {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": text_config,
        "tie_word_embeddings": text_config["tie_word_embeddings"],
    }


def gemma4_mtp_gguf_config_dict(model: str) -> dict | None:
    """Build the Gemma4 assistant config from an MTP GGUF."""
    try:
        reader = read_gguf(str(model))
    except GGUFQ2_0UnsupportedError:
        raise
    except Exception:
        return None

    if _read_gguf_scalar(reader, "general.architecture") != "gemma4-assistant":
        return None

    def scalar(key: str, default: object | None = None) -> object | None:
        return _read_gguf_scalar(reader, f"gemma4-assistant.{key}", default)

    block_count = int(scalar("block_count"))
    kv_heads = [int(value) for value in scalar("attention.head_count_kv")]
    sliding_pattern = [
        bool(value) for value in scalar("attention.sliding_window_pattern")
    ]
    if len(kv_heads) != block_count or len(sliding_pattern) != block_count:
        return None
    layer_types = [
        "sliding_attention" if is_sliding else "full_attention"
        for is_sliding in sliding_pattern
    ]
    global_kv_heads = next(
        (
            heads
            for heads, is_sliding in zip(kv_heads, sliding_pattern)
            if not is_sliding
        ),
        kv_heads[0],
    )
    vocab_size = _gguf_vocab_size(reader)
    text_config = {
        "model_type": "gemma4_text",
        "architectures": ["Gemma4MTPModel"],
        "vocab_size": vocab_size,
        "hidden_size": int(scalar("embedding_length")),
        "intermediate_size": int(scalar("feed_forward_length")),
        "num_hidden_layers": block_count,
        "num_attention_heads": int(scalar("attention.head_count")),
        "num_key_value_heads": kv_heads[0],
        "num_global_key_value_heads": global_kv_heads,
        "global_head_dim": int(scalar("attention.key_length")),
        "head_dim": int(scalar("attention.key_length_swa")),
        "max_position_embeddings": int(scalar("context_length")),
        "rms_norm_eps": float(scalar("attention.layer_norm_rms_epsilon")),
        "sliding_window": int(scalar("attention.sliding_window")),
        "layer_types": layer_types,
        "attention_k_eq_v": True,
        "vocab_size_per_layer_input": 0,
        "hidden_size_per_layer_input": 0,
        "rope_parameters": {
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": float(scalar("rope.freq_base_swa")),
            },
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": float(scalar("rope.freq_base")),
            },
        },
        "bos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.bos_token_id"),
        "eos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.eos_token_id"),
        "pad_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.padding_token_id"),
        "tie_word_embeddings": True,
    }
    return {
        "model_type": "gemma4_assistant",
        "architectures": ["Gemma4MTPModel"],
        "text_config": text_config,
        "backbone_hidden_size": int(scalar("embedding_length_out")),
        "tie_word_embeddings": True,
    }


def _strip_gemma4_template_bos(chat_template: str | None) -> str | None:
    """Drop the template's own leading BOS emission for Gemma4 GGUF models.

    Gemma needs a single `<bos>` at the start of every sequence. GGUF chat
    templates emit it themselves (`{{- bos_token -}}`), so a tokenizer that
    also prepends BOS would produce `[2, 2, ...]`. We instead remove the
    template's emission and let the tokenizer's post-processor add exactly
    one BOS for both chat and raw-completion prompts.
    """
    if not chat_template:
        return chat_template
    stripped, n = re.subn(r"\{\{-?\s*bos_token\s*-?\}\}", "", chat_template, count=1)
    return stripped if n else chat_template


def gemma4_gguf_tokenizer_path(model: str) -> str | None:
    """Materialize a Transformers tokenizer from Gemma4 GGUF metadata."""
    try:
        model_path = Path(model)
        reader = read_gguf(str(model_path))
    except GGUFQ2_0UnsupportedError:
        raise
    except Exception:
        return None

    if _read_gguf_scalar(reader, "general.architecture") != "gemma4":
        return None
    tokenizer_dict = {
        key: _read_gguf_scalar(reader, f"tokenizer.ggml.{key}", [])
        for key in ("tokens", "merges", "scores", "token_type")
    }
    tokens = tokenizer_dict["tokens"]
    if not tokens:
        return None
    special_ids = {
        "bos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.bos_token_id"),
        "eos_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.eos_token_id"),
        "pad_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.padding_token_id"),
        "unk_token_id": _read_gguf_scalar(reader, "tokenizer.ggml.unknown_token_id"),
    }
    tokenizer_config = {
        **special_ids,
        # Passing only the numeric ids leaves special_tokens_map empty and
        # encode() without usable special tokens; register the strings too.
        **{
            key.removesuffix("_id"): tokens[token_id]
            for key, token_id in special_ids.items()
            if token_id is not None and 0 <= token_id < len(tokens)
        },
        # Gemma4Processor reads these off the tokenizer; the ids are the
        # Gemma4TextConfig defaults (boi 255999, eoi 258882, image 258880).
        # The audio ones matter even for image-only models: the processor's
        # validate_inputs treats a missing boa/eoa token as a hard error.
        **{
            name: tokens[token_id]
            for name, token_id in (
                ("boi_token", 255_999),
                ("eoi_token", 258_882),
                ("image_token", 258_880),
                ("boa_token", 256_000),
                ("eoa_token", 258_883),
                ("audio_token", 258_881),
                ("video_token", 258_884),
            )
            if 0 <= token_id < len(tokens)
        },
        "chat_template": _strip_gemma4_template_bos(
            _read_gguf_scalar(reader, "tokenizer.chat_template")
        ),
        "fix_mistral_regex": False,
    }
    stat = model_path.stat()
    digest = hashlib.sha256(
        f"{model_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()
    ).hexdigest()[:16]
    tokenizer_dir = Path.home() / ".cache" / "vllm" / "gemma4_gguf_tokenizers" / digest
    marker = tokenizer_dir / ".vllm_gguf_metadata_tokenizer"
    if (
        (tokenizer_dir / "tokenizer.json").is_file()
        and marker.is_file()
        and marker.read_text() == "gemma4-gguf-tokenizer-v6\n"
    ):
        return str(tokenizer_dir)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_object, additional_kwargs = convert_gguf_tokenizer(
        "gemma4_text", tokenizer_dict
    )
    fast_tokenizer = TokenizersBackend(
        tokenizer_object=tokenizer_object,
        **additional_kwargs,
        **tokenizer_config,
    )
    bos_id = special_ids["bos_token_id"]
    if bos_id is not None and 0 <= bos_id < len(tokens):
        # The GGUF converter ships no post-processor, so encode() would
        # never prepend <bos>. Gemma models degenerate without it.
        from tokenizers.processors import TemplateProcessing

        bos_str = tokens[bos_id]
        fast_tokenizer._tokenizer.post_processor = TemplateProcessing(
            single=f"{bos_str} $A",
            pair=f"{bos_str} $A $B",
            special_tokens=[(bos_str, bos_id)],
        )
    fast_tokenizer.save_pretrained(tokenizer_dir)
    (tokenizer_dir / "config.json").write_text(
        '{"architectures":["Gemma4ForCausalLM"],"model_type":"gemma4_text"}\n'
    )
    marker.write_text("gemma4-gguf-tokenizer-v6\n")
    return str(tokenizer_dir)


def _gguf_tokenizer_config(
    reader: gguf.GGUFReader,
    archs: tuple[str, ...],
) -> tuple[dict, dict] | None:
    if _read_gguf_scalar(reader, "general.architecture") not in archs:
        return None

    parsed = {k: {} for k in GGUF_TO_TRANSFORMERS_MAPPING}
    for gguf_key, field in reader.fields.items():
        split = gguf_key.split(".")
        prefix = split[0]
        config_key = ".".join(split[1:])
        value = [
            _gguf_parse_value(field.parts[data_index], field.types)
            for data_index in field.data
        ]
        if len(value) == 1:
            value = value[0]

        for parameter, parameter_renames in GGUF_TO_TRANSFORMERS_MAPPING.items():
            if prefix in parameter_renames and config_key in parameter_renames[prefix]:
                renamed_config_key = parameter_renames[prefix][config_key]
                if renamed_config_key not in (-1, None):
                    parsed[parameter][renamed_config_key] = value

    tokenizer_dict = parsed["tokenizer"]
    tokenizer_config = parsed["tokenizer_config"]
    tokens = tokenizer_dict.get("tokens")
    if not tokens:
        return None

    for id_key, token_key in (
        ("bos_token_id", "bos_token"),
        ("eos_token_id", "eos_token"),
        ("pad_token_id", "pad_token"),
        ("unk_token_id", "unk_token"),
    ):
        token_id = tokenizer_config.get(id_key)
        if token_id is not None and token_key not in tokenizer_config:
            tokenizer_config[token_key] = tokens[token_id]

    return tokenizer_dict, tokenizer_config


def _materialize_gguf_tokenizer(
    model: str,
    archs: tuple[str, ...],
    family: str,
) -> str | None:
    """Materialize a HF tokenizer directory from GGUF metadata."""
    try:
        model_path = Path(model)
        reader = read_gguf(str(model_path))
    except GGUFQ2_0UnsupportedError:
        raise
    except Exception:
        return None

    if _read_gguf_scalar(
        reader, "general.architecture"
    ) not in archs or not _gguf_vocab_size(reader):
        return None

    stat = model_path.stat()
    digest = hashlib.sha256(
        f"{model_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()
    ).hexdigest()[:16]
    tokenizer_dir = (
        Path.home() / ".cache" / "vllm" / f"{family}_gguf_tokenizers" / digest
    )
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    config_path = tokenizer_dir / "config.json"
    config_dict = (
        qwen4exp_gguf_config_dict(model)
        if family == "qwen4exp"
        else qwen35_gguf_config_dict(model)
    )
    if config_dict is None:
        return None
    config_json = json.dumps(config_dict, indent=2) + "\n"
    if not config_path.is_file() or config_path.read_text() != config_json:
        config_path.write_text(config_json, encoding="utf-8")
    if family == "qwen4exp":
        _write_qwen4exp_gguf_processor(model, tokenizer_dir)
        # A draft can reuse these tokenizer files and still needs its own
        # architecture and MTP depth from its GGUF.
        (tokenizer_dir / ".vllm_gguf_metadata_tokenizer").touch()
    if (tokenizer_dir / "tokenizer.json").is_file():
        return str(tokenizer_dir)

    tokenizer_parts = _gguf_tokenizer_config(reader, archs)
    if tokenizer_parts is None:
        return None
    tokenizer_dict, tokenizer_config = tokenizer_parts
    tokenizer_object, additional_kwargs = convert_gguf_tokenizer(
        "qwen3",
        tokenizer_dict,
    )
    additional_kwargs = _gguf_special_token_kwargs(
        tokenizer_dict["tokens"], tokenizer_dict, additional_kwargs
    )
    fast_tokenizer = TokenizersBackend(
        tokenizer_object=tokenizer_object,
        **additional_kwargs,
        **tokenizer_config,
    )
    fast_tokenizer.save_pretrained(tokenizer_dir)
    logger.info("Built %s tokenizer from GGUF metadata: %s", family, model)
    return str(tokenizer_dir)


def qwen35_gguf_tokenizer_path(model: str) -> str | None:
    """Materialize a HF tokenizer directory from qwen35 GGUF metadata."""
    return _materialize_gguf_tokenizer(model, ("qwen35", "qwen35moe"), "qwen35")


def qwen4exp_gguf_tokenizer_path(model: str) -> str | None:
    """Materialize a HF tokenizer directory from qwen4exp GGUF metadata.

    Both qwen35 and qwen4 pre-tokenizers use the same GPT-2 BPE
    vocabulary family, so the converter is shared.
    """
    return _materialize_gguf_tokenizer(model, ("qwen4exp",), "qwen4exp")


@lru_cache
def gguf_multimodal_processor_repo(model: str) -> str | None:
    """Return the processor repository or local metadata directory for a GGUF.

    Reads one fixed metadata field from the (potentially very large) GGUF
    file, so the result is cached per model path; constructing GGUFReader
    re-parses the whole file and must not run per request.
    """
    if detect_gguf_multimodal(model) is None:
        return None

    try:
        reader = read_gguf(str(model))
    except GGUFQ2_0UnsupportedError:
        raise
    except Exception:
        return None

    arch = _read_gguf_scalar(reader, "general.architecture")
    if arch == "qwen4exp":
        return qwen4exp_gguf_tokenizer_path(model)
    if arch == "gemma3":
        directory = Path(model).parent
        if any(
            (directory / name).is_file()
            for name in ("processor_config.json", "preprocessor_config.json")
        ):
            return str(directory)

    repo_url = _read_gguf_scalar(reader, "general.base_model.0.repo_url")
    if not isinstance(repo_url, str):
        return None

    prefix = "https://huggingface.co/"
    if not repo_url.startswith(prefix):
        return None
    repo_id = repo_url.removeprefix(prefix).strip("/").split("/tree/", 1)[0]
    return repo_id or None


def _patch_gguf_embeddings(model: str, config: PreTrainedConfig) -> None:
    """Read the vocabulary and output head from the complete backbone."""
    if not check_gguf_file(model):
        return
    shards = get_gguf_shard_files(model)
    tensors = {
        tensor.name: tensor
        for shard in shards
        for tensor in read_gguf(shard).tensors
        if tensor.name in ("token_embd.weight", "output.weight")
    }
    embedding = tensors.get("token_embd.weight")
    if embedding is None:
        # A standalone draft can share its target's embedding and head.
        return
    vocab_size = _gguf_vocab_size(read_gguf(shards[0])) or int(embedding.shape[1])
    tied = "output.weight" not in tensors
    text_config = config.get_text_config()
    text_config.vocab_size = vocab_size
    text_config.tie_word_embeddings = tied
    if config is not text_config:
        if hasattr(config, "vocab_size"):
            config.vocab_size = vocab_size
        config.tie_word_embeddings = tied


@reuse_gguf_metadata()
def maybe_patch_hf_config_from_gguf(
    model: str,
    hf_config: PreTrainedConfig,
) -> PreTrainedConfig:
    """Patch HF config for GGUF models.

    Applies GGUF-specific patches to HuggingFace config:
    1. For multimodal models: patches architecture and vision config
    2. For all GGUF models: overrides vocab_size from embedding tensor

    This ensures compatibility with GGUF models that have extended
    vocabularies (e.g., Unsloth) where the GGUF file contains more
    tokens than the HuggingFace tokenizer config specifies.

    Args:
        model: Model path string
        hf_config: HuggingFace config to patch in-place

    Returns:
        Updated HuggingFace config

    """
    _patch_gguf_embeddings(model, hf_config)
    # Patch multimodal config if mmproj.gguf exists
    mmproj_path = detect_gguf_multimodal(model)
    if mmproj_path is not None:
        gemma4_vision_config = extract_gemma4_vision_config_from_gguf(str(mmproj_path))
        vision_config = extract_vision_config_from_gguf(str(mmproj_path))

        if hf_config.model_type == "qwen4_exp":
            hf_config.vision_config = _qwen4exp_gguf_vision_config(str(mmproj_path))
            if (
                hf_config.vision_config.out_hidden_size
                != hf_config.text_config.hidden_size
            ):
                raise ValueError(
                    "Qwen4Exp mmproj output width differs from text hidden size"
                )
            hf_config.architectures = ["Qwen4ExpForConditionalGeneration"]

        if gemma4_vision_config is not None and hf_config.model_type == "gemma4":
            hf_config.vision_config = gemma4_vision_config
            hf_config.architectures = ["Gemma4ForConditionalGeneration"]

        # Create HF config for Gemma3 multimodal
        text_config = hf_config.get_text_config()
        is_gemma3 = hf_config.model_type in ("gemma3", "gemma3_text")
        if vision_config is not None and is_gemma3:
            if hf_config.model_type == "gemma3_text":
                hf_config = Gemma3Config(
                    text_config=text_config, vision_config=vision_config
                )
            else:
                hf_config.vision_config = vision_config
            hf_config.architectures = ["Gemma3ForConditionalGeneration"]

        is_qwen35 = hf_config.model_type in (
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_5_moe",
            "qwen3_5_moe_text",
        )
        if vision_config is not None and is_qwen35:
            # Rebuild the vision config as a fresh Qwen3_5VisionConfig:
            # transformers >= 5.20's vision rotary reads fields (rope_
            # parameters, head counts, ...) that strict-rebuilt configs
            # from serialized dicts no longer default-fill, so the patched
            # config must come from the class itself. Only kwargs the
            # installed class declares are passed.
            import inspect

            from transformers.models.qwen3_5.configuration_qwen3_5 import (
                Qwen3_5VisionConfig,
            )

            qwen_overrides = {
                "depth": vision_config.num_hidden_layers,
                "hidden_size": vision_config.hidden_size,
                "intermediate_size": vision_config.intermediate_size,
                "num_heads": vision_config.num_attention_heads,
                "patch_size": vision_config.patch_size,
                "num_position_embeddings": (
                    vision_config.image_size // vision_config.patch_size
                )
                ** 2,
                "spatial_merge_size": getattr(vision_config, "spatial_merge_size", 2),
                "out_hidden_size": getattr(vision_config, "projection_dim", None),
                # the mmproj declares no rope metadata; pin the axial
                # defaults the vision rotary requires
                "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
            }
            accepted = set(inspect.signature(Qwen3_5VisionConfig.__init__).parameters)
            hf_config.vision_config = Qwen3_5VisionConfig(
                **{k: v for k, v in qwen_overrides.items() if k in accepted}
            )
            hf_config.architectures = [
                "Qwen3_5MoeForConditionalGeneration"
                if "moe" in hf_config.model_type
                else "Qwen3_5ForConditionalGeneration"
            ]

    if getattr(hf_config, "model_type", "") in ("qwen3_5", "qwen3_5_text"):
        rope_parameters = getattr(hf_config, "rope_parameters", None)
        if isinstance(rope_parameters, dict) and "theta" in rope_parameters:
            rope_parameters["rope_theta"] = rope_parameters.pop("theta")

    return hf_config


def get_gguf_file_path_from_hf(
    repo_id: str | Path,
    quant_type: str,
    revision: str | None = None,
) -> str:
    """Get the GGUF file path from HuggingFace Hub based on repo_id and quant_type.

    Args:
        repo_id: The HuggingFace repository ID (e.g., "Qwen/Qwen3-0.6B")
        quant_type: The quantization type (e.g., "Q4_K_M", "F16")
        revision: Optional revision/branch name

    Returns:
        The path to the GGUF file on HuggingFace Hub (e.g., "filename.gguf"),

    """
    repo_id = str(repo_id)
    gguf_patterns = [
        f"*-{quant_type}.gguf",
        f"*-{quant_type}-*.gguf",
        f"*/*-{quant_type}.gguf",
        f"*/*-{quant_type}-*.gguf",
    ]
    matching_files = list_filtered_repo_files(
        repo_id,
        allow_patterns=gguf_patterns,
        revision=revision,
    )

    if len(matching_files) == 0:
        raise ValueError(
            "Could not find GGUF file for repo %s with quantization %s.",
            repo_id,
            quant_type,
        )

    # Sort to ensure consistent ordering (prefer non-sharded files)
    matching_files.sort(key=lambda x: (x.count("-"), x))
    gguf_filename = matching_files[0]
    return gguf_filename
