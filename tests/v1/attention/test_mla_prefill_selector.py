# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MLA prefill backend selector."""

import sys
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import AttentionConfig, ModelConfig, VllmConfig
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability, Platform
from vllm.v1.attention.backends.mla.prefill.base import MLADimensions
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm.v1.attention.backends.mla.prefill.selector import (
    MLAPrefillSelectorConfig,
    _auto_select_mla_prefill_backend,
    get_mla_prefill_backend,
)


@pytest.fixture(autouse=True)
def clear_cache():
    """Clear lru cache to ensure each test case runs without caching."""
    _auto_select_mla_prefill_backend.cache_clear()


def _make_mock_model_config(
    qk_nope_head_dim: int = 128,
    qk_rope_head_dim: int = 64,
    v_head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> ModelConfig:
    mock_config = MagicMock(spec=ModelConfig)
    mock_config.dtype = dtype
    mock_config.hf_text_config = MagicMock()
    mock_config.hf_text_config.qk_nope_head_dim = qk_nope_head_dim
    mock_config.hf_text_config.qk_rope_head_dim = qk_rope_head_dim
    mock_config.hf_text_config.v_head_dim = v_head_dim
    return mock_config


def _make_vllm_config(
    model_config: ModelConfig | None = None,
    mla_prefill_backend: MLAPrefillBackendEnum | None = None,
) -> VllmConfig:
    if model_config is None:
        model_config = _make_mock_model_config()

    attention_config = AttentionConfig(mla_prefill_backend=mla_prefill_backend)
    mock_vllm_config = MagicMock(spec=VllmConfig)
    mock_vllm_config.model_config = model_config
    mock_vllm_config.attention_config = attention_config
    return mock_vllm_config


class TestPlatformMLAPrefillHooks:
    """Tests for the Platform.get_mla_prefill_backend_cls hook itself."""

    def _get_tried_backends(self, capability, mla_dimensions):
        """Run the default hook, returning the backend order tried."""
        selector_config = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=mla_dimensions,
        )
        tried: list[MLAPrefillBackendEnum] = []

        def mock_get_class(backend_enum):
            tried.append(backend_enum)
            cls = MagicMock()
            cls.validate_configuration.return_value = ["not available"]
            return cls

        with (
            patch.object(Platform, "get_device_capability", return_value=capability),
            patch.object(MLAPrefillBackendEnum, "get_class", mock_get_class),
            suppress(ValueError),
        ):
            Platform.get_mla_prefill_backend_cls(selector_config)
        return tried

    def test_priorities_no_capability(self):
        tried = self._get_tried_backends(
            None,
            MLADimensions(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128),
        )
        assert tried == [MLAPrefillBackendEnum.FLASH_ATTN]

    def test_priorities_blackwell_glm_dimensions(self):
        tried = self._get_tried_backends(
            DeviceCapability(major=10, minor=0),
            MLADimensions(qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256),
        )
        assert tried == [
            MLAPrefillBackendEnum.TRTLLM_RAGGED,
            MLAPrefillBackendEnum.FLASH_ATTN,
            MLAPrefillBackendEnum.FLASHINFER,
            MLAPrefillBackendEnum.TOKENSPEED_MLA,
        ]

    def test_priorities_blackwell_deepseek_dimensions(self):
        tried = self._get_tried_backends(
            DeviceCapability(major=10, minor=0),
            MLADimensions(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128),
        )
        assert tried == [
            MLAPrefillBackendEnum.FLASH_ATTN,
            MLAPrefillBackendEnum.TRTLLM_RAGGED,
            MLAPrefillBackendEnum.FLASHINFER,
            MLAPrefillBackendEnum.TOKENSPEED_MLA,
        ]

    def test_priorities_hopper(self):
        tried = self._get_tried_backends(
            DeviceCapability(major=9, minor=0),
            MLADimensions(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128),
        )
        assert tried == [MLAPrefillBackendEnum.FLASH_ATTN]

    def test_skips_import_error_backends(self):
        selector_config = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=MLADimensions(
                qk_nope_head_dim=192,
                qk_rope_head_dim=64,
                v_head_dim=256,
            ),
        )
        valid = MagicMock()
        valid.validate_configuration.return_value = []

        def mock_get_class(backend_enum):
            if backend_enum is MLAPrefillBackendEnum.FLASH_ATTN:
                return valid
            raise ImportError("not installed")

        with (
            patch.object(
                Platform,
                "get_device_capability",
                return_value=DeviceCapability(major=10, minor=0),
            ),
            patch.object(MLAPrefillBackendEnum, "get_class", mock_get_class),
        ):
            selected = Platform.get_mla_prefill_backend_cls(selector_config)
        assert selected is valid

    def test_all_invalid_raises_error(self):
        selector_config = MLAPrefillSelectorConfig(dtype=torch.bfloat16)

        invalid = MagicMock()
        invalid.validate_configuration.return_value = ["not available"]

        with (
            patch.object(
                Platform,
                "get_device_capability",
                return_value=DeviceCapability(major=10, minor=0),
            ),
            patch.object(MLAPrefillBackendEnum, "get_class", return_value=invalid),
            pytest.raises(ValueError, match="No valid MLA"),
        ):
            Platform.get_mla_prefill_backend_cls(selector_config)

    def test_cpu_platform_returns_fixed_backend(self):
        """CPU backends are returned via the fixed-backend hook."""
        try:
            cpu_cls = MLAPrefillBackendEnum.CPU.get_class()
            zen_cls = MLAPrefillBackendEnum.ZEN_CPU.get_class()
        except ImportError:
            pytest.skip("CPU MLA prefill backend not available")
            return

        from vllm.platforms.cpu import CpuPlatform

        expected = zen_cls if zen_cls.is_available() else cpu_cls
        assert (
            CpuPlatform.get_mla_prefill_backend_cls(
                MLAPrefillSelectorConfig(dtype=torch.bfloat16)
            )
            is expected
        )


class TestGetMLAPrefillBackend:
    """Tests for get_mla_prefill_backend (public API)."""

    def test_cpu_uses_sdpa_prefill(self):
        vllm_config = _make_vllm_config()

        with patch("vllm.platforms.current_platform") as mock_platform:
            mock_platform.get_mla_prefill_backend_cls.return_value = (
                MLAPrefillBackendEnum.CPU.get_class()
            )

            backend = get_mla_prefill_backend(vllm_config)
            assert backend is MLAPrefillBackendEnum.CPU.get_class()

    def test_zen_cpu_prefers_zentorch_prefill(self):
        from vllm.platforms.cpu import CpuPlatform

        zen_cls = MLAPrefillBackendEnum.ZEN_CPU.get_class()

        with patch.object(zen_cls, "is_available", return_value=True):
            backend = CpuPlatform.get_mla_prefill_backend_cls(
                MLAPrefillSelectorConfig(dtype=torch.bfloat16)
            )
        assert backend is zen_cls

    def test_zen_cpu_falls_back_when_zentorch_unavailable(self):
        from vllm.platforms.cpu import CpuPlatform

        zen_cls = MLAPrefillBackendEnum.ZEN_CPU.get_class()

        with patch.object(zen_cls, "is_available", return_value=False):
            backend = CpuPlatform.get_mla_prefill_backend_cls(
                MLAPrefillSelectorConfig(dtype=torch.bfloat16)
            )
        assert backend is MLAPrefillBackendEnum.CPU.get_class()

    def test_no_device_capability_returns_flash_attn(self):
        vllm_config = _make_vllm_config()

        class FlashAttnBackend:
            @staticmethod
            def get_name():
                return "FLASH_ATTN"

        with patch("vllm.platforms.current_platform") as mock_platform:
            mock_platform.get_mla_prefill_backend_cls.return_value = FlashAttnBackend

            backend = get_mla_prefill_backend(vllm_config)
            assert backend.get_name() == "FLASH_ATTN"

    def test_explicit_flash_attn_selection(self):
        try:
            flash_attn_cls = MLAPrefillBackendEnum.FLASH_ATTN.get_class()
        except ImportError:
            pytest.skip("FLASH_ATTN backend not available")
            return

        vllm_config = _make_vllm_config(
            mla_prefill_backend=MLAPrefillBackendEnum.FLASH_ATTN,
        )

        with patch("vllm.platforms.current_platform") as mock_platform:
            mock_platform.is_cpu.return_value = False
            mock_platform.get_device_capability.return_value = DeviceCapability(
                major=9, minor=0
            )

            with patch.object(
                flash_attn_cls,
                "validate_configuration",
                return_value=[],
            ):
                backend = get_mla_prefill_backend(vllm_config)
                assert backend.get_name() == "FLASH_ATTN"

    def test_explicit_backend_invalid_raises_error(self):
        vllm_config = _make_vllm_config(
            mla_prefill_backend=MLAPrefillBackendEnum.FLASHINFER,
        )

        with patch("vllm.platforms.current_platform") as mock_platform:
            mock_platform.is_cpu.return_value = False
            mock_platform.get_device_capability.return_value = DeviceCapability(
                major=9, minor=0
            )

            with pytest.raises(ValueError, match="is not valid"):
                get_mla_prefill_backend(vllm_config)

    def test_explicit_backend_import_error_raises(self):
        vllm_config = _make_vllm_config(
            mla_prefill_backend=MLAPrefillBackendEnum.TRTLLM_RAGGED,
        )

        with patch("vllm.platforms.current_platform") as mock_platform:
            mock_platform.is_cpu.return_value = False
            mock_platform.get_device_capability.return_value = DeviceCapability(
                major=10, minor=0
            )

            with (
                patch.object(
                    MLAPrefillBackendEnum.TRTLLM_RAGGED,
                    "get_class",
                    side_effect=ImportError("trtllm not installed"),
                ),
                pytest.raises(ValueError, match="is not valid"),
            ):
                get_mla_prefill_backend(vllm_config)

    @pytest.mark.parametrize(
        ("qk_nope_head_dim", "v_head_dim"),
        [(128, 128), (192, 256), (64, 128)],
        ids=["deepseek", "glm", "mistral_s4"],
    )
    def test_auto_selection_on_hopper(self, qk_nope_head_dim: int, v_head_dim: int):
        try:
            flash_attn_cls = MLAPrefillBackendEnum.FLASH_ATTN.get_class()
        except ImportError:
            pytest.skip("FLASH_ATTN backend not available")
            return

        vllm_config = _make_vllm_config(
            _make_mock_model_config(
                qk_nope_head_dim=qk_nope_head_dim,
                v_head_dim=v_head_dim,
            )
        )

        with (
            patch("vllm.platforms.current_platform") as mock_platform,
            patch.object(flash_attn_cls, "is_available", return_value=True),
            patch(
                "vllm.v1.attention.backends.mla.prefill.flash_attn."
                "get_flash_attn_version",
                return_value=3,
            ),
        ):
            mock_platform.is_cpu.return_value = False
            mock_platform.get_device_capability.return_value = DeviceCapability(
                major=9, minor=0
            )
            mock_platform.get_mla_prefill_backend_cls.return_value = flash_attn_cls

            backend = get_mla_prefill_backend(vllm_config)
            assert backend.get_name() == "FLASH_ATTN"


class TestAutoSelectMLAPrefillBackend:
    """Tests for fallback and error paths in auto-selection."""

    def test_blackwell_glm_dimensions_use_trtllm(self):
        selector_config = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=MLADimensions(
                qk_nope_head_dim=192,
                qk_rope_head_dim=64,
                v_head_dim=256,
            ),
        )

        try:
            trtllm_cls = MLAPrefillBackendEnum.TRTLLM_RAGGED.get_class()
        except ImportError:
            pytest.skip("MLA prefill backend not available")
            return

        with (
            patch("vllm.platforms.current_platform") as mock_platform,
            patch.object(trtllm_cls, "validate_configuration", return_value=[]),
        ):
            mock_platform.get_mla_prefill_backend_cls.return_value = trtllm_cls
            backend = _auto_select_mla_prefill_backend(selector_config)
            assert backend.get_name() == "TRTLLM_RAGGED"

    def test_platform_hook_raises_propagates(self):
        selector_config = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=MLADimensions(
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
            ),
        )

        with (
            patch("vllm.platforms.current_platform") as mock_platform,
            pytest.raises(ValueError, match="No valid MLA"),
        ):
            mock_platform.get_mla_prefill_backend_cls.side_effect = ValueError(
                "No valid MLA prefill backend found"
            )
            _auto_select_mla_prefill_backend(selector_config)


class TestBackendValidation:
    """Tests for backend validation logic."""

    def test_backend_supported_dimension_validation(self):
        try:
            from vllm.v1.attention.backends.mla.prefill.flashinfer import (
                FlashInferPrefillBackend,
            )
            from vllm.v1.attention.backends.mla.prefill.trtllm_ragged import (
                TrtllmRaggedPrefillBackend,
            )
        except ImportError:
            pytest.skip("MLA prefill backend not available")
            return

        capability = DeviceCapability(major=10, minor=0)
        selector_config = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=MLADimensions(
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
            ),
        )

        with patch.object(FlashInferPrefillBackend, "is_available", return_value=True):
            invalid_reasons = FlashInferPrefillBackend.validate_configuration(
                capability,
                selector_config,
            )
            assert len(invalid_reasons) == 0

        selector_config_invalid = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=MLADimensions(
                qk_nope_head_dim=64,
                qk_rope_head_dim=64,
                v_head_dim=128,
            ),
        )

        with patch.object(FlashInferPrefillBackend, "is_available", return_value=True):
            invalid_reasons = FlashInferPrefillBackend.validate_configuration(
                capability,
                selector_config_invalid,
            )
            assert len(invalid_reasons) == 1
            assert "supported MLA dimensions" in invalid_reasons[0]

        selector_config_glm5 = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=MLADimensions(
                qk_nope_head_dim=192,
                qk_rope_head_dim=64,
                v_head_dim=256,
            ),
        )

        with patch.object(
            TrtllmRaggedPrefillBackend, "is_available", return_value=True
        ):
            invalid_reasons = TrtllmRaggedPrefillBackend.validate_configuration(
                capability,
                selector_config_glm5,
            )
            assert invalid_reasons == []

    def test_flash_attn_accepts_glm53_flash_nope_dimensions(self):
        """(256, 0, 256) runs the same FA kernels as GLM-5's (192, 64, 256); a
        RoPE-carrying 320-wide query does not."""
        try:
            from vllm.v1.attention.backends.mla.prefill.flash_attn import (
                FlashAttnPrefillBackend,
            )
        except ImportError:
            pytest.skip("MLA prefill backend not available")
            return

        capability = DeviceCapability(major=10, minor=0)

        def validate(qk_rope_head_dim: int) -> list[str]:
            selector_config = MLAPrefillSelectorConfig(
                dtype=torch.bfloat16,
                mla_dimensions=MLADimensions(
                    qk_nope_head_dim=256,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=256,
                ),
            )
            with patch.object(
                FlashAttnPrefillBackend, "is_available", return_value=True
            ):
                return FlashAttnPrefillBackend.validate_configuration(
                    capability, selector_config
                )

        assert validate(qk_rope_head_dim=0) == []
        invalid_reasons = validate(qk_rope_head_dim=64)
        assert len(invalid_reasons) == 1
        assert "supported MLA dimensions" in invalid_reasons[0]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Imports vllm.platforms.rocm, whose module init requires a CUDA or "
    "ROCm torch build; not importable on XPU/CPU/TPU.",
)
class TestROCmAiterFAPrefillSelection:
    """Tests for the ROCm AITER FlashAttention MLA prefill backend."""

    def test_rocm_priorities_prefer_aiter_fa(self):
        """On ROCm, ROCM_AITER_FA is tried first, FLASH_ATTN as fallback."""
        from vllm.platforms.rocm import RocmPlatform

        selector_config = MLAPrefillSelectorConfig(dtype=torch.bfloat16)
        tried: list[MLAPrefillBackendEnum] = []

        def mock_get_class(backend_enum):
            tried.append(backend_enum)
            cls = MagicMock()
            cls.validate_configuration.return_value = ["not available"]
            return cls

        with (
            patch.object(
                RocmPlatform,
                "get_device_capability",
                return_value=MagicMock(),
            ),
            patch.object(MLAPrefillBackendEnum, "get_class", mock_get_class),
            suppress(ValueError),
        ):
            RocmPlatform.get_mla_prefill_backend_cls(selector_config)

        assert tried == [
            MLAPrefillBackendEnum.ROCM_AITER_FA,
            MLAPrefillBackendEnum.FLASH_ATTN,
        ]

    def test_supported_dtypes_are_fp16_bf16_only(self):
        from vllm.v1.attention.backends.mla.prefill.aiter_flash_attn import (
            AiterFlashAttnPrefillBackend,
        )

        assert AiterFlashAttnPrefillBackend.supports_dtype(torch.bfloat16)
        assert AiterFlashAttnPrefillBackend.supports_dtype(torch.float16)
        # FP8 is served by the separate AITER ASM backend, not this one.
        assert not AiterFlashAttnPrefillBackend.supports_dtype(torch.float8_e4m3fn)

    def test_supports_compute_capability_on_rocm(self):
        from vllm.v1.attention.backends.mla.prefill import aiter_flash_attn as mod

        # Gating is decided by on_mi3xx(), not by capability
        capability = MagicMock()

        with patch.object(mod.current_platform, "is_rocm", return_value=False):
            assert not mod.AiterFlashAttnPrefillBackend.supports_compute_capability(
                capability
            )

        with (
            patch.object(mod.current_platform, "is_rocm", return_value=True),
            patch("vllm.platforms.rocm.on_mi3xx", return_value=False),
        ):
            assert not mod.AiterFlashAttnPrefillBackend.supports_compute_capability(
                capability
            )

        with (
            patch.object(mod.current_platform, "is_rocm", return_value=True),
            patch("vllm.platforms.rocm.on_mi3xx", return_value=True),
        ):
            assert mod.AiterFlashAttnPrefillBackend.supports_compute_capability(
                capability
            )

    def test_is_available_delegates_to_rocm_aiter_ops(self):
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.backends.mla.prefill import aiter_flash_attn as mod

        with patch.object(rocm_aiter_ops, "is_enabled", return_value=False):
            assert not mod.AiterFlashAttnPrefillBackend.is_available()

        with patch.object(rocm_aiter_ops, "is_enabled", return_value=True):
            assert mod.AiterFlashAttnPrefillBackend.is_available()

    def test_auto_select_prefers_aiter_fa_on_rocm(self):
        from vllm.v1.attention.backends.mla.prefill.aiter_flash_attn import (
            AiterFlashAttnPrefillBackend,
        )

        selector_config = MLAPrefillSelectorConfig(dtype=torch.bfloat16)

        with patch("vllm.platforms.current_platform") as mock_platform:
            mock_platform.get_mla_prefill_backend_cls.return_value = (
                AiterFlashAttnPrefillBackend
            )
            backend = _auto_select_mla_prefill_backend(selector_config)
            assert backend.get_name() == "ROCM_AITER_FA"

    def test_auto_select_falls_back_to_flash_attn_when_aiter_invalid(self):
        try:
            flash_attn_cls = MLAPrefillBackendEnum.FLASH_ATTN.get_class()
        except ImportError:
            pytest.skip("FLASH_ATTN backend not available")
            return

        # the fallback is forced by the mocked get_mla_prefill_backend_cls,
        # not the capability.
        selector_config = MLAPrefillSelectorConfig(dtype=torch.bfloat16)

        with patch("vllm.platforms.current_platform") as mock_platform:
            mock_platform.get_mla_prefill_backend_cls.return_value = flash_attn_cls
            backend = _auto_select_mla_prefill_backend(selector_config)
            assert backend.get_name() == "FLASH_ATTN"


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Imports vllm.platforms.rocm, whose module init requires a CUDA or "
    "ROCm torch build; not importable on XPU/CPU/TPU.",
)
class TestROCmAiterFlyDSLFP8PrefillSelection:
    """Tests for the opt-in ROCm AITER FlyDSL FP8 MLA prefill backend."""

    def test_supports_compute_capability_requires_gfx950(self):
        from vllm.v1.attention.backends.mla.prefill import aiter_flydsl_fp8 as mod

        backend_cls = mod.AiterFlyDSLFP8PrefillBackend
        capability = MagicMock()

        with patch.object(mod.current_platform, "is_rocm", return_value=False):
            assert not backend_cls.supports_compute_capability(capability)

        for on_gfx950 in (False, True):
            with (
                patch.object(mod.current_platform, "is_rocm", return_value=True),
                patch("vllm.platforms.rocm.on_gfx950", return_value=on_gfx950),
            ):
                assert backend_cls.supports_compute_capability(capability) is on_gfx950

    def test_is_available_requires_flydsl_fp8_attention(self):
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.backends.mla.prefill.aiter_flydsl_fp8 import (
            AiterFlyDSLFP8PrefillBackend,
        )

        flydsl = SimpleNamespace(
            flydsl_flash_attn_fp8_func=MagicMock(),
            flydsl_flash_attn_fp8_supported=MagicMock(),
        )
        with (
            patch.object(rocm_aiter_ops, "is_enabled", return_value=False),
            patch.dict(sys.modules, {"aiter.ops.flydsl": flydsl}),
        ):
            assert not AiterFlyDSLFP8PrefillBackend.is_available()

        with patch.object(rocm_aiter_ops, "is_enabled", return_value=True):
            with patch.dict(sys.modules, {"aiter.ops.flydsl": flydsl}):
                assert AiterFlyDSLFP8PrefillBackend.is_available()
            # AITER builds without the capability check are not supported.
            with patch.dict(sys.modules, {"aiter.ops.flydsl": SimpleNamespace()}):
                assert not AiterFlyDSLFP8PrefillBackend.is_available()

    def test_validate_configuration_rejects_unsupported_head_dims(self):
        from vllm.v1.attention.backends.mla.prefill.aiter_flydsl_fp8 import (
            AiterFlyDSLFP8PrefillBackend,
        )

        capability = current_platform.get_device_capability()
        selector_config = MLAPrefillSelectorConfig(
            dtype=torch.bfloat16,
            mla_dimensions=MLADimensions(
                qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128
            ),
        )
        if AiterFlyDSLFP8PrefillBackend.validate_configuration(
            capability, selector_config
        ):
            pytest.skip("ROCM_AITER_FLYDSL_FP8 unavailable")
        # AITER's capability check rejects this V head dim.
        reasons = AiterFlyDSLFP8PrefillBackend.validate_configuration(
            capability,
            selector_config._replace(
                mla_dimensions=MLADimensions(
                    qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=100
                )
            ),
        )
        assert any("does not support" in r for r in reasons)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="MLA prefill requires a GPU"
)
@pytest.mark.parametrize("nope", [64, 128])
def test_rocm_triton_mla_prefill(nope, default_vllm_config):
    """Compare ragged causal and cached MLA against per-request FP32 attention."""
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonPrefillMetadata,
        build_mla_chunked_context_metadata,
    )

    backend_cls = MLAPrefillBackendEnum.ROCM_TRITON.get_class()
    dims = MLADimensions(qk_nope_head_dim=nope, qk_rope_head_dim=64, v_head_dim=128)
    selector = MLAPrefillSelectorConfig(dtype=torch.float16, mla_dimensions=dims)
    if backend_cls.supports_compute_capability(
        current_platform.get_device_capability()
    ):
        assert current_platform.get_mla_prefill_backend_cls(selector) is backend_cls

    device = torch.device("cuda")
    width = nope + 64
    backend = backend_cls(
        num_heads=2,
        scale=width**-0.5,
        kv_lora_rank=512,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=64,
        v_head_dim=128,
        vllm_config=default_vllm_config,
    )
    starts = torch.tensor([0, 1, 34, 49], dtype=torch.int32, device="cpu")
    meta = MLACommonPrefillMetadata(
        block_table=torch.empty((3, 0), device=device, dtype=torch.int32),
        query_start_loc=starts.to(device),
        max_query_len=33,
    )
    backend.prepare_metadata(meta)
    context = build_mla_chunked_context_metadata(
        context_lens_cpu=torch.tensor([35, 0, 17], dtype=torch.int32, device="cpu"),
        prefill_query_start_loc_cpu=starts,
        chunked_prefill_workspace=torch.empty(
            (128, 576), device=device, dtype=torch.float16
        ),
        chunked_prefill_workspace_size=128,
        block_size=16,
        align_chunk_to_block=True,
        device=device,
        dcp_world_size=1,
        dcp_local_block_size=16,
        dcp_virtual_block_size=16,
    )
    assert context is not None
    generator = torch.Generator(device=device).manual_seed(123)

    def sample(rows, dim):
        return torch.randn(
            rows, 2, dim + 8, generator=generator, device=device, dtype=torch.float16
        )[..., 8:]

    q = sample(49, width)
    for chunk in [None, *context.chunks]:
        causal = chunk is None
        if chunk is None:
            query, q_offsets, kv_offsets = q, starts, starts
            k, v = sample(49, width), sample(49, 128)
            out = torch.empty_like(v)
            result, lse = backend.run_prefill_new_tokens(query, k, v, True, out)
            assert result is out
            torch.testing.assert_close(
                backend.run_prefill_new_tokens(query, k, v, False), result
            )
        else:
            query = q[chunk.token_slice]
            q_offsets, kv_offsets = chunk.query_start_loc.cpu(), chunk.cu_seq_lens.cpu()
            k, v = (
                sample(chunk.num_context_tokens, width),
                sample(chunk.num_context_tokens, 128),
            )
            result, lse = backend.run_prefill_context_chunk(chunk, query, k, v)
        for i in range(len(q_offsets) - 1):
            rows = slice(int(q_offsets[i]), int(q_offsets[i + 1]))
            cols = slice(int(kv_offsets[i]), int(kv_offsets[i + 1]))
            scores = query[rows].float().transpose(0, 1) @ k[cols].float().permute(
                1, 2, 0
            )
            scores *= backend.scale
            if causal:
                scores.masked_fill_(
                    torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf
                )
            expected = scores.softmax(-1) @ v[cols].float().transpose(0, 1)
            torch.testing.assert_close(
                result[rows].float(), expected.transpose(0, 1), atol=0.002, rtol=0.001
            )
            torch.testing.assert_close(
                lse[:, rows], scores.logsumexp(-1), atol=2e-5, rtol=1e-5
            )


class TestMLAPrefillBackendParsing:
    """Tests for string-based mla_prefill_backend parsing from CLI args."""

    def test_valid_string_parses_to_enum(self):
        config = AttentionConfig(
            mla_prefill_backend="FLASH_ATTN",
        )
        assert config.mla_prefill_backend == MLAPrefillBackendEnum.FLASH_ATTN

    def test_invalid_string_raises_error(self):
        with pytest.raises(ValueError, match="Unknown MLA prefill backend"):
            AttentionConfig(
                mla_prefill_backend="NONEXISTENT",
            )


class TestMLAPrefillBackendConfig:
    """Tests for mla_prefill_backend configuration in AttentionConfig."""

    def test_default_backend_is_none(self):
        config = AttentionConfig()
        assert config.mla_prefill_backend is None

    def test_explicit_flash_attn_backend(self):
        config = AttentionConfig(
            mla_prefill_backend=MLAPrefillBackendEnum.FLASH_ATTN,
        )
        assert config.mla_prefill_backend == MLAPrefillBackendEnum.FLASH_ATTN

    def test_explicit_trtllm_ragged_backend(self):
        config = AttentionConfig(
            mla_prefill_backend=MLAPrefillBackendEnum.TRTLLM_RAGGED,
        )
        assert config.mla_prefill_backend == MLAPrefillBackendEnum.TRTLLM_RAGGED
