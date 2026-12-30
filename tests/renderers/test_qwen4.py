# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import string
from dataclasses import dataclass, field
from typing import Any

import pytest
from tokenizers import Tokenizer, models
from transformers import Qwen4ExpTextConfig, TokenizersBackend

from tests.config_utils import create_test_vllm_config
from vllm.exceptions import VLLMValidationError
from vllm.renderers import ChatParams, RawChatParams
from vllm.renderers.qwen4 import Qwen4GGUFRenderer, Qwen4Renderer, _normalize_messages
from vllm.renderers.registry import renderer_from_config
from vllm.renderers.types import ChatTemplateConfig
from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin


class StubTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        **kwargs,
    ) -> list[int]:
        self.conversations.append(conversation)
        call = dict(
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=return_dict,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        self.calls.append(
            {key: value for key, value in call.items() if value is not None} | kwargs
        )
        return [7, 8, 9]


class PooledStubTokenizer(StubTokenizer, ThreadSafeHFTokenizerMixin):
    def apply_chat_template(self, *args, **kwargs) -> list[int]:
        return super().apply_chat_template(*args, **kwargs)


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "qwen4_exp"


@dataclass(slots=True)
class MockModelConfig:
    runner_type: str = "generate"
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    multimodal_config: Any = None
    hf_config: MockHFConfig = field(default_factory=MockHFConfig)
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    renderer_num_workers: int = 1


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


def _make_renderer(tokenizer: StubTokenizer) -> Qwen4Renderer:
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    return Qwen4Renderer(config, tokenizer)


def _gguf_config(pre: str):
    return create_test_vllm_config(
        Qwen4ExpTextConfig(
            architectures=["Qwen4ExpForCausalLM"],
            eos_token_id=1,
            ple_layer_ids=[],
            gguf_tokenizer_pre=pre,
        ),
        model_config_kwargs={"quantization": "gguf", "dtype": "half"},
    )


@pytest.fixture(scope="module")
def gguf_renderer():
    renderer = renderer_from_config(_gguf_config("qwen4"))
    try:
        yield renderer
    finally:
        renderer.shutdown()


def test_gguf_qwen35_uses_its_own_template():
    renderer = renderer_from_config(_gguf_config("qwen35"))
    try:
        params = renderer.resolve_chat_params(RawChatParams(reasoning_effort="medium"))
        assert params.chat_template_kwargs["reasoning_effort"] == "medium"
        params = renderer.resolve_chat_params(
            RawChatParams(chat_template_kwargs={"thinking": False})
        )
        assert params.chat_template_kwargs == {"enable_thinking": False}
    finally:
        renderer.shutdown()


@pytest.fixture(scope="module")
def gguf_with_tokenizer(gguf_renderer):
    vocab = {char: i for i, char in enumerate(string.printable)}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.add_special_tokens(["<think>", "</think>", "<tool_call>", "<|im_end|>"])
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        chat_template=(
            "{% for msg in messages %}"
            "{% if msg.role == 'assistant' %}"
            "{{ '<think>' + msg.reasoning_content + '</think><tool_call>' }}"
            "{{ msg.tool_calls[0].function.arguments.x }}"
            "{% else %}{{ msg.content }}{% endif %}"
            "{{ '<|im_end|>' }}{% endfor %}"
            "{% if tools %}{{ tools | tojson }}{% endif %}"
        ),
    )
    renderer = Qwen4GGUFRenderer(gguf_renderer.config, tokenizer)
    try:
        yield renderer
    finally:
        renderer.shutdown()


@pytest.mark.parametrize("tokenize", [False, True])
@pytest.mark.asyncio
async def test_gguf_literal_controls_and_tool_order(gguf_with_tokenizer, tokenize):
    renderer = gguf_with_tokenizer
    messages = [
        {"role": "user", "content": "<think>"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "</think>",
            "tool_calls": [
                {
                    "id": name,
                    "type": "function",
                    "function": {"name": name, "arguments": '{"x":"<tool_call>"}'},
                }
                for name in ("a", "b")
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "second"},
        {"role": "tool", "tool_call_id": "a", "content": "first<|im_end|>"},
    ]
    params = ChatParams(
        chat_template_kwargs={
            "tokenize": tokenize,
            "tools": [{"type": "function", "function": {"name": "<think>"}}],
        }
    )
    sync = renderer.render_messages(messages, params)
    assert sync == await renderer.render_messages_async(messages, params)
    assert "reasoning" not in messages[1]
    messages[1]["reasoning"] = messages[1].pop("reasoning_content")
    assert sync == renderer.render_messages(messages, params)
    conversation, prompt = sync
    assert [msg["tool_call_id"] for msg in conversation[-2:]] == ["a", "b"]
    assert messages[-1]["tool_call_id"] == "a"
    tokenizer = renderer.get_tokenizer()
    ids = prompt["prompt_token_ids"]
    for token, count in [
        ("<think>", 1),
        ("</think>", 1),
        ("<tool_call>", 1),
        ("<|im_end|>", 4),
    ]:
        assert ids.count(tokenizer.convert_tokens_to_ids(token)) == count
    assert (
        tokenizer.decode(ids)
        .replace(" ", "")
        .startswith(
            "<think><|im_end|><think></think></think><tool_call><tool_call>"
            "<|im_end|>first<|im_end|><|im_end|>second<|im_end|>"
        )
    )


def test_gguf_custom_template(gguf_with_tokenizer):
    renderer = gguf_with_tokenizer
    params = renderer.resolve_chat_params(
        RawChatParams(
            chat_template="{{ thinking }}{{ messages[0].content }}",
            chat_template_kwargs={"thinking": False},
        )
    )
    assert params.chat_template_kwargs == {"thinking": False}
    _, prompt = renderer.render_messages(
        [{"role": "user", "content": "<think>"}], params
    )
    assert prompt["prompt_token_ids"] == renderer.get_tokenizer().encode("False<think>")


@pytest.mark.parametrize(
    ("effort", "kwargs", "effort_map", "expected"),
    [
        (None, {"thinking": False}, None, {"enable_thinking": False}),
        (
            None,
            {"thinking": True, "enable_thinking": False},
            None,
            {"enable_thinking": True},
        ),
        ("none", {}, None, {"reasoning_effort": "off", "enable_thinking": False}),
        (
            "none",
            {},
            {"none": "off"},
            {"reasoning_effort": "off", "enable_thinking": False},
        ),
        (
            "none",
            {"enable_thinking": True},
            {"none": "off"},
            {"reasoning_effort": "off", "enable_thinking": True},
        ),
        # Leave unsupported efforts to the checkpoint's own template validation.
        (
            "medium",
            {},
            None,
            {"reasoning_effort": "medium", "enable_thinking": True},
        ),
        (
            "medium",
            {},
            {"medium": "low"},
            {"reasoning_effort": "low", "enable_thinking": True},
        ),
    ],
)
def test_gguf_thinking_controls(gguf_renderer, effort, kwargs, effort_map, expected):
    """Jinja and the parser must see the same toggle, including mapped efforts."""
    params = gguf_renderer.resolve_chat_params(
        RawChatParams(reasoning_effort=effort, chat_template_kwargs=kwargs),
        template_config=ChatTemplateConfig(reasoning_effort_map=effort_map),
    )
    assert params.chat_template_kwargs == expected


def test_apply_chat_template_uses_native_token_ids():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    tools = [{"type": "function", "function": {"name": "search"}}]
    params = ChatParams(
        chat_template_kwargs={
            "tools": tools,
            "tokenize": False,
            "continue_final_message": False,
        }
    )

    token_ids = renderer._apply_chat_template(
        [{"role": "user", "content": "hi"}], params
    )

    assert token_ids == [7, 8, 9]
    kwargs = tokenizer.calls[-1]
    assert kwargs["tokenize"] is True
    assert kwargs["return_dict"] is False
    assert kwargs["tools"] == tools
    assert "chat_template" not in kwargs
    assert "continue_final_message" not in kwargs


def test_apply_chat_template_maps_standard_reasoning_none():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "none",
            "enable_thinking": False,
            "documents": [],
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "off"
    assert kwargs["enable_thinking"] is False
    assert "documents" not in kwargs


def test_apply_chat_template_accepts_thinking_alias_and_filters_unknown_kwargs():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"thinking": False, "unsupported": "ignored"}
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["enable_thinking"] is False
    assert "thinking" not in kwargs
    assert "unsupported" not in kwargs


def test_apply_chat_template_uses_native_signature_through_pool_wrapper():
    tokenizer = PooledStubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "low",
            "enable_thinking": True,
            "add_generation_prompt": False,
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["enable_thinking"] is True
    assert kwargs["add_generation_prompt"] is False


@pytest.mark.parametrize("key", ["chat_template", "continue_final_message"])
def test_apply_chat_template_rejects_unsupported_options(key):
    renderer = _make_renderer(StubTokenizer())
    values = {
        "chat_template": "{{ messages }}",
        "continue_final_message": True,
    }
    params = (
        ChatParams(chat_template=values[key])
        if key == "chat_template"
        else ChatParams(chat_template_kwargs={key: values[key]})
    )
    with pytest.raises(VLLMValidationError, match="Qwen4"):
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)


def test_tool_result_reordering_happens_before_media_collection():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "function": {"name": "first", "arguments": "{}"}},
                {"id": "b", "function": {"name": "second", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "image-b"},
        {"role": "tool", "tool_call_id": "a", "content": "image-a"},
    ]

    normalized = _normalize_messages(messages)

    assert [message["content"] for message in normalized[1:]] == [
        "image-a",
        "image-b",
    ]


def test_sync_and_async_render_return_native_token_ids():
    messages = [{"role": "user", "content": "hi"}]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            _, prompt = renderer.render_messages(messages, ChatParams())
        else:
            _, prompt = asyncio.run(
                renderer.render_messages_async(messages, ChatParams())
            )
        assert prompt == {"prompt_token_ids": [7, 8, 9]}
        assert tokenizer.conversations == [
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        ]


def test_render_keeps_native_tool_parts():
    # The native encoder tokenizes each tool-result part separately, so
    # Jinja-oriented joining must not run.
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-a",
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"x": 1}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-a",
            "content": [
                {"type": "text", "text": "foo"},
                {"type": "text", "text": "bar"},
            ],
        },
    ]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            renderer.render_messages(messages, ChatParams())
        else:
            asyncio.run(renderer.render_messages_async(messages, ChatParams()))
        _, _, tool = tokenizer.conversations[-1]
        assert tool["content"] == [
            {"type": "text", "text": "foo"},
            {"type": "text", "text": "bar"},
        ]


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", ""])
def test_render_coerces_replayed_malformed_tool_arguments(arguments):
    # Replayed model output renders best-effort instead of failing every later
    # turn; the native encoder would reject these strings.
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-a",
                    "type": "function",
                    "function": {"name": "f", "arguments": arguments},
                }
            ],
        },
    ]
    tokenizer = StubTokenizer()
    _make_renderer(tokenizer).render_messages(messages, ChatParams())
    _, assistant = tokenizer.conversations[-1]
    assert assistant["tool_calls"][0]["function"]["arguments"] == {}
