# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import regex as re
from transformers import PreTrainedTokenizerBase

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import (
    PROMPT_EMBEDS_PLACEHOLDER_TOKEN,
    ChatCompletionMessageParam,
    ConversationMessage,
)
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.utils.async_utils import make_async
from vllm.utils.func_utils import supports_kw

from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import BaseHfRenderer, HfRenderer, resolve_chat_template
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams, RawChatParams, filter_unset_kwargs

if TYPE_CHECKING:
    from .types import ChatTemplateConfig


def _normalize_thinking_kwargs(kwargs: dict[str, Any]) -> None:
    if "thinking" in kwargs:
        kwargs["enable_thinking"] = kwargs.pop("thinking")
    if kwargs.get("reasoning_effort") == "none":
        kwargs["reasoning_effort"] = "off"


class Qwen4GGUFRenderer(HfRenderer):
    """Use Qwen4 thinking controls with the checkpoint's Jinja template."""

    @property
    def _uses_qwen4_protocol(self) -> bool:
        # Swift/Qwen3.8 Flash shares the architecture and thinking toggle,
        # but its tokenizer and tool-result format differ.
        return (
            getattr(self.model_config.hf_config, "gguf_tokenizer_pre", None) == "qwen4"
        )

    def _prepare_tokenizer(self, tokenizer: HfTokenizer) -> None:
        super()._prepare_tokenizer(tokenizer)
        if not self._uses_qwen4_protocol:
            return
        self._controls = tokenizer.get_added_vocab()
        self._control_pattern = re.compile("|".join(map(re.escape, self._controls)))
        # Keep the marked template stable for the Jinja compilation cache.
        self._marker = uuid4().hex

    def _apply_chat_template(
        self, conversation: list[ConversationMessage], **kwargs: Any
    ) -> str | list[int]:
        tokenize = kwargs.get("tokenize", True)
        if (
            not self._uses_qwen4_protocol
            or kwargs.get("chat_template") is not None
            or (self.model_config.enable_prompt_embeds and not tokenize)
        ):
            # Custom templates and the prompt-embeds visibility probe use HF.
            return super()._apply_chat_template(conversation, **kwargs)

        tokenizer = self.get_tokenizer()
        template = resolve_chat_template(
            tokenizer, None, kwargs.get("tools"), model_config=self.model_config
        )
        if template is None or not self._controls:
            return super()._apply_chat_template(conversation, **kwargs)

        # Only checkpoint literals are protocol tokens. Mark them before Jinja
        # joins content parts, serializes tools and inserts media placeholders.
        marker = self._marker
        kwargs["chat_template"] = self._control_pattern.sub(
            lambda match: marker + match[0] + marker, template
        )
        kwargs["tokenize"] = False
        rendered = super()._apply_chat_template(conversation, **kwargs)
        assert isinstance(rendered, str)
        if self.model_config.enable_prompt_embeds:
            placeholder = PROMPT_EMBEDS_PLACEHOLDER_TOKEN
            rendered = rendered.replace(placeholder, marker + placeholder + marker)

        parts = rendered.split(marker)
        ordinary = parts[::2]
        if not any(map(self._control_pattern.search, ordinary)):
            text = "".join(parts)
            return (
                tokenizer.encode(text, add_special_tokens=False) if tokenize else text
            )

        # A flat prompt would re-interpret literal data such as "<think>".
        # Encode whole ordinary spans so BPE can still merge across their text.
        spans = tokenizer(
            ordinary, add_special_tokens=False, split_special_tokens=True
        )["input_ids"]
        ids = spans[0]
        for control, span in zip(parts[1::2], spans[1:], strict=True):
            ids.append(self._controls[control])
            ids.extend(span)
        return ids

    def render_messages(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if self._uses_qwen4_protocol and params.chat_template is None:
            messages = _normalize_messages(messages)
        return super().render_messages(messages, params)

    async def render_messages_async(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if self._uses_qwen4_protocol and params.chat_template is None:
            messages = _normalize_messages(messages)
        return await super().render_messages_async(messages, params)

    def resolve_chat_params(
        self,
        chat_params: RawChatParams,
        *,
        template_config: "ChatTemplateConfig | None" = None,
    ) -> ChatParams:
        params = super().resolve_chat_params(
            chat_params, template_config=template_config
        )
        if params.chat_template is not None:
            return params

        kwargs = params.chat_template_kwargs.copy()
        # A request mapped to "off" gets an implicit True from the generic
        # resolver. Preserve explicit toggles for the template's conflict checks.
        if (
            kwargs.get("reasoning_effort") == "off"
            and chat_params.reasoning_effort is not None
            and "enable_thinking"
            not in filter_unset_kwargs(chat_params.chat_template_kwargs)
        ):
            kwargs["enable_thinking"] = False
        _normalize_thinking_kwargs(kwargs)
        return replace(params, chat_template_kwargs=kwargs)


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Normalize replayed reasoning and order tool results before collecting media."""
    normalized: list[ChatCompletionMessageParam] = []
    id_index: dict[str, int] = {}
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        if role == "assistant":
            # Chat Completions already normalizes the legacy name. Tokenize
            # and direct renderer callers may still supply it.
            legacy = message.get("reasoning_content")
            if legacy is not None and message.get("reasoning") is None:
                message = cast(
                    ChatCompletionMessageParam, {**message, "reasoning": legacy}
                )
            id_index = {}
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for position, tool_call in enumerate(tool_calls):
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = tool_call.get("id")
                    if call_id is not None:
                        id_index.setdefault(str(call_id), position)
        if role != "tool":
            normalized.append(message)
            i += 1
            continue

        run: list[tuple[int, ChatCompletionMessageParam]] = []
        unresolved = False
        while i < len(messages) and messages[i].get("role") == "tool":
            tool_message = messages[i]
            call_id = tool_message.get("tool_call_id", tool_message.get("id"))
            position = id_index.get(str(call_id), -1) if call_id is not None else -1
            unresolved |= position < 0
            run.append((position, tool_message))
            i += 1
        if not unresolved:
            run.sort(key=lambda item: item[0])
        normalized.extend(item[1] for item in run)
    return normalized


class Qwen4Renderer(BaseHfRenderer[HfTokenizer]):
    """Render prompts with the checkpoint's native Qwen4 chat encoder."""

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def continues_chat_message(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> bool:
        # The native encoder emits IM_END even without a generation prompt.
        return False

    def _apply_chat_template(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        tokenizer_cls: type[PreTrainedTokenizerBase] = type(tokenizer)
        if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
            tokenizer_cls = cast(
                type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0]
            )
        if (
            tokenizer_cls.apply_chat_template
            is PreTrainedTokenizerBase.apply_chat_template
        ):
            raise VLLMValidationError(
                "The qwen4 tokenizer mode requires native chat encoding.",
                parameter="tokenizer_mode",
            )

        kwargs = params.get_apply_chat_template_kwargs()
        if kwargs.pop("chat_template", None) is not None:
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not accept a Jinja chat template.",
                parameter="chat_template",
            )
        kwargs.pop("continue_final_message", None)
        if params.continue_final_message:
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not support continuing "
                "a final message.",
                parameter="continue_final_message",
            )
        _normalize_thinking_kwargs(kwargs)
        tools = kwargs.pop("tools", None)
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if supports_kw(
                tokenizer_cls.apply_chat_template, key, allow_var_kwargs=False
            )
        }
        kwargs["tokenize"] = True
        return tokenizer.apply_chat_template(conversation, tools=tools, **kwargs)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _normalize_messages(messages)
        conversation, mm_data, mm_uuids = self._parse_chat_messages(
            messages,
            params,
            content_format="openai",
            # The native encoder tokenizes each tool-result part separately;
            # Jinja-oriented joining changes its token IDs.
            normalize_for_jinja=False,
        )
        prompt = parse_dec_only_prompt(self._apply_chat_template(conversation, params))
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _normalize_messages(messages)
        conversation, mm_data, mm_uuids = await self._parse_chat_messages_async(
            messages,
            params,
            content_format="openai",
            # The native encoder tokenizes each tool-result part separately;
            # Jinja-oriented joining changes its token IDs.
            normalize_for_jinja=False,
        )
        token_ids = await self._apply_chat_template_async(conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt
