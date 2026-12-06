# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from tokenicer import Tokenicer, render_chat


_MESSAGES = [{"role": "user", "content": "ask"}, {"role": "assistant", "content": "answer"}]
_SOURCE = "{% for m in messages %}{{ m.role }}: {{ m.content }} {% endfor %}"


def _tokenizer(source):
    words = {"[UNK]": 0, "user": 1, "assistant": 2, ":": 3, "ask": 4, "answer": 5}
    backend = Tokenizer(WordLevel(words, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", chat_template=source)


def test_explicit_compiler_preserves_prompt_and_input_ids():
    tokenizer = _tokenizer(_SOURCE)
    wrapped = Tokenicer()
    wrapped.tokenizer = tokenizer
    calls = []

    class Compiler:
        def __init__(self, source):
            calls.append(source)

        def render(self, messages, add_generation_prompt):
            assert add_generation_prompt is False
            return "".join(f"{message['role']}: {message['content']} " for message in messages)

    rendered = render_chat(wrapped, _MESSAGES, compile_template=Compiler, tokenize=False)
    assert calls == [_SOURCE]
    assert rendered == tokenizer.apply_chat_template(_MESSAGES, tokenize=False)
    assert tokenizer(rendered, add_special_tokens=False).input_ids == tokenizer.apply_chat_template(
        _MESSAGES, return_dict=False
    )


def test_assistant_mask_uses_provider():
    source = "{% for m in messages %}{{ m.role }}: {% generation %}{{ m.content }}{% endgeneration %} {% endfor %}"
    tokenizer = _tokenizer(source)

    def unexpected(_):
        raise AssertionError("assistant ranges belong to the tokenizer backend")

    result = render_chat(tokenizer, _MESSAGES, compile_template=unexpected, return_assistant_tokens_mask=True)
    expected = tokenizer.apply_chat_template(_MESSAGES, return_assistant_tokens_mask=True)
    assert dict(result) == dict(expected)
    assert result.input_ids == [1, 3, 4, 2, 3, 5]
    assert result["assistant_masks"] == [0, 0, 1, 0, 0, 1]


def test_processor_override_and_multiline_use_provider():
    class Processor:
        def apply_chat_template(self, conversation, **kwargs):
            return conversation, kwargs

    def unexpected(_):
        raise AssertionError("the provider must receive this request")

    processor = Processor()
    assert render_chat(processor, _MESSAGES, compile_template=unexpected, tokenize=False) == (
        _MESSAGES, {"tokenize": False}
    )
    tokenizer = _tokenizer(_SOURCE + "\n")
    assert render_chat(tokenizer, _MESSAGES, compile_template=unexpected, tokenize=False) == (
        tokenizer.apply_chat_template(_MESSAGES, tokenize=False)
    )
