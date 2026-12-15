# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, processors

from tokenicer.chat import render_chat, render_chat_result
from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.local_asset import (
    _QWEN_PRETOKENIZE,
    bind_bytelevel_bpe,
    fast_tokenizer_file,
    prepare_serialized_tokenizer_file,
    serialized_graph_profile,
)
from tokenicer.runtime import (
    _UNSET,
    SavedGraphEncoder,
    _DecodeVocabulary,
    _native_decoder_builder,
    _ScalarDecode,
    owned_byte_fallback_decode,
    owned_fuse_decode,
)


class _Provider:
    is_fast = True
    split_special_tokens = False

    def __init__(self, backend):
        self._tokenizer = backend

    def encode(self, text, **kwargs):
        return self._tokenizer.encode(text, **kwargs)


def _bytelevel_backend():
    backend = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2, "Ġ": 3}, [("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    return backend


def test_saved_graph_encoder_verifies_and_reuses_graph():
    encoder = SavedGraphEncoder(build_after_row_seconds=0.0, build_after_total_seconds=0.0)
    provider = _Provider(_bytelevel_backend())

    ids = encoder.plain_encode_ids(provider, "ab ab")
    state = encoder.state(provider)
    assert ids == provider._tokenizer.encode("ab ab", add_special_tokens=True).ids
    assert state.graph is not None
    assert encoder.plain_encode_ids(provider, "ab") == provider._tokenizer.encode("ab", add_special_tokens=True).ids

    # A vocabulary mutation retires the retained snapshot.
    provider._tokenizer.add_tokens([AddedToken("a", special=True)])
    assert encoder.plain_encode_ids(provider, "ab") is not None
    assert state.disabled is True
    assert state.graph is None


def test_saved_graph_encoder_rejects_corrupt_provider():
    backend = _bytelevel_backend()

    class _Corrupt:
        padding = None
        truncation = None
        encode_special_tokens = False

        def __init__(self, inner):
            self.inner = inner

        def to_str(self):
            return self.inner.to_str()

        def get_vocab_size(self, with_added_tokens=True):
            return self.inner.get_vocab_size(with_added_tokens=with_added_tokens)

        def encode(self, text, add_special_tokens=True):
            row = self.inner.encode(text, add_special_tokens=add_special_tokens)
            row.ids[0] = (row.ids[0] + 1) % self.get_vocab_size()
            return row

    provider = _Provider(_Corrupt(backend))
    encoder = SavedGraphEncoder(build_after_row_seconds=0.0, build_after_total_seconds=0.0)
    assert encoder.calibration_encode_ids(provider, "ab " * 300, True) is not None
    assert encoder.state(provider).disabled is True


def test_bytelevel_decoder_skip_vocabulary_uses_provider_semantics():
    backend = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([AddedToken("<mark>", special=True, normalized=False)])
    backend.add_tokens([AddedToken("<mark>", special=False, normalized=True)])
    marker_id = backend.token_to_id("<mark>")

    assert backend.get_added_tokens_decoder()[marker_id].special is False
    assert backend.decode([marker_id, 1], skip_special_tokens=True) == "b"
    assert dict(_DecodeVocabulary(backend, skip_special_tokens=True).items())[marker_id] == ""
    assert dict(_DecodeVocabulary(backend, skip_special_tokens=False).items())[marker_id] == "<mark>"


def test_byte_fallback_decode_waits_for_decode_volume():
    vocab = ["<unk>", "▁a", "<0xC3>", "<0xA9>", "▁", "a"]
    model = models.BPE(
        {piece: index for index, piece in enumerate(vocab)},
        [],
        unk_token="<unk>",
        byte_fallback=True,
    )
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.Metaspace(split=False)
    backend.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    backend.add_tokens([AddedToken("▁", special=False, normalized=False)])
    state = owned_byte_fallback_decode(backend, max_bpe_vocab_size=0)
    assert state is not None
    assert state.get_warm(False) is _UNSET
    assert state.get_warm(True) is _UNSET


def test_byte_fallback_decode_accepts_metaspace_graph():
    vocab = ["<unk>", "▁a", "<0xC3>", "<0xA9>", "▁", "a"]
    model = models.BPE(
        {piece: index for index, piece in enumerate(vocab)},
        [],
        unk_token="<unk>",
        byte_fallback=True,
    )
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="never")
    backend.decoder = decoders.Sequence([decoders.Metaspace(prepend_scheme="never"), decoders.ByteFallback()])
    backend.add_special_tokens([AddedToken("<skip>", special=True, normalized=False)])

    state = owned_byte_fallback_decode(backend)
    assert state is not None
    row = [
        backend.token_to_id("▁a"),
        backend.token_to_id("<0xC3>"),
        backend.token_to_id("<0xA9>"),
        backend.token_to_id("<skip>"),
    ]
    for skip in (False, True):
        decode = state._capture_decoder(skip)()
        assert decode(row) == backend.decode(row, skip_special_tokens=skip)


def test_fuse_decode_matches_unigram_provider_with_duplicate_spelling():
    vocab = [(piece, -1.0) for piece in ("<unk>", "a", "b", "é")]
    vocab.append(("b", -1.0))
    backend = Tokenizer(models.Unigram(vocab, unk_id=0))
    backend.decoder = decoders.Fuse()
    backend.add_special_tokens(
        [
            AddedToken("<extra>", special=True, normalized=False),
            AddedToken("b", special=True, normalized=False),
        ]
    )
    backend.add_tokens([AddedToken("<ordinary>", special=False, normalized=False)])

    state = owned_fuse_decode(backend)
    assert state is not None
    duplicate_ids = [token_id for token_id in range(backend.get_vocab_size()) if backend.id_to_token(token_id) == "b"]
    assert len(duplicate_ids) == 2
    row = [
        backend.token_to_id("a"),
        *duplicate_ids,
        backend.token_to_id("<extra>"),
        backend.token_to_id("<ordinary>"),
    ]
    for skip in (False, True):
        decode = state._capture_decoder(skip)()
        assert decode(row) == backend.decode(row, skip_special_tokens=skip)


def test_fuse_decode_declines_other_decoders():
    backend = Tokenizer(models.Unigram([("<unk>", -1.0), ("a", -1.0)], unk_id=0))
    backend.decoder = decoders.WordPiece()
    assert owned_fuse_decode(backend) is None


@pytest.mark.parametrize(
    "roberta, expected",
    [(False, "classic_bytelevel"), (True, "classic_bytelevel")],
)
def test_serialized_graph_profile_classic_bytelevel(tmp_path, roberta, expected):
    vocab = {chr(index): index for index in range(256)}
    vocab.update({"ab": 256, "<s>": 257, "</s>": 258, "<mask>": 259})
    tokenizer = Tokenizer(models.BPE(vocab, [("a", "b")]))
    bytelevel = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    if roberta:
        tokenizer.pre_tokenizer = bytelevel
        tokenizer.post_processor = processors.RobertaProcessing(("</s>", 258), ("<s>", 257))
        tokenizer.add_special_tokens([AddedToken("<mask>", lstrip=True, normalized=True)])
    else:
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), bytelevel])
        tokenizer.add_special_tokens([AddedToken("<mask>", normalized=False)])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    assert serialized_graph_profile(path) == expected


def test_serialized_graph_profile_qwen(tmp_path):
    tokenizer = Tokenizer(models.BPE({"hello": 0}, [], ignore_merges=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZE), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    assert serialized_graph_profile(path) == "qwen"


def test_bind_bytelevel_bpe_matches_reference_when_native_available():
    if native(EngineConfig()) is None:
        pytest.skip("requires the native Tokenicer engine")
    from tokenicer.lean import _bytes_to_unicode

    encoder = _bytes_to_unicode()
    vocabulary = {symbol: index for index, symbol in enumerate(encoder.values())}
    vocabulary["ab"] = len(vocabulary)
    ranks = {("a", "b"): 0}
    byte_decoder = {symbol: byte for byte, symbol in encoder.items()}

    native_bpe = bind_bytelevel_bpe(vocabulary, ranks, byte_decoder)
    assert native_bpe is not None
    assert native_bpe.encode_single_piece(b"ab") == [vocabulary["ab"]]
    assert native_bpe.decode_str([vocabulary["ab"]]) == "ab"


def test_render_chat_accepts_compile_template_alias():
    source = "{% for m in messages %}{{ m.role }}: {{ m.content }} {% endfor %}"
    calls = []

    class _Template:
        def __init__(self, source):
            self.source = source

        def render(self, **data):
            calls.append(data)
            return "".join(f"{m['role']}: {m['content']} " for m in data["messages"])

    class _Tokenizer:
        chat_template = source

        def apply_chat_template(self, conversation, **kwargs):
            pytest.fail("simple compiled templates must not call apply_chat_template")

    messages = [{"role": "user", "content": "hi"}]
    assert render_chat(_Tokenizer(), messages, compile_template=_Template) == "user: hi "
    assert calls == [{"messages": messages, "add_generation_prompt": False}]


def test_render_chat_rejects_both_compile_aliases():
    with pytest.raises(TypeError):
        render_chat(object(), [], compile=lambda source: source, compile_template=lambda source: source)


def test_render_chat_result_preserves_tokenized_backend_result():
    source = "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"

    class _Tokenizer:
        chat_template = source

        def apply_chat_template(self, conversation, *, tokenize=True, **kwargs):
            assert tokenize is True
            return [1, 2]

    messages = [{"role": "user", "content": "hi"}]
    assert render_chat_result(
        _Tokenizer(),
        messages,
        compile=lambda source: None,
    ) == [1, 2]


def test_fast_tokenizer_file_orders_numeric_versions():
    files = [
        "tokenizer.json",
        "tokenizer.5.9.0.json",
        "tokenizer.5.10.0.json",
        "tokenizer.6.0.0.json",
    ]
    assert fast_tokenizer_file(files, compatibility=(5, 26, 0)) == "tokenizer.5.10.0.json"
    assert fast_tokenizer_file(["tokenizer.6.0.0.json"], compatibility=(5, 26, 0)) == "tokenizer.json"


def test_prepare_serialized_tokenizer_file_caches_legacy_metaspace(tmp_path):
    source = tmp_path / "tokenizer.json"
    source.write_text(
        json.dumps(
            {
                "version": "1.0",
                "decoder": {"type": "Metaspace", "add_prefix_space": True},
            }
        ),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"

    cached = prepare_serialized_tokenizer_file(source, cache_dir=cache_dir)

    assert cached is not None
    assert json.loads((tmp_path / "tokenizer.json").read_bytes()) == {
        "version": "1.0",
        "decoder": {"type": "Metaspace", "add_prefix_space": True},
    }
    assert json.loads(Path(cached).read_bytes()) == {
        "version": "1.0",
        "decoder": {"type": "Metaspace", "prepend_scheme": "always"},
    }
    assert prepare_serialized_tokenizer_file(source, cache_dir=cache_dir) == cached


def test_prepare_serialized_tokenizer_file_skips_current_graphs(tmp_path):
    source = tmp_path / "tokenizer.json"
    source.write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE"}}),
        encoding="utf-8",
    )
    assert prepare_serialized_tokenizer_file(source, cache_dir=tmp_path / "cache") is None


def test_scalar_decode_adapter_validates_container_and_bounds():
    calls = []

    def decode(ids):
        calls.append(ids)
        return "".join(str(token_id) for token_id in ids)

    adapter = _ScalarDecode(decode, 3)
    assert adapter._try_decode_compact([0, 2]) == "02"
    for invalid in ([3], [-1], [True], ["1"], None, {0}, "0"):
        assert adapter._try_decode_compact(invalid) is None
    assert calls == [[0, 2]]


def test_native_decoder_builder_adapts_cpython_312_decode_str(monkeypatch):
    if sys.version_info[:2] != (3, 12):
        pytest.skip("the decode_str adapter is selected only on CPython 3.12")

    from tokenicer.engines import _saved_graph

    class ReleasedEncoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def decode_str(self, ids):
            return "".join(self.pieces[token_id] for token_id in ids)

    monkeypatch.setattr(_saved_graph, "_native_bytelevel_decoder", ReleasedEncoder)
    decode = _native_decoder_builder()({0: "a", 1: "b"})
    assert decode._try_decode_compact([0, 1]) == "ab"
    assert decode._try_decode_compact([2]) is None


def test_native_decoder_builder_requires_native_table_on_cpython_312(monkeypatch):
    if sys.version_info[:2] != (3, 12):
        pytest.skip("the decode_str adapter is selected only on CPython 3.12")

    from tokenicer.engines import _saved_graph

    monkeypatch.delattr(_saved_graph, "_native_bytelevel_decoder", raising=False)
    assert _native_decoder_builder() is None
