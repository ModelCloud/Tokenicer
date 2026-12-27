# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json
import pickle

import pytest
from tokenizers import (
    BertWordPieceTokenizer,
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    processors,
)

from tokenicer import load
from tokenicer.engines.config import RuntimeConfig
from tokenicer.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)
from tokenicer.lean import _bytes_to_unicode


def _wordpiece(root, config=None):
    reference = Tokenizer(
        models.WordPiece(
            {"[UNK]": 0, "a": 1, "b": 2, "[CLS]": 3, "[SEP]": 4, "[PAD]": 5}
        )
    )
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(root / "tokenizer.json"))
    if config is not None:
        (root / "tokenizer_config.json").write_text(json.dumps(config))
    return reference


def test_batch_uses_finite_checkpoint_model_length(tmp_path):
    _wordpiece(tmp_path, {"model_max_length": 4})
    tokenizer = load(tmp_path)
    assert tokenizer(["a", "a b"], padding="max_length")["input_ids"] == [
        [1, 0, 0, 0],
        [1, 2, 0, 0],
    ]
    assert tokenizer("a b a b a", truncation=True)["input_ids"] == [[1, 2, 1, 2]]
    assert tokenizer("a b a", truncation=True, max_length=2)["input_ids"] == [[1, 2]]
    assert tokenizer("a", padding="max_length", max_length=2)["input_ids"] == [[1, 0]]


@pytest.mark.parametrize("composed", [False, True])
def test_batch_accepts_unsigned_numpy_max_length(tmp_path, composed):
    numpy = pytest.importorskip("numpy")
    reference = _wordpiece(tmp_path)
    bert = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    reference.post_processor = (
        processors.Sequence([bert, processors.ByteLevel()]) if composed else bert
    )
    maximum = numpy.uint64(4)
    reference.enable_truncation(maximum, direction="left", stride=1)
    reference.enable_padding(
        length=maximum, direction="left", pad_id=5, pad_token="[PAD]"
    )
    reference.save(str(tmp_path / "tokenizer.json"))

    texts = ["a a b", "", "a"]
    rows = reference.encode_batch(texts)
    result = load(tmp_path)(
        texts,
        truncation=True,
        padding="max_length",
        max_length=maximum,
        return_tensors="np",
    )
    for key, expected in (
        ("input_ids", [row.ids for row in rows]),
        ("attention_mask", [row.attention_mask for row in rows]),
    ):
        numpy.testing.assert_array_equal(result[key], expected)
        assert result[key].dtype == numpy.int64


@pytest.mark.parametrize("batch", [[], ["a"]])
@pytest.mark.parametrize("options", [{"truncation": True}, {"padding": "max_length"}])
def test_batch_validates_max_length_before_processing(tmp_path, batch, options):
    _wordpiece(tmp_path)
    tokenizer = load(tmp_path)
    with pytest.raises(TypeError, match="max_length must be an integer"):
        tokenizer(batch, max_length=2.5, **options)
    with pytest.raises(ValueError, match="max_length must be nonnegative"):
        tokenizer(batch, max_length=-1, **options)


@pytest.mark.parametrize("composed", [False, True])
def test_only_second_truncation_requires_a_second_sequence(tmp_path, composed):
    reference = _wordpiece(tmp_path)
    bert = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    reference.post_processor = (
        processors.Sequence([bert, processors.ByteLevel()]) if composed else bert
    )
    reference.enable_truncation(
        max_length=4, direction="left", stride=1, strategy="only_second"
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    texts = ["a b", "a"]
    assert tokenizer(texts, truncation=True, max_length=4)["input_ids"] == [
        row.ids for row in reference.encode_batch(texts)
    ]
    texts = ["a", "a b a"]
    assert tokenizer(texts)["input_ids"] == [[3, 1, 4], [3, 1, 2, 1, 4]]
    with pytest.raises(Exception, match="Second sequence not provided"):
        reference.encode_batch(texts)
    with pytest.raises(ValueError, match="Second sequence not provided"):
        tokenizer(texts, truncation=True, max_length=4)
    with pytest.raises(ValueError, match="Second sequence not provided"):
        tokenizer(texts[1], truncation=True, max_length=4)


@pytest.mark.parametrize("processor", ["none", "bert", "composed", "specials_only"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_only_second_truncation_allows_zero_content(tmp_path, processor, side):
    reference = _wordpiece(tmp_path)
    bert = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    template = processors.TemplateProcessing(
        single="[CLS]", special_tokens=[("[CLS]", 3)]
    )
    reference.post_processor = {
        "none": None,
        "bert": bert,
        "composed": processors.Sequence([bert, processors.ByteLevel()]),
        "specials_only": processors.Sequence([template, processors.ByteLevel()]),
    }[processor]
    maximum = reference.num_special_tokens_to_add(False)
    reference.enable_truncation(maximum, strategy="only_second", direction=side)
    reference.enable_padding(length=4, direction=side, pad_id=5, pad_token="[PAD]")
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    texts = ["", "a", "a b"]
    rows = reference.encode_batch(texts)
    assert tokenizer(texts, truncation=True, padding="max_length") == {
        "input_ids": [row.ids for row in rows],
        "attention_mask": [row.attention_mask for row in rows],
    }
    reference.no_padding()
    for text in texts:
        assert tokenizer(text, truncation=True, max_length=maximum)["input_ids"] == [
            reference.encode(text).ids
        ]


def test_batch_explicitly_skips_padding_and_validates_tensor_format(tmp_path):
    _wordpiece(tmp_path)
    tokenizer = load(tmp_path)
    assert tokenizer(["a", "a b"], padding="do_not_pad") == {
        "input_ids": [[1], [1, 2]],
        "attention_mask": [[1], [1, 1]],
    }
    with pytest.raises(ValueError, match="return_tensors"):
        tokenizer("a", return_tensors="pt")


def test_empty_numpy_rows_have_integer_dtype(tmp_path):
    numpy = pytest.importorskip("numpy")
    _wordpiece(tmp_path)
    result = load(tmp_path)([""], return_tensors="np")
    for value in result.values():
        assert value.shape == (1, 0)
        assert numpy.issubdtype(value.dtype, numpy.integer)


@pytest.mark.parametrize(
    ("options", "width"),
    [({}, 0), ({"padding": True}, 0), ({"padding": "max_length", "max_length": 5}, 8)],
)
def test_empty_numpy_batch_preserves_shape(tmp_path, options, width):
    numpy = pytest.importorskip("numpy")
    reference = _wordpiece(tmp_path)
    reference.enable_padding(pad_to_multiple_of=4)
    reference.save(str(tmp_path / "tokenizer.json"))

    result = load(tmp_path)([], return_tensors="np", **options)
    for value in result.values():
        assert value.shape == (0, width)
        assert value.dtype == numpy.int64


@pytest.mark.parametrize("pad_source", ["model", "graph"])
def test_batch_skips_configured_padding_when_decoding(tmp_path, pad_source):
    ref = _wordpiece(tmp_path)
    if pad_source == "model":
        (tmp_path / "config.json").write_text('{"pad_token_id": 5}')
    else:
        ref.enable_padding(pad_id=5, pad_token="[PAD]")
        ref.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    ids = tokenizer(["a", "a b"], padding=True)["input_ids"][0]
    assert ids == [1, 5]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "a"
    assert tokenizer.decode([0], skip_special_tokens=True) == "[UNK]"


def test_decode_skips_configured_additional_special_tokens(tmp_path):
    reference = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "a": 1, "<extra>": 2, "<tag>": 3, "<start>": 4},
            unk_token="<unk>",
        )
    )
    reference.post_processor = processors.TemplateProcessing(
        single="<start> $A", special_tokens=[("<start>", 4)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {"additional_special_tokens": ["<extra>", {"content": "<tag>"}, "<absent>"]}
        )
    )
    tokenizer = load(tmp_path)
    ids = [2, *reference.encode("a").ids, 3]
    assert tokenizer.encode("a") == reference.encode("a").ids
    assert tokenizer.decode(ids) == reference.decode(ids, skip_special_tokens=False)
    reference.add_special_tokens(["<extra>", "<tag>"])
    assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(ids)


@pytest.mark.parametrize("versioned", [False, True])
def test_serialized_decode_omits_wide_virtual_boundary_ids(tmp_path, versioned):
    reference = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    reference.add_special_tokens(["<keep>"])
    graph = json.loads(reference.to_str())
    if not versioned:
        graph.pop("version")
    (tmp_path / "tokenizer.json").write_text(json.dumps(graph))
    bos_id, pad_id = (1 << 32) + 7, (1 << 32) + 8
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": True,
                "bos_token": "<start>",
                "bos_token_id": bos_id,
                "pad_token": "<pad>",
                "pad_token_id": pad_id,
            }
        )
    )
    tokenizer = load(tmp_path)

    for loaded in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        ids = loaded(["a<keep>", "abba"], padding=True)["input_ids"][0]
        assert ids == [bos_id, *reference.encode("a<keep>").ids, pad_id, pad_id]
        for skip in (False, True):
            assert loaded.decode(iter(ids), skip_special_tokens=skip) == (
                reference.decode([100, *ids[1:-2], 101, 101], skip_special_tokens=skip)
            )
        with pytest.raises(OverflowError):
            loaded.decode(iter([pad_id, pad_id + 1, 0]))


@pytest.mark.parametrize("hashable", [False, True])
@pytest.mark.parametrize("serialized", [False, True])
def test_decode_skips_index_protocol_special_ids(tmp_path, hashable, serialized):
    class IndexOnly:
        __hash__ = object.__hash__ if hashable else None

        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

    if serialized:
        reference = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    else:
        vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
        reference = Tokenizer(models.BPE(vocab, []))
        reference.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=False
        )
        reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(["<extra>"])
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    ids = [IndexOnly(reference.token_to_id(piece)) for piece in ("a", "<extra>")]

    assert tokenizer.decode(ids) == reference.decode(ids, skip_special_tokens=False)
    assert tokenizer.decode(iter(ids), skip_special_tokens=True) == reference.decode(
        ids
    )


@pytest.mark.parametrize("skip_special_tokens", [False, True])
def test_wordpiece_decode_requires_integer_token_ids(tmp_path, skip_special_tokens):
    reference = _wordpiece(tmp_path)
    tokenizer = load(tmp_path)

    class IndexOnly:
        def __index__(self):
            return 1

    ids = [IndexOnly(), 2]
    assert tokenizer.decode(ids, skip_special_tokens=skip_special_tokens) == (
        reference.decode(ids, skip_special_tokens=skip_special_tokens)
    )
    for ids in ([1.7], ["1"]):
        with pytest.raises(TypeError):
            reference.decode(ids, skip_special_tokens=skip_special_tokens)
        with pytest.raises(TypeError):
            tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


@pytest.mark.parametrize("pad_source", ["inferred", "model", "tokenizer"])
def test_vocab_only_wordpiece_padding_precedence(tmp_path, pad_source):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[UNK]\n[CLS]\n[SEP]\na\n[PAD]\n<model-pad>\n<tokenizer-pad>\n")
    reference = BertWordPieceTokenizer(str(vocab))
    pad_token = "[PAD]"
    if pad_source in ("model", "tokenizer"):
        pad_token = "<model-pad>"
        (tmp_path / "config.json").write_text(
            json.dumps({"pad_token_id": reference.token_to_id(pad_token)})
        )
    if pad_source == "tokenizer":
        pad_token = "<tokenizer-pad>"
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"pad_token": pad_token})
        )
    reference.enable_padding(
        pad_id=reference.token_to_id(pad_token), pad_token=pad_token
    )
    texts = ["a", ""]
    expected = reference.encode_batch(texts)
    assert load(tmp_path)(texts, padding=True) == {
        "input_ids": [row.ids for row in expected],
        "attention_mask": [row.attention_mask for row in expected],
    }


@pytest.mark.parametrize(
    ("model_pad_id", "has_pad_piece", "config_pad_id", "expected_pad_id"),
    [(-1, False, None, 0), (-1, True, None, 4), (4, True, None, 4), (4, True, 5, 5)],
)
def test_sentencepiece_only_padding_precedence(
    tmp_path, model_pad_id, has_pad_piece, config_pad_id, expected_pad_id
):
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.trainer_spec.pad_id = model_pad_id
    proto.normalizer_spec.add_dummy_prefix = False
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    proto.pieces.add(piece="<s>", type=CONTROL)
    proto.pieces.add(piece="</s>", type=CONTROL)
    proto.pieces.add(piece="a", type=NORMAL)
    if has_pad_piece:
        proto.pieces.add(piece="<pad>", type=CONTROL)
    proto.pieces.add(piece="<model-pad>", type=CONTROL)
    (tmp_path / "spiece.model").write_bytes(proto.SerializeToString())
    if config_pad_id is not None:
        (tmp_path / "config.json").write_text(
            json.dumps({"pad_token_id": config_pad_id})
        )

    assert load(tmp_path)(["a", ""], padding=True) == {
        "input_ids": [[3], [expected_pad_id]],
        "attention_mask": [[1], [0]],
    }


@pytest.mark.parametrize("tensor_kind", ["numpy", "torch"])
def test_sentencepiece_decode_round_trips_batch_rows(tmp_path, tensor_kind):
    pytest.importorskip("numpy")
    sentencepiece = pytest.importorskip("sentencepiece")
    torch = pytest.importorskip("torch") if tensor_kind == "torch" else None
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.normalizer_spec.add_dummy_prefix = False
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    proto.pieces.add(piece="<s>", type=CONTROL)
    proto.pieces.add(piece="</s>", type=CONTROL)
    proto.pieces.add(piece="a", type=NORMAL)
    proto.pieces.add(piece="b", type=NORMAL)
    model = proto.SerializeToString()
    (tmp_path / "spiece.model").write_bytes(model)
    reference = sentencepiece.SentencePieceProcessor(model_proto=model)
    tokenizer = load(tmp_path)

    for text in ("ab", "", "x"):
        row = tokenizer(text, return_tensors="np")["input_ids"][0]
        ids = row.tolist()
        assert ids == reference.encode(text)
        if torch is not None:
            row = torch.tensor(ids, dtype=torch.int64)
        assert tokenizer.decode(row) == reference.decode(ids)
        if ids:
            assert tokenizer.decode(row[0]) == reference.decode(ids[0])


def test_sentencepiece_checkpoint_accepts_decode_iterators_after_pickle(tmp_path):
    reference = pytest.importorskip("sentencepiece")
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.normalizer_spec.add_dummy_prefix = False
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    proto.pieces.add(piece="<s>", type=CONTROL)
    proto.pieces.add(piece="</s>", type=CONTROL)
    proto.pieces.add(piece="a", type=NORMAL)
    proto.pieces.add(piece="<pad>", type=CONTROL)
    model = proto.SerializeToString()
    (tmp_path / "spiece.model").write_bytes(model)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": True, "add_eos_token": True, "pad_token": "<pad>"})
    )
    processor = reference.SentencePieceProcessor(model_proto=model)
    tokenizer = load(tmp_path)

    for loaded in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        for ids in loaded(["aaa", "a", ""], padding=True)["input_ids"]:
            for skip in (False, True):
                assert loaded.decode(
                    (value for value in ids), skip_special_tokens=skip
                ) == (processor.decode(ids))


def test_batch_uses_saved_padding_multiple_and_skips_named_boundaries(tmp_path):
    ref = _wordpiece(tmp_path, {"cls_token": "[CLS]", "sep_token": "[SEP]"})
    ref.post_processor = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    ref.enable_padding(pad_id=5, pad_token="[PAD]", pad_to_multiple_of=4)
    ref.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    texts = ["a a a", "a"]
    expected = ref.encode_batch(texts)
    result = tokenizer(texts, padding=True)
    assert result["input_ids"] == [row.ids for row in expected]
    assert result["attention_mask"] == [row.attention_mask for row in expected]
    assert tokenizer.decode(tokenizer.encode("a"), skip_special_tokens=True) == "a"


@pytest.mark.parametrize("threads", [0, 1, 3])
@pytest.mark.parametrize("saved_processor", [False, True])
def test_serialized_checkpoint_batches_respect_workers_and_saved_processing(
    tmp_path, monkeypatch, threads, saved_processor
):
    from concurrent.futures import ThreadPoolExecutor

    from tokenicer.engines import _batch

    path = tmp_path / "tokenizer.json"
    reference = _wordpiece(tmp_path)
    # Force the saved backend even when no post-processor is present.
    reference.pre_tokenizer = pre_tokenizers.Whitespace()
    if saved_processor:
        reference.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 3), ("[SEP]", 4)]
        )
    reference.save(str(path))
    if not saved_processor:
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "bos_token": "[CLS]",
                    "eos_token": "[SEP]",
                    "add_bos_token": True,
                    "add_eos_token": True,
                }
            ),
            encoding="utf-8",
        )
        reference.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 3), ("[SEP]", 4)]
        )

    tokenizer = load(tmp_path, runtime=RuntimeConfig(threads=threads))
    backend = tokenizer._backend
    workers = []

    def record_executor(max_workers):
        workers.append(max_workers)
        return ThreadPoolExecutor(max_workers=max_workers)

    monkeypatch.setattr(_batch, "ThreadPoolExecutor", record_executor)

    assert tokenizer(["a"])["input_ids"] == [reference.encode("a").ids]
    assert not workers
    texts = ["a", "b a a b", "界 a b 界", "", "a b", " a b "] * 12
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert tokenizer(texts)["input_ids"] == expected
    assert workers == ([3] if threads == 3 else [])
    workers.clear()

    reference.enable_truncation(max_length=4)
    reference.enable_padding(length=4, pad_id=0, pad_token="[UNK]")
    expected = reference.encode_batch(texts)
    assert tokenizer(texts, truncation=True, padding="max_length", max_length=4) == {
        "input_ids": [row.ids for row in expected],
        "attention_mask": [row.attention_mask for row in expected],
    }
    assert workers == ([3] if threads == 3 else [])
    assert tokenizer([]) == {"input_ids": [], "attention_mask": []}
    assert backend._backend.truncation is None
    assert backend._backend.padding is None


def test_serialized_batch_can_share_a_checkpoint_across_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    reference = _wordpiece(tmp_path)
    reference.pre_tokenizer = pre_tokenizers.Whitespace()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    batch = ["a", "b a b", "界 a", "", "a b", " a b "] * 12
    expected = [row.ids for row in reference.encode_batch(batch)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(tokenizer, [batch] * 8))
    assert [result["input_ids"] for result in results] == [expected] * 8


def test_serialized_batch_reports_the_first_input_failure(tmp_path):
    reference = Tokenizer(models.WordPiece({"a": 0}, unk_token="[UNK]"))
    reference.pre_tokenizer = pre_tokenizers.Whitespace()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    # Preserve scalar input order even if later rows also fail.
    with pytest.raises(Exception, match="Missing.*token from the vocabulary"):
        tokenizer(["unknown", "\ud800"] + ["a"] * 62)
    with pytest.raises(TypeError):
        tokenizer([("a", "a")] + ["a"] * 63)


def test_checkpoint_batch_uses_configured_bpe_batch_path(tmp_path, monkeypatch):
    vocabulary = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocabulary, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path, runtime=RuntimeConfig(threads=3))
    backend = tokenizer._backend
    batch = backend.encode_ordinary_batch
    calls = []

    def spy(texts, *, threads=None):
        calls.append(threads)
        return batch(texts, threads=threads)

    monkeypatch.setattr(backend, "encode_ordinary_batch", spy)
    texts = ["a", "ab", ""]
    assert tokenizer(texts)["input_ids"] == [
        row.ids for row in reference.encode_batch(texts)
    ]
    assert calls == [3]


@pytest.mark.parametrize(
    ("threads", "length", "batched"),
    [(0, 512 << 10, True), (4, 64 << 10, True), (1, 512 << 10, False), (4, 16, False)],
)
def test_checkpoint_single_bpe_row_uses_parallel_batch_when_eligible(
    tmp_path, monkeypatch, threads, length, batched
):
    vocabulary = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocabulary, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path, runtime=RuntimeConfig(threads=threads))
    backend = tokenizer._backend
    if backend._native_encoder is None or not backend._native_scan_is_linear:
        pytest.skip("needs a native BPE engine with linear scanning")
    batch = backend.encode_ordinary_batch
    calls = []

    def spy(texts, *, threads=None):
        calls.append(threads)
        return batch(texts, threads=threads)

    monkeypatch.setattr(backend, "encode_ordinary_batch", spy)
    text = "a " * (length // 2)
    assert tokenizer([text])["input_ids"] == [reference.encode(text).ids]
    assert calls == ([threads] if batched else [])


def test_sentencepiece_batch_thread_options(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tokenicer import EngineConfig, SentencePieceProcessor
    from tokenicer.engines import _batch
    from tokenicer.engines.sentencepiece_model_pb2 import NORMAL, UNKNOWN, ModelProto

    proto = ModelProto()
    proto.pieces.add(piece="<unk>", type=UNKNOWN, score=-1)
    proto.pieces.add(piece="▁", type=NORMAL, score=-1)
    proto.pieces.add(piece="a", type=NORMAL, score=-1)
    model = tmp_path / "tokenizer.model"
    model.write_bytes(proto.SerializeToString())
    runtime = RuntimeConfig(threads=2)
    processor = SentencePieceProcessor(
        model_file=model, runtime=runtime, engine_config=EngineConfig(jit=False)
    )
    workers = []

    def record_executor(max_workers):
        workers.append(max_workers)
        return ThreadPoolExecutor(max_workers=max_workers)

    monkeypatch.setattr(_batch, "ThreadPoolExecutor", record_executor)

    texts = ["a", "aa"]
    ids = [[1, 2], [1, 2, 2]]
    assert load(tmp_path, runtime=runtime)(texts)["input_ids"] == ids
    assert workers == [2]

    batches = ((processor.encode, texts, ids), (processor.decode, ids, texts))
    for call, items, expected in batches:
        workers.clear()
        assert call(items, threads=None) == expected
        assert workers == [2]
        workers.clear()
        assert call(items, threads=1) == expected
        assert call(items, threads=0) == expected
        assert workers == []
        with pytest.raises(ValueError, match="threads must be >= 0"):
            call(items, threads=-1)
        with pytest.raises(TypeError, match="threads must be an int"):
            call(items, threads=True)


@pytest.mark.parametrize("side", ["left", "right"])
def test_numpy_padding_writes_directly_to_arrays(tmp_path, monkeypatch, side):
    np = pytest.importorskip("numpy")
    reference = _wordpiece(tmp_path)
    reference.enable_padding(direction=side, length=128, pad_id=5, pad_token="[PAD]")
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    texts = ["", "a b", "a"]
    expected = reference.encode_batch(texts)
    asarray = np.asarray

    def reject_padded_lists(value, *args, **kwargs):
        if isinstance(value, list) and value and isinstance(value[0], list):
            assert len(value[0]) < 128
        return asarray(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", reject_padded_lists)
        result = tokenizer(texts, padding="max_length", return_tensors="np")
    for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask")):
        assert result[key].dtype == np.int64
        assert result[key].tolist() == [getattr(row, attr) for row in expected]
    with pytest.raises(ValueError):
        tokenizer(texts, padding="max_length", max_length=1, return_tensors="np")


@pytest.mark.parametrize("side", ["left", "right"])
def test_short_numpy_masks_follow_lengths_even_for_pad_ids(tmp_path, monkeypatch, side):
    np = pytest.importorskip("numpy")
    reference = _wordpiece(tmp_path)
    reference.enable_padding(direction=side, pad_id=1, pad_token="a")
    reference.save(str(tmp_path / "tokenizer.json"))
    texts = ["a", "", "a a", "b a a"] * 32
    expected = reference.encode_batch(texts)
    tokenizer = load(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(
            np, "zeros", lambda *a, **kw: pytest.fail("zero-filled short mask")
        )
        result = tokenizer(texts, padding=True, return_tensors="np")
    for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask")):
        assert result[key].dtype == np.int64
        assert result[key].tolist() == [getattr(row, attr) for row in expected]


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("width", [4, 63, 64, 128])
def test_list_padding_owns_each_row(tmp_path, side, width):
    reference = _wordpiece(tmp_path)
    reference.enable_padding(direction=side, length=width, pad_id=5, pad_token="[PAD]")
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    texts = ["", "a", "a", "a b", "a " * width, "a " * (width + 1)]
    expected = reference.encode_batch(texts)
    result = tokenizer(texts, padding="max_length")
    for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask")):
        assert result[key] == [getattr(row, attr) for row in expected]
        result[key][1].clear()
        assert result[key][2] == getattr(expected[2], attr)
