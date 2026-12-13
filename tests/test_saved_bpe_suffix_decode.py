# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models

from tokenicer import EngineConfig, load
from tokenicer.engines._jit import native


def _checkpoint(tmp_path, vocab, suffix="</w>"):
    reference = Tokenizer(models.BPE(vocab, []))
    reference.decoder = decoders.BPEDecoder(suffix=suffix)
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    return path, reference


def test_saved_bpe_decoder_uses_native_reconstruction(tmp_path, monkeypatch):
    if native(EngineConfig()) is None:
        pytest.skip("native decoder unavailable")

    path, reference = _checkpoint(
        tmp_path, {"a</w>": 0, "b": 1, "</w>": 2, "c </w>": 3, "é</w>": 4}
    )
    reference.add_special_tokens([AddedToken("<special></w>", special=True)])
    reference.save(str(path))
    special = reference.token_to_id("<special></w>")
    actual = load(path)

    def unexpected_python(*_args, **_kwargs):
        pytest.fail("Eligible saved BPE IDs used the Python reconstruction path")

    monkeypatch.setattr(
        actual._backend._backend, "_decode_saved_pieces", unexpected_python
    )
    rows = [
        [],
        [0],
        [0, 1],
        [0, 2],
        [0, 3],
        [0, 4, special],
        [0, 999],
        [0, 999, special],
        [special, 3, 999],
    ]
    for row in rows:
        for skip in (False, True):
            expected = reference.decode(row, skip_special_tokens=skip)
            assert actual.decode(row, skip_special_tokens=skip) == expected
            assert actual.decode(iter(row), skip_special_tokens=skip) == expected


@pytest.mark.parametrize(
    "piece,suffix",
    [
        ("", "</w>"),
        ("a\x00", "</w>"),
        ("middle</w>piece", "</w>"),
        ("repeat</w></w>", "</w>"),
        ("aaa", "aa"),
    ],
)
def test_saved_bpe_decoder_keeps_ambiguous_marker_spellings(tmp_path, piece, suffix):
    path, reference = _checkpoint(tmp_path, {"a" + suffix: 0, piece: 1, "z": 2}, suffix)
    actual = load(path)
    assert getattr(actual._backend._backend, "_bpe_suffix_decoder", None) is None
    for row in ([0, 1], [0, 1, 2], [1, 0], [1]):
        assert actual.decode(row) == reference.decode(row, skip_special_tokens=False)


def test_saved_bpe_decoder_uses_the_reconstructed_row_snapshot(tmp_path, monkeypatch):
    backend = native(EngineConfig())
    if backend is None or not hasattr(backend.Encoder, "_try_decode_compact"):
        pytest.skip("native compact decoder unavailable")

    path, _ = _checkpoint(tmp_path, {"a</w>": 0, "b": 1})
    actual = load(path)
    graph = actual._backend._backend
    decoder = graph._bpe_suffix_decoder

    class MutableInput:
        def _try_decode_compact(self, ids):
            decoded = decoder._try_decode_compact(ids)
            # The caller can edit the list after native decoding releases it.
            ids[-1] = 1
            return decoded

    monkeypatch.setattr(graph, "_bpe_suffix_decoder", MutableInput())
    row = [0]
    assert actual.decode(row) == "a"
    assert row == [1]
