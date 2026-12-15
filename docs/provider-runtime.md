# Provider runtime helpers

Downstream tokenizer providers can use Tokenicer's runtime state and asset
helpers without reimplementing tokenizer behavior. These modules are
framework-neutral: they do not import `transformers` or `tokenizers`.

## Saved-graph encoding

`tokenicer.runtime.SavedGraphEncoder` verifies a checkpoint's saved graph
against a provider's own encoder before reusing it. Verification covers probe
rows and the triggering row; provider vocabulary mutations retire the
snapshot.

```python
from tokenicer.runtime import SavedGraphEncoder

encoder = SavedGraphEncoder()
ids = encoder.calibration_encode_ids(provider_tokenizer, text, add_special_tokens=False)
plain_ids = encoder.plain_encode_ids(provider_tokenizer, text)
```

The provider tokenizer only needs the fast-tokenizer shape used by
`SavedGraphEncoder`: a `_tokenizer` backend exposing `to_str`, `encode`,
`get_vocab_size`, and `get_added_tokens_decoder`. Set
`_retire_saved_graph_on_token_mutation = True` on providers that retire the
snapshot before public vocabulary changes.

## Native decode state

`tokenicer.runtime` also provides the state objects used by providers for
compact native decode:

- `_OwnedDecode`, `_DecodeVocabulary`, and `_native_decoder_builder` for
  ByteLevel BPE decode.
- `_OwnedByteFallbackDecode` and `owned_byte_fallback_decode` for Metaspace
  ByteFallback graphs, including legacy `Metaspace` + `ByteFallback` graphs
  and vocabulary-volume gating.
- `_OwnedDelimiterDecode` and `owned_delimiter_decode` for BPE suffix and
  XGLM Metaspace boundaries.
- `_OwnedFuseDecode` and `owned_fuse_decode` for Unigram graphs with a `Fuse`
  decoder.
- `OwnedQwenDecode` for scalar ASCII calibration rows on Qwen ByteLevel BPE
  graphs.

`_native_decoder_builder()` returns the compact decoder path on CPython
3.13/3.14 and adapts the generic `decode_str` entry point through
`_ScalarDecode` on CPython 3.12.

The backend is duck-typed. Pass `builders=None` to explicitly disable native
ByteFallback construction, or `calibration_builder=None` to disable Qwen
calibration encoding.

## Asset and metadata helpers

`tokenicer.local_asset` provides:

- `serialized_graph_profile(path)` to identify `qwen` and
  `classic_bytelevel` saved graphs.
- `bind_bytelevel_bpe(vocabulary, ranks, byte_decoder)` to bind exact
  pair-ranked encode and ByteLevel decode tables for legacy assets.
- `fast_tokenizer_file(files, compatibility=...)` to choose the newest
  compatible versioned tokenizer graph.
- `prepare_serialized_tokenizer_file(source, cache_dir=None)` to cache a
  normalized copy of legacy Metaspace graphs without modifying the source.
- `normalize_legacy_metaspace(metadata)` for in-place graph normalization.
- `named_special_tokens(config)` to read named special-token spellings from
  checkpoint metadata.
- `copy_assets(assets, directory, prefix=None)` to save named tokenizer assets
  alongside a provider.

`tokenicer.metadata.special_token_overrides()` computes special-token
overrides from checkpoint metadata with caller values taking precedence.

`tokenicer.bytelevel` exposes `bytes_to_unicode()`, `get_pairs()`, and
`decode_mixed_bytelevel_tokens()` for ByteLevel BPE providers and Python
fallbacks.

`tokenicer.legacy_bpe` exposes `EndOfWordBPE`, `NativeWordBPE`, and
`native_bpe_decoder()` for legacy vocabulary files that predate serialized
tokenizer graphs.

`tokenicer.legacy_japanese` exposes `JapaneseVocabulary` for the released
ABEJA GPT-NeoX-Japanese `vocab.txt` + `emoji.json` layout, including
comma-aliased vocabulary entries, emoji matching, byte-fallback tokens, and
native decode tables.

`tokenicer.legacy_moses` exposes `moses_normalize()`, `moses_tokenize()`,
`moses_detokenize()`, `moses_tools()`, and `MosesBPE` for legacy
`vocab.json`/`merges.txt` Moses tokenizers. The optional `sacremoses`
dependency is imported only when a Moses helper is called.

`tokenicer.legacy_sentencepiece` exposes literal decode helpers for providers
that use a SentencePiece model directly:

- `literal_decode_model(processor)` returns the serialized model bytes and its
  pieces when no denormalizer is configured.
- `literal_piece_types(processor)` returns the model bytes and a mask of pieces
  eligible for literal decode.
- `literal_piece_ids(processor, spellings)` maps allowed ordinary piece
  spellings to their SentencePiece IDs.
- `literal_token_ids()`, `literal_decode_ids()`, `literal_decode_tokens()`, and
  `literal_decode_spellings()` select and decode ordinary IDs while rejecting
  added, special, or reloaded-model cases.
- `sentencepiece_bpe_merges()` builds the ordered BPE merge list used by
  SentencePiece-to-BPE compatibility conversions.

`tokenicer.legacy_text` exposes `is_clean_character()`,
`clean_control_characters()`, `extra_space_keep_mask()`,
`collapse_extra_spaces()`, and `roformer_spans()` for legacy BERT-family and
RoFormer providers.

`tokenicer.legacy_bpe` also exposes `ctrl_words()` and
`blenderbot_small_words()` for the original CTRL and Blenderbot Small word
rules. `tokenicer.legacy_moses` adds `biogpt_words()`, `xlm_words()`, and
`xlm_japanese_tokenizer()` for the released BioGPT and XLM tokenizers.

`tokenicer.legacy_translation` exposes `split_language_prefix()` for Marian
`>>lang<<` prefixes and `normalize_language_code()` for PLBART language codes.

## Chat template integration

`tokenicer.chat.render_chat_result()` returns the tokenizer's raw
`apply_chat_template()` result so providers can preserve structured batches.
An optional `eligibility(tokenizer, options)` callback can veto the compiled
simple-template fast path while leaving the provider's method authoritative.
`render_chat()` and `encode_chat()` accept `compile_template` as an alias for
`compile`.
