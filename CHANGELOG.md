# Changelog

## Unreleased

- Reuse boundary IDs when checking single-message chat layouts.

- Encode a single eligible Unicode body directly with leading or trailing markers.

- Reuse native token lists when adding markers around short span sequences.

- Reuse the raw marker eligibility check throughout each encode call.

- Encode eligible Unicode chat turns directly after normalizing the message body.

- Reuse the standalone newline encoding for single ASCII chat turns.

- Resolve fixed-boundary marker IDs at load time and reuse matched text during splitting.

- Skip span cache setup for short ASCII chat turns ending in a newline.

- Reuse ASCII marker text when decoding the interior of multi-turn chats.

- Decode ASCII boundary markers with one lookup per marker.

- Avoid a redundant compact decode for chat turns ending in a marker and newline.

- Avoid repeated normalization and native eligibility checks in ASCII chats.

## 0.1.20

- Reduce splitting overhead for delimited markers with fixed boundaries.

- Speed up short ASCII input containing raw chat markers.

## 0.1.19

- Preserve the saved normalization and decoder stages when loading Parakeet CTC tokenizer graphs for OmniASR.
- Support SentencePiece character models, including the original SpeechT5 tokenizer. The C ABI advances to version 16 and accepts `TOKENICER_SP_CHAR`.
- Skip added-token splitting for short markup without a matching marker prefix.
- Skip redundant boundary processing for single inputs without configured boundaries.

## 0.1.18

- Add the model compatibility layer for checkpoint tokenizer loading, conversion, encode/decode, and chat templating. It can consume an integrating runtime's checkpoint asset policy.

- Reduce marker scanning overhead on long ByteLevel model prefixes.

## 0.1.17

- Add the framework-neutral Wav2Vec2 character CTC tokenizer provider.

- Skip model-only blocks between ASCII markers when decoding long chats.

- Speed up ByteLevel decoding across newline-separated chat turns.

- Reuse verified ByteLevel newline IDs after ASCII chat markers.

- Reduce decoding overhead for ASCII markers and newline-terminated chat turns.

- Skip empty model spans when decoding isolated ASCII chat markers.

- Build short list attention masks from a bounded per-batch template.

- Reduce temporary list allocations when padding wide batches.

- Generate short padded NumPy attention masks in one comparison per batch.

- Build padded NumPy batches directly in int64 arrays.

- Avoid copying batch rows that already fit the truncation limit.

## 0.1.16

- Skip redundant boundary processing and padding copies in batch encoding.

- Reduce encoding overhead for saved graphs with identity post-processing.

- Decode eligible unfiltered ID lists and tuples directly through the saved graph’s compact decoder.

- Reduce decode overhead for saved graphs when skipping special tokens.

- Support adjacent string literals in chat-template expressions, call arguments,
  filters, and conditions by concatenating them as Jinja2 does.

## 0.1.15

- Reduce forwarding overhead for unfiltered saved-graph decoding.

- Reuse the private row snapshot for long prefixes before late ASCII markers in saved ByteLevel graphs.

- Skip verified model prefixes when scanning saved ByteLevel rows for ASCII markers.

- Avoid copying long model suffixes after early ASCII markers in saved ByteLevel graphs.

- Speed up saved ByteLevel decoding when a long model prefix precedes an internal ASCII marker.

- Decode a compact suffix directly after the first internal ASCII marker in saved ByteLevel graphs.

- Speed up saved ByteLevel decoding when a retained ASCII marker precedes the final model ID.

- Speed up saved ByteLevel decoding across internal ASCII markers.

- Speed up saved ByteLevel decoding with a retained ASCII marker at either or both ends.

- Reduce marker lookup overhead on short mixed Unicode inputs in saved ByteLevel graphs.

- Encode plain ASCII directly in eligible saved ByteLevel graphs.

- Reuse short alternating chat fragments within a single native BPE encode call.

- Skip unnecessary added-token searches when encoding long markup and code in saved graphs.

- Speed up encoding around delimited added tokens in saved graphs.

- Reduce saved graph decode overhead for short lists, especially when skipping special tokens.

- Speed up saved added-token matching when no whitespace or word-boundary flags apply.

- Reduce encoding overhead between raw added tokens in saved native BPE graphs.

- Speed up saved ByteLevel BPE decoding when retaining ASCII added tokens.

- Accelerate Unicode compatibility checks for saved Qwen tokenizers on
  hosts whose character categories differ from the checkpoint.

- Return content IDs directly for saved graphs with identity post-processing
  and no active truncation or padding. Resolve compact decode support when
  building the graph to reduce overhead on short rows.

- Match bounded, delimiter-based chat markers directly in saved graphs.
  Decode ByteLevel rows containing added IDs without first retrying the
  entire row against the model vocabulary.

- Encode eligible saved ByteLevel spans without building intermediate split
  lists. Speed up unfiltered decoding of rows containing added token IDs.

- Skip saved added-token searches when their shared initial is absent.

- Enable compact list and tuple decoding on supported little-endian CPython
  3.12 builds. Saved ByteLevel tests check filtered and unfiltered rows.

- Decode saved WordPiece rows natively, including first-token surface offsets,
  unknown IDs, and special-token filtering, without building a Python ID list.
  The C ABI gains `decode_wordpiece` in ABI v15.
- Document that `tokenizer_config.json` `add_bos_token` / `add_eos_token`
  flags apply to serialized ByteLevel checkpoints and add regression coverage
  for DeepSeek-style graphs.
- Match saved empty-literal Replace pre-tokenization: repeat the leading
  replacement only for pre-tokenizer graphs containing ByteLevel, and keep a
  single leading replacement for WhitespaceSplit, Digits, and other
  non-ByteLevel stages.
- Run qualified saved Qwen4 BPE spans through the C scanner with exact-only pieces enabled.

- Decode saved Metaspace `never` and ByteFallback graphs such as XVERSE in C.
- Reduce native Unigram trie construction memory by growing its edge table with the number of distinct prefixes.
- Decode every saved Unigram vocabulary ID when multiple rows share a token spelling.
- Keep compact decoding available for vocabularies with long token spellings, including GPT-NeoX and BLOOM.
- Build native ByteLevel decode tables faster by converting each vocabulary piece through the character-map codec.
- Build native ByteFallback decode tables in one vocabulary pass.
- Normalize nonempty literal Replace patterns directly, avoiding a regex match allocation for every occurrence.
- Preserve published Kimi BPE splits on system PCRE2 builds with different Unicode categories.
- Add ABI v11 guarded BPE encoder creation with two regex patterns and one shared vocabulary table. The existing ABI prefix is unchanged.
- Load saved graphs whose ordered literal Split alternatives exceed PCRE2's pattern-size limit, including exported Persimmon fast tokenizers.
- Match Unicode White_Space and the Han script in the published Kimi rank-file pattern.
- Filter saved ByteLevel, Fuse, and ByteFallback special IDs during compact native decode without copying the vocabulary. ABI v10 exposes the same optional skip bitset to C consumers.
- Add ABI v9 ordinary BPE encoding with native Unicode character offsets. The existing ABI prefix is unchanged.
- Add ABI v8 ordinary BPE encoding with raw byte offsets and pre-tokenizer piece indices. The existing ABI prefix is unchanged.
- Skip the Unicode 9 assigned-range scan for already-NFC text in saved graphs.
- Match Unicode word boundaries for saved `single_word` added tokens, including superscript numbers and enclosed letters.
- Match saved `Whitespace` and `WhitespaceSplit` Unicode properties on bundled and older system PCRE2.
- Preserve the reference mark sets for saved BERT normalization and `StripAccents`.
- Normalize saved BERT ASCII inputs using bulk string cleanup and lowercasing.
- Preserve adjacent saved added tokens and their offsets when `rstrip` consumes whitespace at the start of the next match.
- Insert one replacement per boundary for a top-level saved empty-literal Replace without a pre-tokenizer.
- Decode compact saved ByteLevel token lists without a separate Python validation pass when no special-token filtering is needed.
- Use Unicode White_Space for saved regex escapes and run exact Qwen splits natively on Unicode text.
- Run saved Qwen2.5 and Qwen3 spans through the native scanner on older system PCRE2 when their characters have the same letter and number categories as the saved graph.
- Use the native scanner for the marks-aware Qwen3.5 split. On older system PCRE2, qualify Unicode spans and structured offsets against the saved letter, mark, and number categories.
- Preserve saved split boundaries in DeepSeek V4-style BPE and keep native encoding available on older system PCRE2 builds, including macOS PCRE2 10.42.
- Run native BPE per piece for eligible saved byte-level BPE graphs.
- Validate saved ByteLevel BPE ranks in the native encoder during startup. ABI v13 appends the split validator.
- Run native pre-tokenization and BPE for eligible saved ByteLevel and
  individual-digit ByteLevel spans.
- Add character offsets and sequence metadata to the explicit saved ByteLevel
  adapter for qualified raw and pre-tokenized inputs.
- Support offsets and sequence metadata for exact saved Qwen ByteLevel splits
  when normalization preserves the source text.
- Project supported NFC contractions and canonical substitutions back to their
  source offsets in saved Qwen graphs.
- Project reordered and expanded NFC text to source offsets in saved Qwen
  graphs while limiting remapping to changed spans between shared whitespace.
- Accept pass-through templates in saved ByteLevel alignment, including the
  effective Qwen3-Omni tokenizer graph.
- Preserve single-row offsets with saved `BatchLongest` padding when no padding
  multiple is configured, including Granite Docling.
- Return saved ByteLevel offsets and masks for ordered templates with
  single-token special slots, including Whisper.
- Decode saved ByteLevel graphs using the native byte reconstruction table.
- Reduce native vocabulary lookup probes for short token keys with shared prefixes, including WordPiece continuations.
- Decode eligible saved end-of-word BPE pieces with native reconstruction, preserving the final marker rule.
- Restore standalone loading of the original Salesforce CTRL vocabulary and pair-ranked BPE merges.
- Use the native BPE encoder and decoder for eligible saved Qwen graphs. Preserve saved normalization and added-token rules.
- Reduce cold load time and peak memory for eligible saved BPE graphs by constructing the Python merge table only when the native table is unavailable.
- Speed up saved BPE merge validation and short Python BPE encoding by compacting the active merge boundaries with built-in list operations.
- Allow explicit Qwen2 and Dream vocabulary and merge loads to require native BPE.
- Load Qwen4 checkpoints from their published tokenizer-compat graph.
- Use native whole-span pre-tokenization for Qwen4 with exact vocabulary-only matches.
- Add ABI v7 whole-piece BPE vocabulary entries. The existing ABI prefix is unchanged.
- Use native SentencePiece decode for sequences of known piece spellings.
- Run greedy WordPiece segmentation through the native vocabulary engine for saved WordPiece graphs (C ABI v5).
- Decode saved WordPiece graphs with native token surfaces, preserving first-token spacing, continuation handling, and cleanup.
- Run saved Unigram segmentation in C with double-precision scores and saved unknown and byte-fallback rules. C consumers can use the new encoder through ABI v5.
- Fuse saved Unigram literal ASCII MergedWithNext splitting and segmentation in C, including the published OmniASR LLM tokenizer (ABI v12).
- Support native saved Unigram character alignment for singular Fuyu-style graphs, including byte-fallback ranges and template metadata (ABI v14).
- Preserve source offsets and word IDs in saved Persimmon-style Unigram graphs with first-only Metaspace and an isolated literal Split.
- Decode saved Unigram Fuse and compatible Metaspace graphs natively. Metaspace removes every replacement marker in the first retained token when the saved prepend scheme is enabled.

- Reduce memory pressure during concurrent BPE string decode by using CPython’s strict UTF-8 conversion for valid output and retrying malformed output with replacement.
- Keep saved ByteLevel decode native for model spans when the row includes added tokens.
- Reject non-UTF-8 subjects before the pre-tokenizer runs. PCRE2's JIT match
  does not validate UTF-8, so a C-ABI `encode` of truncated or overlong bytes
  could read past the subject. PyPcre ABI v3 (0.9.x) validates the subject in
  `for_each_match`; when an older ABI is bound, Tokenicer validates it first.
  `encode` and `encode_batch` now return `-2` for invalid UTF-8 in either
  case; `encode_single_piece` still accepts arbitrary bytes.
- Harden the SentencePiece normalizer, heap growth, and resegment stack against
  oversized counts, and check thread-local key creation instead of using an
  uninitialized `pthread_key_t`.
- Run legacy Salesforce CTRL split, pair-ranked segmentation, and byte reconstruction in native code.
- Add ABI v6 pair-ranked BPE creation, destruction, segmentation, and UTF-8 encoding. The existing ABI prefix is unchanged.
- Run native pair-ranked segmentation for eligible saved end-of-word BPE graphs, including OpenAI GPT.
- Batch greedy WordPiece segmentation in native code for lean BERT checkpoint and vocabulary-only loads, with faster ASCII cleanup and pre-tokenization.
- Reconstruct lean BERT checkpoint WordPiece decode text in native code using a lazily built table for first and subsequent token forms.
- Defer the native WordPiece table on short cold decode requests.

## 0.1.14

- Parse and render a trailing `**mapping` call argument, as in
  `dict(schema.d, **{k: v})`. The official DeepSeek V4.1 Flash chat templates
  (1017 and 1214) use it and were rejected. The operand must be a JSON object
  with string keys; call-target rules are unchanged. Filters and tests still
  reject `**`.
- Report why a template is rejected: `Unsupported` now carries `reason`,
  `line`, `column`, and `source_line`, and its message points at the
  offending construct. Unknown filters and tests are located at their name.
- Name the target and the allowed callables when a template calls a value
  that is not callable. Calling a JSON object now raises this `TemplateError`
  instead of an unhashable-type `TypeError`.
- The parsed call node gains a fifth element, the list of `**` operands:
  `("call", target, args, kwargs, unpack)`. Code that unpacks call nodes by
  position must accept it.

## 0.1.12

- Add framework-neutral `tokenicer.legacy_sentencepiece` helpers for literal
  SentencePiece decode tables, native literal ID decode, and ordered BPE merge
  generation.
- Add `tokenicer.legacy_text` helpers for control-character cleanup, legacy
  extra-space normalization, and RoFormer word spans.
- Add CTRL and Blenderbot Small word splitting to `tokenicer.legacy_bpe`, and
  BioGPT/XLM language word splitting to `tokenicer.legacy_moses`.
- Add `tokenicer.legacy_translation` helpers for Marian language prefixes and
  PLBART language codes.

## 0.1.11

- Add framework-neutral `tokenicer.legacy_japanese` helpers for the ABEJA
  GPT-NeoX-Japanese vocabulary, emoji table, byte fallback, and native decode
  table.
- Add framework-neutral `tokenicer.legacy_moses` helpers for legacy Moses
  tokenization and `vocab.json`/`merges.txt` word BPE.
- Expose `named_special_tokens()` and `copy_assets()` from
  `tokenicer.local_asset`.

## 0.1.10

- Add framework-neutral `tokenicer.legacy_bpe` helpers for end-of-word pair-ranked
  BPE assets and native decode tables.
- Expose `owned_fuse_decode` for Unigram `Fuse` graphs and accept legacy
  `Metaspace` + `ByteFallback` graphs in `owned_byte_fallback_decode`.

## 0.1.9

- Adapt Tokenicer's `Encoder.decode_str` entry point to the compact decoder
  protocol on CPython 3.12, so providers can use native ByteLevel decoding
  before the CPython 3.13 vectorcall entry points exist.

## 0.1.8

- Add framework-neutral provider runtime helpers for saved-graph encoding,
  owned ByteLevel, ByteFallback, delimiter and Qwen decode state, graph
  qualification, special-token metadata, ByteLevel BPE tables and mixed
  added-token decoding, versioned graph selection, legacy Metaspace cache
  preparation, and raw chat-template results.

## 0.1.7

- Load saved graphs whose ordered literal `Split` alternatives exceed PCRE2's
  pattern-size limit through an ordered lookup instead of a compiled pattern.
  Exported Persimmon fast tokenizers now encode natively: an 8 KiB multilingual
  row drops from 687 ms to 1.43 ms in GPT-QModel's qualification probe.
- Decode every saved Unigram vocabulary ID when several rows share a token
  spelling, and build the native trie with less peak memory. Fuyu's exported
  tokenizer now encodes plain text through the native Unigram engine at
  4.3-167 us versus 16-1453 us for the Rust provider.
- Align saved Unigram pieces natively so Fuyu's metadata (offsets, masks, word
  and sequence ids) matches the reference encoding.
- Validate saved ByteLevel BPE ranks in the native encoder, and pack native
  ByteFallback decode tables in one vocabulary pass instead of rebuilding them.
- Decode saved Metaspace plus ByteFallback graphs natively.
- Use the fast scanner for saved Qwen4 exact-only BPE.
- Extend the published C ABI from v4 to v12: guarded BPE creation with shared
  vocabulary tables, raw-byte and Unicode offsets with piece indices, a
  special-ID skip bitset for compact decode, native Unigram and WordPiece
  segmentation, and whole-piece BPE entries. The existing ABI prefix is
  unchanged, so older consumers keep working.

## 0.1.6

- Support `Sequence` pre-tokenizers that stack several isolated `Split` stages
  before `ByteLevel` (DeepSeek V4). The stages fold into one equivalent PCRE2
  pattern, ordinary added tokens are matched literally, and an empty
  `Sequence` normalizer is treated as identity. DeepSeek V4 now uses the
  native engine instead of the serialized fallback, with byte-identical ids.
- Speed up large-document encode: skip the added-token regex when none of the
  token prefixes occur, and encode newline-aligned chunks through the native
  batch path with a new flat batch API. On DeepSeek V4 encode is ~1.7x faster
  than the `tokenizers` v1 sidecar at 166K chars and 1.11-1.73x from
  16K-512K chars.

## 0.1.4

- Cut peak native decode scratch from five bytes per token to three, resuming
  from the token that did not fit instead of restarting the row, and grow to
  the exact length reported by the decoder. Peak decode memory drops by about
  40% on one-byte tokens and 26% on natural-language text, with unchanged
  single-pass throughput. `decode` now reports the exact required `*out_len`
  on a `-3` short buffer (ABI version 4).

- Fuse ordinary BPE token ID reads with byte reconstruction for compact integer lists and tuples on little-endian CPython 3.13 and 3.14.

- Speed up native BPE decode with fixed-width copies for tokens up to eight bytes.

## 0.1.3

- Run the SentencePiece normalizer, BPE and unigram segmenters, and decoder in the native C engine. Remove Cython and setuptools from the runtime requirements; PyPcre 0.9.1 or newer is the only one. setuptools remains the build backend for the source distribution.
- Keep the pure-Python kernels as the fallback when the C compiler is unavailable or `EngineConfig(jit=False)` is set. The tiktoken byte-pair fallback for vocabularies the native encoder rejects now runs in pure Python.
- Add SentencePiece entry points to the C ABI (version 3). The change is additive.

## 0.1.2

- Run saved tokenizer graphs and legacy Qwen2 and Dream assets through TokeNicer's own engines. Remove Hugging Face Tokenizers from the installation and runtime.

## 0.1.1

- Grow the native BPE piece cache under pressure and retain warm entries across batches of medium and large documents.
- Reduce shared Python integer reference-count contention during concurrent encoding on free-threaded CPython.
- Decode short ordinary-token batches with one native call on CPython 3.13 and newer.
- Extend native serial decoding to typical 8 KiB batches and skip ID collection when a batch exceeds the native budget.
- Reduce native encoding cache churn across streams of medium rows and reuse more Python integers within large concurrent batches.
- Reduce UTF-8 scanner and piece-cache lookup overhead during native BPE encoding.
- Skip final ID-arena compaction and resizing for native Python encode batches that consume each row directly.
- Reduce Python integer boxing for large free-threaded encode batches by reusing small integers and separating colliding token IDs.

## 0.1.0

- Normalize sdist archives when SOURCE_DATE_EPOCH is set and use the checkout commit timestamp for release builds.

- Validate the installed source and release version before PyPI publication. Document compiler requirements for a clean PyPcre install.
- Pin Release preflights to a verified commit, serialize PyPI upload runs, and document the dependencies installed with Tokenicer.
- Run the source-distribution preflight for changes to packaged files and exercise JIT-disabled encoding in the installed smoke test.

- Preserve saved BPE decoder and added-token behavior, including ByteLevel special tokens and decoder-free graphs.
- Preserve BPE vocabulary and added-token identities when IDs or decoded bytes coincide, and skip unmapped IDs in versioned checkpoint decode.
- Resolve configured BPE token names using the saved vocabulary spelling.
- Honor the ByteLevel alphabet and normalized-special filtering in versionless saved graphs, and accept ID iterators in the serialized decoder.
- Preserve saved BPE Split token boundaries when a delimiter regex can match empty text.
- Preserve full Unicode case folding in custom BPE Split regexes and apply saved Nmt and StripAccents normalizers.
- Preserve the saved missing-symbol behavior of versionless standalone Split BPE graphs.
- Match raw added specials before normalized specials in saved BPE graphs.
- Validate the truncation budget for empty batches and honor the saved `only_second` strategy for single inputs.
- Use the graph’s saved truncation length when truncation is requested without a call-time or model limit.
- Honor explicit WordPiece role IDs and named added-token matching flags. Apply BERT decoder cleanup before joining pieces.
- Raise an error when WordPiece needs an unknown token missing from the vocabulary.
- Combine legacy BERT added-token IDs with their matching flags from checkpoint metadata.
- Preserve serialized WordPiece filtering of normalized added tokens during decode.
- Match legacy fast Llama prefix handling for compatible model-only checkpoints. Resolve SentencePiece special IDs by vocabulary name and type, preserve leading whitespace during decode, and apply denormalizer settings independently.
- Use SentencePiece model boundary IDs when requested and retain vocabulary-only BERT additional specials.
- Honor added tokens in compatible model-only non-legacy fast Llama checkpoints.
- Preserve legacy fast Llama's external added-token IDs and explicit prefix settings.
- Honor model-defined legacy fast Llama control tokens and an explicit fast class.
- Preserve model-defined non-legacy fast Llama specials and resolve added-token IDs for BERT boundary roles.
- Batch serialized checkpoint encoding while honoring explicit worker counts and call-time limits.
- Expose resolved raw SentencePiece and WordPiece boundary names to chat templates.
- Match Jinja `join`, loop metadata, macro defaults, and namespace truthiness in chat templates.
- Match Jinja rounding, iterable filters, type tests, namespace initialization, and chat loop validation.
- Match Jinja tuple expressions, operator precedence, lazy addition, implicit macro callers, and title casing.
- Match Jinja Unicode indentation and replacement values. Preserve local compiler context, fall back on unsupported templates, and force text mode for external formatters.
- Cache successful chat compilations by compiler identity and reuse unchanged small standalone template sources.
- Validate chat conversation envelopes and prompt outputs. Forward text and special-token options through external tokenizer wrappers.
- Match Jinja numeric chat indices and Unicode filter selectors, preserve safe text in string transforms, and support explicit trim characters.
- Skip reading oversized chat template files for the explicit compiler and honor the chat `tojson(ensure_ascii=...)` option.
- Preserve safe text across supported chat indexing and arithmetic operations, match namespace tests, yield filter results on demand, and accept unparenthesized test arguments.
- Preserve safe text through chat string methods and escape text introduced by safe string joins and replacements.
- Validate single-token input types, accept integer index objects when decoding token bytes, and round-trip configured special IDs outside the native 32-bit range.
- Invalidate cached native and Cython builds when `PATH` resolves a different compiler or linker.
- Resolve relative JIT tool paths from the caller's working directory and include macOS toolchain settings and executable updates in build cache keys.
- Preserve Windows separators in JIT tool commands, key Cython caches by MSVC settings, and retain fallback when compiler diagnostics use a different encoding.
- Resolve GCC-compatible compiler search paths before JIT builds and include them in cache keys.
- Preserve literal double quotes in Windows JIT compiler options.
- Include compilers launched through explicit wrapper commands in JIT cache keys.
- Rebuild unreadable cached JIT extensions under the cache lock before falling back.
- Retry native initialization after compiler settings, search paths, or the native module override change.

- Ship the changelog, documentation linked by the README, and native-engine diagrams in the source distribution.
- Fix the benchmark guide link in source archives.
- Use absolute banner and documentation links in the README displayed on PyPI.
- Prefer versioned tokenizer graphs over sibling vocabularies and model files. Preserve saved Split and Replace behavior, including unknown symbols in sparse BPE vocabularies.
- Apply serialized post-processors once and preserve repeated or empty input slots with special tokens disabled.
- Preserve all boundary tokens emitted by composed post-processors when truncating a checkpoint batch.
- Preserve content during batch truncation when composed processors omit it only with specials disabled.
- Honor zero content budgets with the saved `only_second` strategy.
- Honor configured padding precedence, infer pad IDs for vocabulary-only WordPiece and standalone SentencePiece, and preserve fixed-width empty NumPy batches.
- Use the graph’s fixed padding width when `padding="max_length"` has no call-time or model limit.
- Validate explicit batch lengths and preserve unsigned NumPy lengths during left truncation.
- Decode SentencePiece ID rows directly from NumPy arrays or PyTorch tensors.
- Accept integer-like scalar IDs in SentencePiece decode and validate WordPiece IDs through the integer index protocol.
- Accept one-shot ID iterators for model-only SentencePiece checkpoints and omit wide virtual specials when decoding through a saved graph.
- Skip configured additional specials during decode and resolve integer-like token IDs before filtering. Honor vocabulary-only BERT added-token IDs and matching flags, the Han-splitting option, and the reference Unicode tables.
- Match Jinja whitespace modifiers, string escapes, macro scoping, and `dictsort` behavior.
- Preserve SentencePiece constructor defaults for `None` call options, support the `return_type` alias, and validate batch worker overrides. Respect reserved BPE pieces and leading whitespace following empty unknown pieces.
- Use Unicode White_Space in the known Qwen and Llama patterns while preserving native scanning and the C ABI.
- Match Windows debug CPython libraries and headers. Invalidate the Cython build cache when the linker command changes.

- Remove stale source distribution entries for the retired serialized-wheel build scripts.

- Include standalone checkpoint chat templates in benchmarks and Jinja parity tests, and explain BPE benchmark checkpoint requirements.
- Require CPython 3.10 or newer at import.
- Remove the unused Moses and RoFormer installation extras.

- Size the native piece cache for the incoming document when a worker switches encoders.
- Reduce the native piece cache tier after sustained smaller requests to the same encoder.
- Invalidate native piece-cache entries without clearing the table on each same-tier encoder switch.
- Skip native cache allocation for direct rank lookups and pieces longer than 255 bytes. Reuse the cache handle across each segmented worker run.
- Emit byte IDs directly for long native BPE pieces with no initial merge candidates.
- Keep segmented encoding parallel beyond 1 MiB with compact match metadata and one shared output buffer.
- Split native worker runs by matched bytes as well as piece count to parallelize batches with fewer long pieces.
- Allow automatic native batch fan-out for a single document of at least 512 KiB.
- Pass a single large BPE document from the checkpoint facade to the native batch scheduler.
- Shrink substantially oversized native batch result buffers after encoding. Accept NULL text pointers for zero-length C ABI batch items in every batch path.
- Base native batch fan-out on nonempty rows and skip worker setup for all-empty batches.
- Reuse native batch result metadata during encoding to bound temporary row storage in sparse batches.
- Defer BPE worker discovery until a batch needs automatic parallelism.
- Use exact whole-piece vocabulary matches in native rank-based BPE, including segmented batches.
- Match checkpoint BPE splits, added-token options, unknown-token rules, whole-piece lookup, and decoder stages. Preserve WordPiece added-token rules and BERT Unicode normalization.
- Preserve iterator contents and integer index objects when native decoding falls back for special tokens.
- Reinitialize an inherited tiktoken fallback lock in a forked child and initialize the Windows native scratch slot once.
- Discover a checkpoint's standalone `chat_template.jinja` and accept custom filenames for serialized tokenizer graphs.
- Report the checkpoint filename when `load()` encounters a JSON document without a top-level object.
- Match Jinja's unary-filter and exponentiation precedence, chained comparisons, loop `else` scope, and macro arguments. Report skipped and mismatched chat benchmark cases.
- Preserve worker-thread error details, reject duplicate emitted IDs in C ABI vocabularies, and bound thread-local scratch and segmented batch storage.
- Speed Han scanning and avoid quadratic generic matching when PCRE2 JIT is unavailable.
- Let forked workers initialize native tokenizers while a parent thread is building the JIT extension.
- Use the linear native regex path with PyPcre 0.9 or later and accept the same ABI prefix from PyPcre v2 and v3 runtimes.
- Keep lean BPE Split regexes within the ordinary text spans separated by special tokens.
- Scan special tokens in Unicode text with UTF-8 byte offsets to avoid rescanning the subject prefix for every match.
- Require PyPcre 0.8.0 so native BPE works on macOS with a PCRE2 build that lacks JIT support.
- Require `tokenizers` 0.23.3 or a later 0.23 release on Python 3.14 and newer for free-threaded wheel compatibility.
- Document tested free-threaded CPython 3.14 installs and dependency build limitations on 3.13t and 3.15t.

- Refresh the README with the Token Fold banner and add the matching WebP logo.
- Release cached native Python token IDs when the encoder is destroyed, including allocations that lose concurrent publication.
- Preserve distinct emitted IDs for tied fallback BPE priorities and accept unsigned priorities above the signed 32-bit range.
- Resolve duplicate byte spellings in C ABI vocabularies by merge rank and ID while preserving each decoded ID.
- Report C ABI encoder creation errors for empty vocabularies, missing arguments, and native setup allocation failures.
- Bound the fallback BPE cache and skip caching long pieces and token lists.
- Preserve ordinary BPE added tokens by using the serialized graph for their normalization, word-boundary and whitespace rules.
- Accept integer index objects such as NumPy scalar IDs in native decoding.
- Reject out-of-range IDs during native decoding and report unknown IDs by value.
- Accept compiler arguments in `CC` for native JIT builds and fall back to the normal build when a testing override has an unsupported extension filename.
- Make dependencies from the enabled Python user site and target-directory installations available to both isolated JIT builders. Make both Windows JIT builds usable by linking the native engine with the CPython import library and shortening Cython's generated paths.
- Honor the saved left and right flags on Strip normalizers.
- Expose `tokenicer.chat_template.parse(source)` for static template inspection and `renderer_fingerprint()` for cache keys. Fix `lstrip_blocks` stripping a space before a mid-line block tag.
- Keep batching and chat on serialized and legacy Qwen loaders, apply composed post-processors, and read the model configuration padding ID.
- Read named special tokens from legacy `special_tokens_map.json` when loading vocabulary-only BERT checkpoints.
- Honor versionless BPE merge lists over sibling SentencePiece models and accept byte-order marks in serialized checkpoint JSON.
- Preserve legacy BERT added-token IDs and prefer the BERT vocabulary when the checkpoint declares its tokenizer class.
- Resolve configured special token IDs from explicit IDs or checkpoint token names. Honor `max_length` when the lean batch call uses `padding="max_length"`.
- Honor checkpoint padding and truncation sides when batching, with truncation applied before boundary tokens are inserted.
- Use checkpoint length and padding defaults, integer NumPy batches, and the configured worker count for eligible checkpoint batches. Remove configured padding and named special tokens when decoding with `skip_special_tokens=True`.
- Keep short rows in native batches when another row needs generic fallback, and stop reading Linux CPU topology once the automatic worker cap is reached.
- Group native-eligible rows across mixed batches and report native batch errors in input order.
- Honor the batch thread limit even after a wider batch warms the native pool. Automatic native BPE fan-out stays within the default physical-core budget of up to eight threads.
- Compile the Windows native extension against the correct free-threaded CPython header layout.
- Run Windows native batches in the system thread pool and initialize their thread-local piece cache key once.

- Render checkpoint chat templates with Tokenicer's own engine (`tokenicer.chat_template`) instead of delegating to DataShoal or requiring Jinja2. It implements the Jinja2 subset the model families use, restricts attribute access to mapping keys, `loop`, and a method whitelist, and never calls a callable supplied in the context. 115 of 116 distinct templates in the local corpus render byte-for-byte identically to Jinja2; the last is an `{% include %}` stub that Jinja2 cannot render either. Compilation is ~10x faster than Jinja2 (including its compiled optimizer) and rendering is ~1.4x faster on the corpus, because the engine specializes constant keys/comparisons, `and`/`or`, `is defined`, and left-associative string concatenation, and validates context lazily at the access points. **Breaking:** remove the `chat` extra; Jinja2 is no longer a dependency and there is no fallback. A template outside the subset raises `Unsupported`.
- Supply configured special tokens when rendering checkpoint chat templates, resolve relative template files from the checkpoint, and preserve caller options in `render_chat()`.
- Reuse compiled checkpoint chat templates in a bounded cache. File edits and replacements refresh the cached template.
- Use PyPcre for regular expressions in Tokenicer's Python and native code, tests, and tools.
- Publish the lazy tiktoken fallback only after it is initialized so concurrent special-token decoding can share it safely.
- Match Jinja chat behavior for collection, sorting, escaping, indentation, and numeric filters. Normalize template source line endings.
- Honor explicit chat compilers for local templates, request text from external formatters, and match Jinja namespace fields and repeated escaping.
- Add the repository agent guide (`AGENTS.md`), the `$tokenicer-contracts` skill (`.agents/skills/tokenicer-contracts/`), and `docs/contracts.md`: the eight contracts for C ABI reachability, GIL=0 thread safety, memory safety, bounded retention, accuracy-first, release accuracy, model-scoped normalization, and the Hugging Face file-only boundary. Add `tests/test_abi.py` checks that the header and live table agree on the ABI version and that every advertised capability is present.
- Preserve the caller’s C ABI encode buffer and its existing IDs if encoding fails.
- Grow large C ABI scalar outputs as pieces are emitted and reserve one ID for a large exact pre-split token.
- Use bounded stack staging for short pre-split C ABI results when the caller's spare capacity is below the input byte count.
- Compact substantially oversized C ABI result buffers after merging large pre-split pieces.
- **C ABI version change:** append `encode_single_piece` in ABI v2 for BPE encoding a pre-split byte sequence. The v1 table prefix stays compatible. Consumers with an exact version check must accept v2.
- Correct the C ABI examples to use `tokenicer.abi()` and provide the documented terminal zero offset in successful empty batches.
- Report missing configured chat template files and accept unhashable compiler callables.
- Add `encode_chat(tokenizer, messages, *, compile=None, special_tokens=True, **options)`, which renders the checkpoint's chat template and encodes the prompt in one call. `render_chat` keeps returning the prompt string.
- `load()` now also accepts the legacy Qwen2/Dream `vocab.json` + `merges.txt` + `tokenizer_config.json` layout, so callers no longer need `load_qwen_bpe` for a normal checkpoint directory.
- Accept legacy Qwen2 vocabularies without an empty added-token declaration map and reject empty saved tokenizer graphs even beside a usable SentencePiece model.
- Discover `spm.model` in checkpoint directories and honor `extra_special_tokens` when skipping special tokens during decode.
- Load the single available versioned tokenizer graph declared by a checkpoint when `tokenizer.json` is absent.
- **Breaking:** rename `render_chat(..., compile_template=...)` to `render_chat(..., compile=...)`. The hook is an optional `source -> template` compiler for simple templates; it is not the template source.
- **Breaking:** rename the `add_special_tokens` keyword on `tokenicer.load()` tokenizers to `special_tokens` (`encode(..., special_tokens=False)`), matching the rest of the lean API. The serialized fallback and WordPiece engine accept the same keyword.
- Render the benchmark charts as SVG, one full-width x-aligned panel per chart, and add `benchmarks/plot_concurrency.py` with encode/decode throughput and speedup from 1 to 1024 concurrent requests.
- Decode tokens of one to four bytes as a single padded 32-bit word instead of a length-dependent `memcpy`. The vocabulary blob is zero-padded so the read never crosses its allocation, and the write is guarded by the caller's capacity. 1M-token decode drops from ~14.1 ms to ~11.9 ms (0.326 GB/s), now 2.7x the Rust `tokenizers` 1.0rc decoder and 8.7x tiktoken.
- Refresh the 1-1024 concurrent-request table with all eleven levels and note that above ~16 Python threads the benchmark's dispatch, not the engine, bounds wall time.
- Add a reproducible small/medium/large speedup chart (`benchmarks/plot_speedup.py`) and refresh the encode/decode tables with raw milliseconds, decimal GB/s, `x` speedup, and percentage time reduction against tiktoken and Rust `tokenizers` 1.0rc.
- Preserve boundary tokens from saved `BertProcessing` graphs in WordPiece encoding and truncation.
- Keep WordPiece post-processors pickleable, budget repeated input slots during serialized truncation, and reuse checkpoint graph bytes when loading serialized backends.
- Keep vocabulary-only WordPiece pickles compact after the Unicode fallback has been used.
- Store checkpoint paths in pickles without depending on Python's private pathlib classes.
- Apply saved WordPiece padding and truncation settings only when requested, including on the serialized fallback.
- Preserve BERT special tokens and the reference vocabulary file's line boundaries when loading vocab.txt.
- Honor saved WordPiece pre-tokenizer and decoder settings through the serialized backend when the lean engine cannot reproduce that pipeline.
- Match configured extra special tokens literally in saved WordPiece graphs when the vocabulary supplies their IDs.
- Honor saved Unigram scores and normalizers over sibling model files, and preserve SentencePiece's leading-whitespace decoding rules.
- Preserve the saved Unicode tables for WordPiece normalization and BPE property-based splitting while retaining the ASCII lean path.
- Fix a native-encoder memory-safety bug: a vocabulary id of `UINT32_MAX` wrapped the decode-table size to zero and then wrote past the empty allocation (a segfault reachable from a crafted `tokenizer.json`). The encoder now rejects ids that do not fit the table.
- Fix `tokenicer.load()` crashing on `*_token_id: null` in `tokenizer_config.json`, on a BPE merge whose result is absent from the vocabulary, and on inline `chat_template` strings (it now compiles the Jinja source stored in the config instead of requiring a `.jinja` path).
- Read the explicit token ID lists in serialized `TemplateProcessing` declarations, including tokens outside the model vocabulary.
- Reserve room for checkpoint template tokens when truncating lean batches, preserving required separators and other boundary tokens.
- Fix `encode_single_token()` returning the merge rank instead of the emitted token id when the two differ, and WordPiece decode missing the reference `n't` / `'m` / `'s` / `'ve` / `'re` cleanup.
- Allow `load()` to open checkpoint directories containing only a supported SentencePiece model file.
- Preserve the Digits pre-tokenizer stage in serialized BPE graphs, including SmolLM2.
- Preserve declared left and right BPE merge pairs by using the serialized backend when byte ranks cannot represent them exactly.
- Stop inventing BPE merges for vocabulary-only entries in checkpoints that use the declared merge list. These entries remain decodable.
- Honor remaining saved BPE model options, byte alphabets, and normalizer edge cases.
- Preserve SentencePiece checkpoint selection, serialized Metaspace stages, and unknown surfaces after ID remapping.
- Respect decoder-free BPE graphs and use the serialized implementation for Unicode-sensitive BPE normalization.
- Prefer the SentencePiece engine when `byte_fallback` is set and a `tokenizer.model` exists, so Gemma/GRMR-style checkpoints load instead of raising a missing-byte `KeyError`.
- Repair surrogate code points in tiktoken ordinary batches the same way as in scalar encoding.
- Honor the maximum unsigned 32-bit merge rank in both native BPE merge paths.
- Translate Rust `\uXXXX`, `\u{...}` and `\UXXXXXXXX` escapes for PCRE2, so checkpoints such as K2-Horizon load.
- Honor the saved `add_prefix_space` setting on standalone ByteLevel pre-tokenizers.
- Preserve unmatched text when BPE checkpoints use an isolated or removed Split delimiter.
- Flatten Rust nested character classes for PCRE2 and emit the gaps of a `Split`/`Isolated` pre-tokenizer, so BLOOM-style tokenizers encode punctuation correctly.
- Support `Replace` normalizers whose pattern is a regex (Apertus) and rebuild a SentencePiece BPE model from `tokenizer.json` when the checkpoint ships no `tokenizer.model` (T5, Jamba2, GRIN-MoE, Phi-tiny-MoE, Zamba, tinyllama, XVERSE, ZAYA). Every checkpoint with a `tokenizer.json` in the local 542-model corpus now loads and encodes.
- Harden the native decoder against sparse ids (cap the dense decode table), guard the BPE table against `2 * count` overflow, fix the sparse-rank single-byte lookup in the compiled fallback, and never spin on an empty regex match in the ABI fallback.
- Make `tokenicer.load()` the single loading entry point. It accepts a checkpoint directory or a `tokenizer.json` file; a graph whose model type the lean engines do not implement (for example WordLevel) is read with the serialized backend. `tokenicer.load_serialized` is no longer exported from the package, and the separate `tokenicer_serialized` distribution is removed.
- **Breaking:** remove the Transformers integration. `tokenicer` no longer depends on Transformers, ships no `[transformers]` extra, and exports no `PreTrainedTokenizerBase` wrapper. `tokenicer.load()` is the single loading API; `render_chat()` forwards to any object with `apply_chat_template()`. The legacy tokenizer classes, checkpoint-Python loaders, ERNIE-VL and Emu3 adapters, and their tests are removed. Migration: replace `Tokenicer.load(path)` with `tokenicer.load(path)`; batches keep the same `input_ids`/`attention_mask` shape.
- Extend `tokenicer.load()` to the remaining gptqmodel tokenizer families: WordPiece (BERT, ELECTRA, CamemBERT, ERNIE, BigBird) from `tokenizer.json` or `vocab.txt`, `spiece.model` / `sentencepiece.bpe.model` / `sentencepiece.model` filenames, Unigram id remapping onto the `tokenizer.json` vocabulary, and `TemplateProcessing` / `RobertaProcessing` post-processors. Verified against the Hugging Face `tokenizers` reference on BERT, ELECTRA, RoBERTa, T5, XLM-R, and CamemBERT over 2,000 randomized texts each for encode and decode.
- Use the linked PyPcre Unicode properties in the Qwen and Llama fast scanner so native and fallback pre-tokenization agree across PCRE2 versions.
- Fuse the fast pre-tokenizer into the encoder: the scanner moved to `tc_scan.h` and the piece handler is inlined, removing one indirect call per piece. One-core 64 KiB encode drops from ~0.44 ms to ~0.30 ms and 1 MiB from ~11.6 ms to ~9.3 ms.
- Classify ASCII and the two-byte UTF-8 range U+0080..U+07FF from two small L1 tables; only three- and four-byte sequences reach the 64 KiB BMP bitmap.
- Speed up the piece cache: eight-byte-and-shorter keys stay inline in the entry (no second read or `memcmp`), the thread cache is acquired once per call, one- and two-byte pieces bypass the cache via the direct rank tables, and the default tier drops to 4k slots with growth at 32 KiB/128 KiB/512 KiB. This keeps the per-thread footprint small for many short-lived request threads without regressing large documents.
- Decode faster: pack each token's offset and length into one 32-bit word when the blob fits 24 bits and tokens are shorter than 256 bytes, reuse a per-thread output buffer, and read token ids from CPython's compact integer digit. 1M-token decode drops from ~16.6 ms to ~13.9 ms.
- Refresh the long-context, batch, and 1-1024 concurrency benchmark tables. Encode at one concurrent request rises from ~146 MB/s to ~214 MB/s and decode from ~282 MB/s to ~349 MB/s; at 1024 concurrent requests decode rises from ~2.36 GB/s to ~2.85 GB/s. The 1024-request encode number is bounded by the Python thread-pool dispatch in the benchmark, not by the engine.
- Add a table-driven pre-tokenizer for the GPT-2/Qwen and Llama-3 pattern families. It walks UTF-8 once, reproduces PCRE2's alternation order, `\s+(?!\S)` backtracking, and Unicode case folding, and falls back to PyPcre for any other pattern or invalid UTF-8. Exact-parity tests cover the corpus and 25k randomized Unicode documents per family. A 64 KiB document drops from ~0.95 ms to ~0.61 ms on one core.
- Reuse one immortal `int` object per token id on CPython 3.12+, so list construction after warm-up is a pointer store instead of an allocation. Falls back to ordinary `PyLong` allocation when the runtime does not export `_Py_SetImmortal`.
- Make the thread-local piece cache adaptive: 16k slots by default, growing to 32k/128k for documents of 256 KiB/1 MiB. This keeps 1024-way concurrent small-document encoding on the small tier while restoring ~17 ms for a 1 MiB single document.
- Decode in one pass: allocate a 4-bytes-per-token estimate and grow only for unusually long tokens, removing a full table-lookup pass over the ids.
- Add a 1-1024 concurrent-request benchmark. With the fast pre-tokenizer, encode throughput at 1024 concurrent 64 KiB requests rises from ~600 MB/s to ~1.67 GB/s (best of three) and now leads the Rust `tokenizers` 1.0rc batch path; decode rises from ~1.69 GB/s to ~2.36 GB/s.
- Batched encode now wins every size in the benchmark, including the many-medium-document cases the Rust batch pipeline previously led: 256 x 4 KiB 2.27 ms vs 5.57 ms, 64 x 16 KiB 3.44 ms vs 5.48 ms, 16 x 64 KiB 4.86 ms vs 8.22 ms, 4 x 256 KiB 5.49 ms vs 9.80 ms, and 1 x 1 MiB 11.06 ms vs 30.88 ms.
- Add a native C BPE engine for tiktoken-compatible vocabularies. It compiles on first use into the JIT cache (source wheels only), releases the GIL for the full regex + merge path, declares `Py_MOD_GIL_NOT_USED` on free-threaded CPython, and exposes a parallel `encode_ordinary_batch`.
- Consume PyPcre's stable C ABI (`pypcre._abi`) instead of linking or binding PCRE2. PyPcre 0.7.0 is now the minimum dependency (released on PyPI). PyPcre owns compilation, JIT, and per-thread match state. The engine adds a thread-local piece cache, direct one-/two-byte rank tables, and heap-based merging. It matches `tiktoken` ids on the corpus and is roughly 3.5x faster on one core.
- Add a native decode path that concatenates token bytes with the GIL released. At 1M tokens it is roughly 2x faster than Rust `tokenizers` 1.0rc and 6x faster than `tiktoken`; special-token ids fall back to the Python decoder.
- Add `docs/native-engine.md` with the design, memory-safety rules, and algorithm credits, plus a native-vs-tiktoken benchmark.
- Add `tokenicer.load()`, a lean loader that reads Hugging Face-format `tokenizer.json`, `tokenizer.model`, and `tokenizer_config.json` without importing `transformers` or the Hugging Face `tokenizers` runtime. It supports byte-level BPE, SentencePiece BPE/unigram, special tokens, padding, truncation, and chat templates.
- Add `RuntimeConfig(threads=...)` for batch parallelism and rename the batch keyword from `num_threads` to `threads`. The default (`threads=0`) picks the optimal count from physical cores, capped at 8, instead of using every logical CPU. No environment variable selects behavior.
- Replace per-batch thread creation with a persistent C worker pool. Threads are created lazily once and reused; the calling thread also claims items. Concurrent batch calls are safe, and repeated batches do not grow the process' thread set.
- Speed up batch encode with atomic range claims in the worker pool, one shared output arena per batch, a byte-aware inline threshold, and an adaptive fan-out for large documents. The 1 MiB / 256-document batch drops from ~12 ms to ~6 ms.
- Consume PyPcre's streaming match callback (`for_each_match`, ABI 2) when available, removing one ABI call per pre-tokenized piece. PyPcre 0.7.0 (ABI 1) keeps the existing per-match fallback.
- Split few-large-document batches at exact pre-tokenizer piece boundaries, encode contiguous piece runs in parallel, and concatenate in order. The 4 x 256 KiB batch drops from ~17 ms to ~9 ms, now faster than the Rust `tokenizers` 1.0rc batch path, with identical token ids.
- Make the batch fan-out size-aware: small documents keep the 8-worker default, medium documents widen to 32 workers, and large documents keep several documents per worker so each thread-local piece cache stays warm. The 64 x 16 KiB batch drops from ~9 ms to ~8 ms and 16 x 64 KiB is now close to the Rust 1.0rc batch path.
- PyPcre ABI 2 also caches up to four per-thread match states keyed by pattern id, so a thread serving several tokenizers no longer rebuilds match data and JIT stacks on every pattern switch.
- Skip normalization for WordPiece graphs without a normalizer, respect the BERT normalizer’s Han character setting, and use the serialized backend for other normalizers.
- Reuse the WordPiece decode lookup across calls, retain special tokens by default, and preserve the continuation prefix on the first decoded token.
- **Breaking:** SentencePiece metadata accessors now raise `IndexError` for out-of-range token IDs, including negative IDs.

## 0.0.29 (unreleased)

- Preserve Hugging Face cache settings when importing Tokenicer and resolving its lazy exports.
- Read a local tokenizer.json directly with the optional tokenizers runtime via `load_serialized`.
- Use Tokenicer's vocabulary parser even when the upstream SentencePiece package is installed. The corpus benchmark uses Tokenicer's engines, and the upstream accuracy comparisons run as unit tests.

## 0.0.28

- Add an explicit chat rendering interface for tokenizer and processor callers. Simple text rendering can use a caller-supplied template compiler.

## 0.0.27

- Read and update SentencePiece model files without installing the Python protobuf package.

## 0.0.26

- Load the original vocabulary assets for CTRL, BlenderBot Small, BioGPT, XLM, GPT-NeoX-Japanese, Marian, PLBART and ProphetNet.
- Restore WordPiece input fields for BERT, ELECTRA and ERNIE, load the original BERT-generation and BigBird SentencePiece models, and support RoFormer segmentation and RoCBERT shape and pronunciation IDs.
- Restore the optional tokenizer class argument for integrations loading ERNIE-VL assets.

## 0.0.25

- Load and round-trip the original Emu3 text and visual vocabularies without checkpoint Python. Large special-token sets are now supported by the tiktoken engine.

- Use standard-library file locking for concurrent tokenizer JIT builds and remove the direct `filelock` dependency.

## 0.0.24

Changes since the last published release, 0.0.21.

- Fix tokenizer loading without the SentencePiece wheel when Transformers exports the slow-tokenizer conversion function under its submodule name.
- Model integrations can read SentencePiece BPE and unigram models and tiktoken BPE rank files using Tokenicer’s own engines. These engines work without installing the native `sentencepiece` and `tiktoken` packages. [Engine usage](docs/tokenizer-engines.md) · [PR #69](https://github.com/ModelCloud/Tokenicer/pull/69)
- CPU acceleration is enabled by default. Applications can select Python execution per engine with `EngineConfig(jit=False)`. [PR #70](https://github.com/ModelCloud/Tokenicer/pull/70)
- Compiled SentencePiece encoding uses compact numeric buffers for unigram scoring and short BPE merges, improving single-thread throughput on the T5 and Llama corpus benchmarks.
- Large SentencePiece encode batches and tiktoken decode batches automatically use multiple cores on free-threaded CPython. Shared SentencePiece processors support concurrent calls and model reloads. [Batch usage and benchmarks](benchmarks/corpus/README.md)
- Accuracy checks compare both Python and compiled engines with native token IDs and decoded text on 12,306 multilingual inputs using T5, Llama, and Qwen vocabularies. [Corpus and reproduction instructions](benchmarks/corpus/README.md)

[Earlier releases](https://github.com/ModelCloud/Tokenicer/releases)
