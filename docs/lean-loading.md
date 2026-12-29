# Lean loading

`tokenicer.load()` is the single loading entry point. It reads a checkpoint's
own tokenizer files, or a standalone `tokenizer.json` graph, and builds a
Tokenicer engine. It does not call `from_pretrained` or any framework
tokenizer API.

```python
from tokenicer import load

tokenizer = load("/path/to/checkpoint")            # directory
tokenizer = load("/path/to/checkpoint/tokenizer.json")  # serialized graph

ids = tokenizer.encode("Hello world", special_tokens=False)
text = tokenizer.decode(ids)
batch = tokenizer(["Hello", "How are you?"], padding=True)
```

Single-text encoding returns content IDs directly when the lean tokenizer has
no post-processor and both automatic boundary tokens are disabled.

For lean tokenizers, `padding=True` pads to the longest sequence in the
batch. Use `padding="max_length", max_length=128` to pad shorter sequences
to 128 tokens. Also pass `truncation=True` to limit longer sequences.
Truncation reserves room for checkpoint template tokens such as `[CLS]` and
`[SEP]`. It raises `ValueError` if `max_length` cannot fit them.
Composed post-processors reserve room for every emitted boundary token,
including tokens repeated by a later stage.
Batch truncation slices only content rows that exceed the available space.
Batch truncation preserves the input slots used with specials enabled, even
when the same processor emits no input with specials disabled.
A saved `only_second` truncation strategy raises `ValueError` when a single
input exceeds a positive content budget. With zero room for content, the
encoder emits any configured boundary tokens before padding.
When no row needs padding, the batch keeps the encoded rows and creates
only the all-ones attention masks. Each row remains independently mutable.
The padding ID comes from `pad_token_id`, the vocabulary entry named by
`pad_token`, the saved graph's padding ID, or `config.json`'s
`pad_token_id` in that order. The attention mask marks inserted
padding with zeros. The `padding_side` and `truncation_side` settings in
`tokenizer_config.json` take precedence over the saved graph's directions.
Both default to right when the checkpoint omits them. Enable padding or
truncation on the batch call to use the corresponding setting. This also
applies when a WordPiece or BPE graph uses the serialized backend.
An explicit `max_length` must be a nonnegative integer. Integer-like values
such as NumPy integers are accepted through their `__index__` method.
When omitted, `max_length` uses a finite checkpoint `model_max_length` for
`padding="max_length"` and truncation. If there is no finite model limit,
`truncation=True` uses the truncation maximum saved in `tokenizer.json` and
`padding="max_length"` uses its saved fixed padding width. Padding honors a
saved `pad_to_multiple_of`, and `padding="do_not_pad"` leaves rows untouched.
`return_tensors="np"` produces integer NumPy arrays. The default returns lists.
Short padded lists use independent slices of a shared mask template.
Wide padded lists are filled in place in independently allocated output rows.
NumPy batches write padding and masks directly into the output arrays.
For short padded batches, the mask compares token positions with each row’s
length, so a content token matching the padding ID remains visible.
Pass one `input_ids` row directly to `decode()` to read its text.
Checkpoint pickles store the checkpoint directory as a path string for
compatibility across Python versions. Keep the checkpoint files available
when restoring a pickle that uses a standalone chat template.
WordPiece decoding accepts integer IDs and integer-like objects that
implement `__index__`.

Eligible BPE and SentencePiece batches use their engine's batch path with the
thread count from `RuntimeConfig`. Serialized checkpoints can send larger
automatic batches to the saved tokenizer in chunks. An explicit worker
count uses Tokenicer's ordered scheduler. The facade still applies
call-time padding and truncation, including when it finishes a saved
post-processor one row at a time. Native BPE can also batch a single long
input. The threshold is 65,536 characters when requesting multiple workers
and 524,288 characters for automatic scheduling. With
`skip_special_tokens=True`, decoding omits special IDs resolved from checkpoint
token names and configured padding. Named BPE roles match the vocabulary's
saved spelling exactly.
The filter reads integer-like token IDs through their `__index__` method.
Serialized BPE and WordPiece graphs use their saved decoder's filtering
rules for normalized added specials. A saved decoder omits virtual special
IDs outside the graph's 32-bit ID range. Checkpoint decoders accept one-shot
ID iterators, including on model-only SentencePiece checkpoints.

## What it reads

- `tokenizer.json`: the BPE, WordPiece, or Unigram model, merge list or
  vocabulary, pre-tokenizer, normalizer, decoder, post-processor, and added
  tokens.
  If `tokenizer.json` is absent, a single available
  `tokenizer.<version>.json` named in `fast_tokenizer_files` supplies the
  saved graph. An explicit graph path selects that file.
- `tokenizer.model`, `spiece.model`, `sentencepiece.bpe.model`,
  `sentencepiece.model`, or `spm.model`: SentencePiece BPE or unigram models.
  Pass the directory containing the model to `load()`. The model file alone is enough.
  When `add_bos_token` or `add_eos_token` is enabled, the loader uses the
  model's corresponding control piece unless the config specifies that role.
- `vocab.txt`: WordPiece vocabularies for BERT-family checkpoints that do not
  ship `tokenizer.json`. Files use LF records and ignore trailing Unicode
  whitespace on each line. The loader resolves the conventional BERT
  special-token names, or names declared in the tokenizer configuration,
  against the vocabulary and honors the configured Han character splitting.
  Explicit special-token IDs that resolve in the vocabulary or declared
  added tokens take precedence over configured names and defaults.
  For legacy metadata without `added_tokens_decoder`, the loader also reads
  named and additional special tokens from `special_tokens_map.json` and
  preserves the added token IDs in `added_tokens.json`. If both files name
  a token, its descriptor supplies the matching flags and the ID table
  supplies its ID.
  `additional_special_tokens` entries already in the vocabulary retain their IDs
  and matching options.
  When `tokenizer_config.json` declares `BertTokenizer` or
  `BertTokenizerFast`, `vocab.txt` takes precedence over sibling SentencePiece
  model files.
  When both CLS and SEP are present, it inserts them around each input by default.
- `vocab.json` and `merges.txt`: legacy Salesforce CTRL checkpoints declared
  by `model_type: "ctrl"` or `tokenizer_class: "CTRLTokenizer"`. The loader
  preserves ranked symbol pairs, word-final merge markers, continuation
  markers, and the original newline and unknown-token handling. The native
  engine matches, segments, and maps ordinary words in one call and decodes
  through the native byte reconstruction table when available.
- `tokenizer_config.json`: special-token ids and `add_bos_token` /
  `add_eos_token`. When either flag is true, the loader applies it to
  serialized graphs too, including ByteLevel BPE graphs whose saved
  post-processor adds no boundary tokens (for example DeepSeek-V2 and
  DeepSeek-V3 checkpoints). This preserves the published checkpoint defaults
  used by release-era Transformers. Pass `special_tokens=False` to `encode()`
  to omit those boundaries. Some newer Transformers releases select a generic
  ByteLevel backend that ignores these config flags; Tokenicer intentionally
  keeps the checkpoint's declared behavior.

Each checkpoint JSON file that `load()` reads must contain a JSON object.
A different top-level value raises `ValueError` with the file path.
Serialized graphs also support a UTF-8, UTF-16, or UTF-32 byte-order mark.

For chat templates, `tokenizer_config.json` can provide inline Jinja source or
a path to a `.jinja` file. Relative paths resolve from the checkpoint directory.
`apply_chat_template()` makes configured special-token strings such as
`bos_token` and `eos_token` available to the template. Raw SentencePiece
checkpoints also supply their resolved BOS and EOS spellings, and
vocabulary-only BERT checkpoints supply their resolved CLS and SEP
spellings. Explicit keyword arguments override those values.

A configured `.jinja` filename must resolve to a local file. A missing file
raises `FileNotFoundError`.

Tokenicer caches up to 16 compiled checkpoint templates across tokenizers.
Inline templates longer than 65,536 characters bypass the cache. Inline source
changes and file metadata changes trigger recompilation. Each render uses its
current messages, configuration, and keyword arguments.

## Supported graphs

- Saved Replace normalizers with a nonempty String pattern use direct Unicode
  replacement. Empty patterns keep their insertion rules and regular
  expressions run through PyPcre.
- A saved Split made entirely of nonempty literal alternatives can exceed
  PCRE2's pattern-size limit. In that case the loader indexes the literals by
  initial character and width, preserving the first matching alternative at
  each position. This covers exported Persimmon fast graphs and keeps the
  saved Unigram segmentation and eligible ByteFallback decode in C.
- Saved BPE graphs whose last pre-tokenization stage is ByteLevel can run
  native BPE per piece when the merge table can be flattened without changing
  merge order. Graphs that drop unknown symbols filter absent bytes before
  running native merges.
- The serialized adapter returns the newly encoded ID list directly when
  padding and truncation are inactive and the post-processor is absent or
  ByteLevel. Templates and active batch defaults retain full row processing.
  For exact lists and tuples, the graph resolves both ordinary and filtered
  compact decoders when compiling added tokens. Byte fallback keeps its
  strict UTF-8 handling.
- Eligible graphs with ByteLevel alone or an individual Digits stage followed
  by ByteLevel can also pre-tokenize compatible spans in the native engine
  when ByteLevel uses its regular expression without adding a prefix space.
  When no raw added token can match and no normalized added tokens exist,
  a qualifying span goes directly from normalization to native encoding.
  Delimited markers without whitespace or word-boundary rules store IDs
  directly in the literal table. Splitting reuses each matched substring
  when text is requested. The ID-only path emits IDs and
  offsets directly during encoding.
  For delimited tokens with a common prefix and up to two exceptions,
  the graph checks the prefix and exception literals even in short markup.
  The encoder checks the shared initial and exact string type once per
  request and reuses that decision after raw marker splitting.
  Eligible ASCII inputs with up to three spans use native encoding directly
  for each text span. A single text body with a leading marker, trailing
  marker or both can also use this path for Unicode. The encoder reads
  each boundary ID once. A middle marker has no text and stays on the
  general marker path. With dropout disabled,
  a marker, text body, marker and standalone newline can reuse the newline
  IDs encoded once at graph compilation. A Unicode body is normalized and
  checked for native support first. On a miss, the fallback reuses that
  normalized body for one span only. The immutable newline tuple belongs to
  that graph and is rebuilt when markers change. For these framed turns
  and short ASCII sequences, the encoder can insert a single leading ID
  into the private native result and append trailing IDs in place.
  Other longer inputs use the request-local repeated-span cache.
  With a complete byte alphabet and a shared raw marker initial, ASCII
  input can bypass normalization when the graph uses no normalizer or
  only NFC, NFD, NFKC or NFKD and the marker checks exclude a match.
  Mixed Unicode text uses the same marker check but still passes through
  normalization and Unicode compatibility checks.
  The same shortcut applies between raw markers when there are no normalized
  added tokens. With dropout disabled, the encoder can reuse the last eligible
  span of up to 64 characters within that call. If the first 16 spans
  include several distinct short fragments and at least one repeat, it
  also caches up to eight short normalized spans until the call ends.
  Spans containing bytes absent from the vocabulary use the saved split stages
  so absent bytes can be discarded inside each piece.
- The explicit serialized adapter offers `encode_with_offsets` for these
  native ByteLevel graphs with identity normalization, a matching ByteLevel
  decoder, and no saved truncation. With saved `BatchLongest` padding and no
  padding multiple, its single result already fills the batch width. Fixed
  padding or rounding to a multiple requires a different alignment pipeline.
  The result includes IDs, token
  spellings, half-open Unicode character offsets, word and sequence IDs,
  type IDs, and special-token and attention masks. A token may share a
  character offset with another token when BPE splits that character's
  UTF-8 bytes. Added-token offsets can also overlap when `rstrip` consumes
  whitespace at the start of the next literal match. Pre-tokenized offsets are
  relative to each input word and both sides of pair inputs have their own
  origin. Saved ByteLevel and RoBERTa processors apply their offset trimming
  and special-token rules. A graph or input outside this profile raises
  `NotImplementedError` from the alignment method.
- The saved metadata API also accepts the Qwen3-Omni pass-through template.
  Its single input emits sequence A with type ID 0. Its pair emits A followed
  by B with type IDs 0 and 1. The template has no special-token slots.
  The same ordered sequence layout supports declared single-token special
  slots, as in Whisper. Each inserted token uses its template type ID,
  has offset `(0, 0)`, and carries a special-token mask of 1.
- The same metadata API supports exact saved Qwen2, Qwen3, and Qwen4
  Split-and-ByteLevel graphs. For Qwen graphs with NFC normalization, the
  adapter maps composed, reordered, and expanded characters back to their
  source positions using the saved Unicode normalization profile. The
  adapter accepts ordinary Qwen2 and Qwen3 fragments on older PCRE2 when
  their letter and number categories agree with the saved graph. The
  marks-aware Qwen3.5 split also checks the mark category. This keeps
  offsets relative to the original input.
- For singular saved Unigram input, the metadata API supports identity
  normalization or the released Fuyu metaspace prefix and space replacement.
  This profile requires no pre-tokenizer and accepts literal unnormalized
  added tokens and ordered single-token template boundaries. The native
  segmenter returns half-open scalar spans, including one shared range for
  all byte tokens in an unknown run. A prepended metaspace inherits the
  first source character's range.
- Exported saved Persimmon graphs can use the same singular Unigram metadata
  path. It accepts the scalar-preserving space replacement and a first-only
  Metaspace prefix followed by an isolated literal Split. Its word IDs follow
  the literal split pieces, and normalized added tokens keep their source
  offsets when their spellings are unchanged by the space replacement.
- Saved graphs with the Qwen split and ByteLevel stages can use the native
  BPE engine when the vocabulary has all byte symbols and the merge table
  can be flattened without changing merge order. Compatible native engines
  replay the declared splits against their own rank tables during setup.
  Added-token matching and normalization follow the saved graph.
  Exact Qwen splits can use the native
  scanner for ASCII and for Unicode text when PCRE2 matches the saved graph's
  Unicode categories. On older system PCRE2, the Qwen2/Qwen3 scanner lazily
  checks a shared list of characters whose letter or number categories
  differ between the host and the saved graph. The Qwen3.5 variant uses
  a separate check that also includes differences in the mark category.
  When many supplementary ranges differ, the scan can group nearby ranges
  and recheck each candidate against the exact class at the same position.
  Characters in the gaps still qualify for native scanning.
  Spans with an exact category mismatch use saved pre-tokenization
  with native BPE per piece.
  Both paths use the Unicode White_Space property. The
  ByteLevel decoder uses the native table for representable ID lists and
  tuples. Qwen4 checkpoints can load their published graph from
  `tokenizer-compat/`. The native scanner can run the whole span for eligible
  `ignore_merges` graphs. On system PCRE2 builds with different Unicode
  categories, ASCII uses the C scanner and other input uses the saved
  Unicode split. Vocabulary-only entries match whole pieces and
  remain excluded from merges.
- Saved graphs with a standalone `ByteLevel` decoder can reconstruct bytes
  with the native decode engine. The table uses the effective spellings after
  added-token overrides and keeps distinct IDs that decode to the same bytes.
  Table construction converts each spelling through the ByteLevel character
  map. If a spelling contains an unmapped character, the whole spelling is
  stored as literal UTF-8, including any ByteLevel characters around it.
  Skip-special behavior and omission of absent IDs follow the saved graph.
  When reusing a model-only native BPE table, the graph decodes contiguous
  model ID spans to bytes and joins them with added pieces before UTF-8 decoding.
  The graph decodes compact spans separated by added ASCII markers
  independently because ASCII cannot complete a pending UTF-8 sequence.
  A table of references to added ASCII token strings lets the graph check
  a boundary ID and retrieve its text in one lookup. It grows only with
  the number of added ASCII tokens outside the model vocabulary.
  Interior spans reuse the same text after checking for added IDs.
  A non-ASCII added token still triggers the full decoder.
  When removing the boundary markers leaves no model IDs, the graph
  returns the marker text directly.
  If a marker precedes the final model ID, as in a chat turn ending with
  a newline, the graph tries both spans. With a shared newline ID and leading
  marker, it skips the full-span retry that would encounter the trailing marker.
  The graph checks the model’s newline ID against the native decoder at load
  time so it can emit a verified trailing newline directly.
  If both spans decode, it joins the text and markers in a single operation.
  For turns ending in a verified newline, the graph checks the remaining
  model span after both markers of a marker-newline-marker separator.
  For long rows, the graph checks the prefix in 256-ID blocks until a block
  may contain a marker. It then checks smaller blocks for model-only spans
  and skips those blocks during the Python marker scan.
  It discards the probe text and decodes the complete span at the marker
  boundary so a block split cannot break a UTF-8 character.
  At the first internal ASCII marker, the graph tries decoding the remaining
  IDs together once. For an early marker in a long row, it reuses the private
  snapshot for this suffix and restores the prefix if scanning must resume.
  For a late marker, it temporarily removes the short ending to decode the
  long prefix in place, then restores the ending before scanning continues.
  Other added pieces retain byte joining.
  During encoding, saved graphs with identity post-processing can return
  content IDs directly when no outer normalization or Unicode fallback is
  needed. The facade still applies any configured boundary tokens.
  Once the loader has checked that no virtual special IDs exceed 32 bits,
  unfiltered lists and tuples can go directly to the compact decoder.
  A miss resumes saved-graph decoding without retrying the same compact row.
  On supported CPython builds, exact lists and tuples of compact integer IDs
  decode directly from the native table. With `skip_special_tokens=True`,
  eligible lists and tuples use the native filtered decoder directly.
  Graphs requiring strict byte recovery or prefix stripping keep their
  decoder-specific handling. The loop checks a shared immutable bitset
  that includes checkpoint and
  saved-graph specials. Other inputs still use the saved graph's ID validation.
  Eligible saved Unigram Fuse and ByteFallback decoders share this fast path.
  Malformed byte-fallback runs still use the saved graph's replacement rules.
- Byte-level BPE with a `Split`/`ByteLevel` pre-tokenizer (Qwen, Llama-3,
  DeepSeek, GPT-2, and compatible checkpoints). A standalone ByteLevel
  pre-tokenizer honors its saved `add_prefix_space` setting. Lean byte-level
  BPE requires a declared merge to encode a multi-byte vocabulary entry.
  All vocabulary entries remain available for decoding. Versioned BPE
  checkpoints skip unmapped IDs during decode. The loader uses the saved
  graph when distinct vocabulary entries decode to identical byte strings
  or an added token shares an ID with a different model piece.
  Saved ByteLevel graphs cache ASCII added pieces as bytes. Other pieces
  still use the ByteLevel character map before the combined UTF-8 decode.
  When unfiltered compact decoding falls back, exact unsigned 32-bit integers
  bypass Python index conversion. Other IDs retain index and range checks.
  The saved ByteLevel decoder also applies its byte alphabet to added specials.
  DeepSeek V4-style isolated split sequences use a single native BPE pattern
  that preserves numeric, CJK, and unmatched spans. When the linked PCRE2 lacks
  extended classes, lookaheads express the boundaries. If PCRE2 uses different
  Unicode categories, the native pattern defines each saved class once and
  reuses it across the split branches. Tokenizers with other split sequences,
  or hosts with a smaller regex size limit, apply the saved split stages in order.
  The loader verifies that its byte-rank representation preserves the exact
  declared merge pairs. Graphs that need pair-specific ranks use the
  serialized backend. BPE graphs with a `Digits` stage also use the serialized
  backend so each subsequent stage sees the split spans specified by the graph.
  Non-inverted `Split` graphs with `Isolated` or `Removed` behavior encode
  unmatched spans separately. `Isolated` also encodes the delimiters.
  Split regexes run within each ordinary text span between recognized
  special tokens, so anchors and lookarounds see the span's own boundaries.
  String patterns match literal delimiters. Versioned regexes with dialect-sensitive
  anchors, whitespace escapes, multiline flags, or potentially empty matches
  use the serialized pipeline to preserve the saved match boundaries.
  Custom case-insensitive Split regexes use the saved engine for full Unicode
  case folding. The recognized Qwen and Llama patterns keep their lean path.
  Graphs with other Split behaviors,
  additional pre-tokenization stages, ordinary added tokens, matching flags,
  unknown-token rules, `ignore_merges`, custom decoders, or an explicitly
  absent decoder use the serialized pipeline. Versioned graphs that mix
  raw and normalized added specials also use it to preserve matching order.
  If all added tokens in a matching stage share one initial character and
  the stage input lacks it, the entire span passes through unchanged.
  For up to 64 distinct literals of at most 128 characters with a shared
  initial and a common terminator absent from their interiors, the matcher
  checks the delimited substring while splitting spans. Raw encoding keeps
  the matched ID and offset without copying the marker text a second time.
  For inputs of at least 64 characters, the matcher can rule out an entire
  span when a shared two-character prefix and up to two exceptional literals
  are all absent. This avoids scanning each HTML tag as a potential marker.
  Other vocabularies retain longest prefix matching through the trie. Both paths apply the same whitespace
  and word boundary rules. If no literal in a stage uses `single_word`,
  `lstrip`, or `rstrip`, both paths skip per-match flag checks.
  Saved `single_word` added tokens use Unicode 16 word boundaries, including
  alphabetic symbols and decimal digits.
  Saved `Whitespace` uses the same word character set. `WhitespaceSplit` uses
  the Unicode White_Space property on every PCRE2 build.
  Saved BertNormalizer strips Unicode 8 nonspacing marks, and the separate
  `StripAccents` stage strips Unicode 9 spacing, enclosing, and nonspacing
  marks. The saved stages use versioned tables on every Python build.
  Unicode normalizers such as NFC, Lowercase, BertNormalizer, Nmt and
  StripAccents also use the saved pipeline to preserve
  Unicode table and case behavior. The lean wrapper applies checkpoint boundary tokens,
  padding and truncation around that pipeline.
  Saved BPE graphs with dropout, subword boundary markers, partial
  ByteLevel alphabets, or standalone Split stages over literal Unicode model
  tokens use the serialized backend. Strip uses Unicode White_Space. Prepend
  leaves empty segments empty, and regex replacement text is literal.
  When a saved ByteLevel graph qualifies for native BPE, the loader validates
  and builds the native table before constructing any Python merge table.
  The validation replays each ranked token spelling and checks that its final
  pair agrees with the saved graph, using the same left-to-right ordering as
  the Python encoder for equally ranked merges.
  Graphs that need pair-specific or unsupported merge rules use the saved
  interpreter.
  Versioned regex Replace and empty-literal Replace normalizers use the
  serialized pipeline to preserve match boundaries. A top-level empty-literal
  Replace inserts one replacement at each boundary of nonempty input when
  the graph has no pre-tokenizer. A pre-tokenizer graph containing ByteLevel
  repeats the leading replacement before splitting, matching the saved
  transform; other pre-tokenizers keep the single leading replacement.
  Sparse saved
  standalone Split graphs also use that pipeline when a lean encode
  encounters an unknown symbol, including older graphs with a saved
  ByteLevel decoder and no version field.
  Saved Unicode-property splits use their serialized pipeline for non-ASCII
  text, while ASCII content can use the native engine.
- WordPiece with the BERT pre-tokenizer, an optional BERT normalizer, `##` continuations,
  `[CLS]`/`[SEP]` templates, and the WordPiece decoder (BERT, ELECTRA,
  CamemBERT, ERNIE, BigBird, and compatible checkpoints). The graph controls
  normalization, including Han character splitting through `handle_chinese_chars`.
  The lean path handles a BERT pre-tokenizer and a WordPiece decoder whose
  prefix matches the model. Other stages and graphs with added-token matching
  rules use the serialized backend.
  On non-ASCII content, the saved WordPiece graph provides its Unicode
  normalization and boundary rules. Eligible vocabulary-only BERT checkpoints
  build an equivalent content pipeline on demand for non-ASCII input.
  The lean and serialized checkpoint pipelines batch pre-tokenized words through
  the native BPE vocabulary engine for greedy WordPiece segmentation when JIT
  is available. The lean pipeline applies the BERT ASCII cleanup, lowercasing,
  and split rules before that batch.
  Decoding keeps special tokens unless `skip_special_tokens=True` and preserves
  the continuation prefix on the first decoded token. The WordPiece decode
  table stores each token's first and subsequent forms after spacing and
  cleanup. The lean loader defers that table while decoding lists or tuples
  of up to 32 IDs. Once built, it also serves shorter rows. The saved graph
  applies its skip-special rules to normalized added tokens before choosing
  the first decoded piece.
  Explicit checkpoint special roles still apply.
  Vocabulary-only BERT uses the serialized backend for ordinary added tokens,
  IDs outside the base vocabulary, and matching flags such as `normalized`, `single_word`, `lstrip`,
  and `rstrip` in `added_tokens_decoder` or named token descriptors for pieces
  in the base vocabulary. The backend preserves the checkpoint's declared IDs.
  The processor builds its ID-to-token lookup once when it loads the vocabulary.
  Pickling a vocabulary-only tokenizer shares its WordPiece processor with
  the Unicode fallback. The restored tokenizer builds that fallback on demand.
  When a word needs the configured unknown token and that token is absent
  from the vocabulary, encoding raises an error.
- Saved end-of-word BPE graphs can use the native pair engine with the
  original Bert pre-tokenizer or a whole input span. For example, the
  released OpenAI GPT graph retains its saved normalization and decoder.
  Native segmentation applies when every merge result can feed only
  lower-priority pairs and the model uses ordinary unfused unknown tokens.
  Graphs with backward dependencies keep the saved interpreter's per-merge
  priority behavior.
- SentencePiece BPE and unigram model files (Llama-2, Mistral, TinyLlama,
  Gemma, T5, BART, XLM-R, and compatible checkpoints). A saved Unigram graph is
  authoritative for its scores, normalization, decoding, and IDs, even when
  the checkpoint also has a model file. Versioned BPE graphs also keep their
  declared settings. Versionless BPE graphs with a merge list also keep their
  declared merges. Compatible legacy metadata without either a version or a
  merge list can remap the model IDs by piece name. A graph with a different
  vocabulary uses its own serialized pipeline. Saved Metaspace graphs use
  their declared normalization and decoding.
  Compatible model-only fast Llama checkpoints respect `add_prefix_space`
  in legacy and non-legacy modes. The reconstructed fast pipeline keeps
  declared matching flags, byte fallback, and model-defined special IDs,
  including when the config omits an added-token table. Legacy fast
  checkpoints can also declare IDs in `added_tokens.json`. An explicit
  `LlamaTokenizerFast` class selects the fast path when `use_fast` is absent.
- `TemplateProcessing`, `BertProcessing`, and `RobertaProcessing`
  post-processors, including
  `[CLS]`/`[SEP]`, `<s>`/`</s>`, and T5's trailing `</s>`. A template
  uses its declared token ID lists, including IDs outside the model vocabulary.
- NFC/NFKC/NFD/NFKD, lowercase, strip, prepend, and simple replace
  normalizers. Saved NFC returns already-NFC text after CPython's normalization
  check. Text requiring normalization still uses the graph's Unicode 9 rules.
  Strip honors the checkpoint’s left and right flags.
- Padding and truncation use the checkpoint's configured side. An explicit
  checkpoint padding token overrides the graph's padding ID during batching
  and when skipping special tokens during decode. Vocabulary-only WordPiece
  uses the conventional `[PAD]` token when the checkpoint has no explicit
  padding setting. A standalone SentencePiece model can supply its own pad ID
  in the same situation. NumPy batches keep both dimensions when there are no rows,
  including the requested width for fixed-width padding. Truncation
  applies to content before insertion of boundary tokens. Chat rendering
  uses `chat_template.jinja` when present and otherwise reads the template
  declared in `tokenizer_config.json`.

Unsupported normalizers, pre-tokenizers, or model types raise a descriptive
`ValueError` instead of silently producing different ids.

Saved Unigram graphs use native segmentation for supported score tables. The
segmenter uses double precision and the graph’s unknown-token and byte-fallback
rules. A standalone saved `Split(MergedWithNext)` using one literal ASCII
delimiter can split and segment each normalized span in one native call,
including OmniASR LLM. Adjacent delimiters, unknown runs and byte fallback
retain their saved piece boundaries.
Saved Fuse and compatible Metaspace decoders use existing native decode
tables, including the Metaspace graphs in XGLM and BigBird-Pegasus. Saved
Unigram decode preserves every vocabulary row ID, including rows whose
spelling is shared. Metaspace `always` and `first` remove every marker in the
first retained token. For tokens with interior or repeated first-token markers,
the saved decoder applies that rule directly. Normalization, special-token
filtering, and composed decoder stages continue to follow the saved graph.

A saved `BPEDecoder` can reconstruct IDs through the native decoder when
every effective token spelling is nonempty and NUL-free and each end marker
occurs only once at the end of its token. Unknown and skipped special IDs are
removed before applying the final-marker rule. The last retained token drops
its marker while earlier markers produce spaces.

A saved decoder that replaces `▁` with an ASCII space, applies ByteFallback,
and fuses the results uses a native token table for valid UTF-8. The native
path also supports a final stage that removes one leading ASCII space.
Metaspace with `prepend_scheme: never` followed by ByteFallback uses the same
native table, including for the legacy XVERSE decoder with
`add_prefix_space: false`. Malformed byte runs use the saved decoder's per-byte
replacement rule. Table construction detects empty spellings while packing the
vocabulary. A graph with an empty spelling keeps its original decoder because
an empty token can separate two byte runs.

Standalone and checkpoint-local serialized BPE, WordPiece, Unigram, and
WordLevel graphs use TokeNicer's local graph engine and share the same
checkpoint interface for batching and chat. Existing pickles that embed an
object from the former Rust backend can be regenerated by loading the original
checkpoint files and pickling the resulting tokenizer again. Legacy Qwen2 and Dream
vocab/merge layouts also use this interface. Qwen2 checkpoints with named
special tokens already in the vocabulary and no `added_tokens.json` can omit
`added_tokens_decoder`. A saved graph takes precedence over a sibling
`vocab.txt`. An empty graph raises `ValueError` with the graph path.
The serialized engine applies its saved boundary
and composed post-processors once, after call-time content truncation.
Truncation reserves room for each copy of the input in a repeated template.
The input slots still apply when special-token insertion is disabled.
Decoding with `skip_special_tokens=True` also skips configured
`additional_special_tokens` that resolve to IDs in the loaded vocabulary.
Saved graphs also honor `extra_special_tokens` for vocabulary entries with no
added-token declaration or one that marks them special. Explicit declarations
in `tokenizer_config.json` supply the status for these entries when present.
Saved WordPiece graphs also match configured extra special tokens literally
when the vocabulary supplies their IDs and they lack a separate added-token
declaration. The serialized matcher applies any configured matching flags.
Serialized backends read unmarked UTF-8 graph bytes directly when the saved
pipeline needs no legacy translation.

## Why

The Hugging Face tokenizer runtime is a large dependency and its
`from_pretrained` path pulls model-loading machinery that a tokenizer does not
need. The lean loader keeps the tokenizer layer small, deterministic, and
fast: the same native engine that powers `Encoding` handles the BPE path, and
`SentencePieceProcessor` handles SentencePiece models.
