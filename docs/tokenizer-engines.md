# Using a tokenizer vocabulary directly

Use `tokenicer.load` when you need a checkpoint's special tokens, chat template, and padding configuration. The lower-level engines below are for integrations that supply their own vocabulary and tokenization settings.

## SentencePiece

Pass the checkpoint’s SentencePiece model file to the processor. It supports BPE, unigram, and character models. Character models segment one Unicode scalar at a time after normalization, preserving the longest matching user-defined symbol. Encoding returns token IDs by default. Pass `out_type=str` for token pieces.
With whitespace collapsing enabled, decoding strips leading SentencePiece
markers until a piece contributes text, including when a leading marker
or an unknown piece renders empty.
Literal input does not activate SentencePiece BPE control symbols. Their IDs
remain available for piece lookup and explicit boundary insertion.
Pass either `out_type` or `return_type` to select IDs or pieces. For encode
options such as `add_bos`, `None` uses the processor default and `False`
overrides it.

```python
from tokenicer import SentencePieceProcessor

processor = SentencePieceProcessor(model_file="tokenizer.model")
ids = processor.encode(["Hello", "Good morning"])
print(processor.decode(ids))
```

Decode by piece spelling uses the native ID decoder when all spellings are
present in the model vocabulary. Literal segments outside that vocabulary
retain the input spelling as the unknown-token surface.

`decode()` also accepts a single integer ID, including an integer scalar
that implements `__index__`.

`IdToPiece`, `GetScore`, `IsUnknown`, `IsControl`, `IsUnused`, and
`IsByte` accept IDs from zero through `GetPieceSize() - 1`. They raise
`IndexError` for an ID outside that range.

## tiktoken-compatible BPE

The published Kimi rank-file pattern uses Unicode White_Space and the Han script
when translated to PCRE2. These properties preserve the pre-tokenization
boundaries used by the checkpoint's tiktoken encoder. On PCRE2 hosts with
different Unicode categories, the native encoder checks for affected code
points and selects a Unicode 16-compatible pattern only where those
differences can change the split. Both patterns share the native BPE table.

A rank file supplies the mergeable tokens. Use the pre-tokenization pattern and special-token IDs from the same checkpoint. For example, a model port can construct its encoding as follows.

```python
from tokenicer import Encoding, load_tiktoken_bpe

def load_encoding(rank_file, pattern, special_tokens):
    return Encoding(
        "checkpoint",
        pat_str=pattern,
        mergeable_ranks=load_tiktoken_bpe(rank_file),
        special_tokens=special_tokens,
    )
```

Use `encoding.encode_ordinary_batch(texts)` to treat special-token spellings as ordinary text. Use `encoding.encode_batch(texts, allowed_special={"<|endoftext|>"})` when the checkpoint defines that token and the caller wants it interpreted. Both return lists of token IDs in input order. Use `encoding.decode_batch(ids)` to decode the batch.

Use `encoding.encode_ordinary_aligned(text)` for raw UTF-8 byte positions.
Each row is `(token_id, byte_start, byte_end, piece_index)`. Offsets are
half-open and may fall within a multibyte character. The piece index counts
nonempty regex matches. Like ordinary encoding, this treats special-token
spellings as plain text. Aligned encoding requires the native engine and a
pattern that emits its regex matches directly without adding a synthetic prefix.
It raises `UnicodeEncodeError` for lone surrogates.

Ordinary batch encoding handles surrogate code points the same way as scalar
encoding. It combines valid surrogate pairs and replaces isolated surrogates
with U+FFFD.

## Local assets

The base distribution loads local SentencePiece models, BPE rank files, and
explicit chat templates without a model runtime. `load_sentencepiece` and
`load_tiktoken` live in `tokenicer.local_asset`; `load_qwen_bpe` and
`load_chat_template` are exported from `tokenicer`.

```python
from tokenicer.local_asset import load_sentencepiece, load_tiktoken

processor = load_sentencepiece("/path/to/tokenizer.model", add_bos=True)
ids = processor.encode("Hello")
text = processor.decode(ids)

def load_checkpoint_bpe(rank_file, pattern, special_tokens):
    return load_tiktoken(rank_file, pattern=pattern, special_tokens=special_tokens)
```

`load_sentencepiece` reads the model's own vocabulary and normalizer and
supports BPE and unigram. `add_bos` and `add_eos` select the special tokens to
insert. `load_tiktoken` uses the supplied pre-tokenization pattern and the
checkpoint's special-token IDs. Both return the raw engines with the batch
APIs above.

### Render a local chat template

Chat templates accept LF, CRLF, and CR source line endings. Filters such as
`map`, `selectattr`, `rejectattr`, `join`, and `sort` can select nested
attributes with a dotted path. Explicit `escape` and `e` filters HTML-escape
text.

Load the local `.jinja` file once, then render each conversation with the
compiled template. Rendering uses Tokenicer's own engine
(`tokenicer.chat_template`), which implements the Jinja2 subset that model
chat templates use. It accepts message dictionaries and JSON-like template
variables; image and video blocks are rendered by the template itself, so a
multimodal checkpoint produces the placeholder strings it was trained on.
A template outside that subset raises `Unsupported`; there is no Jinja2
fallback.

```python
from tokenicer import load, load_chat_template

template = load_chat_template("checkpoint/chat_template.jinja")
tokenizer = load("checkpoint/tokenizer.json")
messages = [{"role": "user", "content": "Explain the result."}]
prompt = template.render(messages, add_generation_prompt=True)
ids = tokenizer.encode(prompt, special_tokens=False)
```

When calling `render_chat(..., compile=...)`, the custom compiler can handle
simple single-line templates with `add_generation_prompt`. If you pass other
options, `render_chat()` forwards them to the tokenizer's own
`apply_chat_template()`. Compilers can be any callable.
An unhashable callable is invoked without a compiled-template cache.

### Load Dream's published BPE files

Dream-v0 Base and Instruct publish separate vocabulary and merge files.
`load()` detects the `vocab.json` + `merges.txt` + `tokenizer_config.json`
layout and uses the Qwen2 byte-level tokenizer graph, keeping the published
added token IDs and Dream's named special token behavior.

```python
from tokenicer import load

tokenizer = load("dream-checkpoint")
ids = tokenizer.encode("Continue this text.", special_tokens=False)
```

Use `load_qwen_bpe(vocab_file, merges_file=..., tokenizer_config_file=...)`
only when the three files do not share a directory or have non-standard names.
Pass `require_native_bpe=True` to raise `NotImplementedError` if those assets
cannot use native BPE encoding and ByteLevel decoding on the current host.

## Execution options

Tokenicer enables JIT compilation by default. Building the extension requires a C compiler and Python development headers; Cython and setuptools are not needed. The one native extension runs both the SentencePiece engine (normalizer, BPE, unigram and character segmenters, decoder) and the tiktoken-compatible BPE engine. Tokenicer caches the compiled extension under `~/.cache/tokenicer/native` and falls back to the pure-Python kernels, with a warning, if compilation fails. To select Python for a single engine, pass `engine_config=EngineConfig(jit=False)` to `SentencePieceProcessor` or `Encoding`. Import `EngineConfig` from `tokenicer`.

Large SentencePiece encode batches and tiktoken decode batches can use multiple CPU cores automatically on free-threaded CPython. Pass `threads=1` on a batch call to force serial execution, or set the instance default with `runtime=RuntimeConfig(threads=N)`. Omitting `threads` or passing `None` uses the instance default. Passing `0` selects the automatic worker count. [Batch thresholds, accuracy checks, and benchmarks in the full repository](https://github.com/ModelCloud/Tokenicer/blob/main/benchmarks/corpus/README.md)
