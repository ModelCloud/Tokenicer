# Using a tokenizer vocabulary directly

Use `Tokenicer.load` from `tokenicer[transformers]` when you need the Transformers interface and the checkpoint’s special tokens, chat template, and padding configuration. The base `tokenicer` package provides the lower-level engines so a model integration can supply its own vocabulary and tokenization settings.

## SentencePiece

Pass the checkpoint’s SentencePiece model file to the processor. It supports BPE and unigram models. Encoding returns token IDs by default. Pass `out_type=str` for token pieces.

```python
from tokenicer import SentencePieceProcessor

processor = SentencePieceProcessor(model_file="tokenizer.model")
ids = processor.encode(["Hello", "Good morning"])
print(processor.decode(ids))
```

## tiktoken-compatible BPE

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

## Standalone wheel

Build the standalone wheel with `python scripts/build_serialized_wheel.py`. Install it with the `native` extra to load local SentencePiece model files or BPE rank files. Substitute the filename from your build in the command below.

```sh
python -m pip install 'dist/tokenicer_serialized-0.0.29-py3-none-any.whl[native]'
```

```python
from tokenicer_serialized import load_sentencepiece, load_tiktoken

processor = load_sentencepiece("/path/to/tokenizer.model", add_bos=True)
ids = processor.encode("Hello")
text = processor.decode(ids)

def load_checkpoint_bpe(rank_file, pattern, special_tokens):
    return load_tiktoken(rank_file, pattern=pattern, special_tokens=special_tokens)
```

`load_sentencepiece` reads the model's own vocabulary and normalizer and supports BPE and unigram. `add_bos` and `add_eos` select the special tokens to insert. `load_tiktoken` uses the supplied pre-tokenization pattern and the checkpoint's special-token IDs. Both functions return the raw engines with the batch APIs above and are also available from `tokenicer.local_asset` in the regular distribution. `EngineConfig` is available from `tokenicer_serialized.engines.config`. Both wheels use the same CPython JIT. The serialized wheel’s base installation provides `load_serialized` for `tokenizer.json`.

### Render a local chat template

Install the serialized wheel with the `chat` extra. Load the local `.jinja` file once, then render each conversation with the compiled template. The renderer uses Jinja's immutable sandbox and accepts message dictionaries and JSON-like template variables. Structured image and video blocks can produce the placeholder strings expected by a multimodal processor.

```python
from tokenicer_serialized import load_chat_template, load_serialized

template = load_chat_template("checkpoint/chat_template.jinja")
tokenizer = load_serialized("checkpoint/tokenizer.json")
messages = [{"role": "user", "content": "Explain the result."}]
prompt = template.render(messages, add_generation_prompt=True)
ids = tokenizer.encode(prompt, add_special_tokens=False)
```

### Load Dream's published BPE files

Dream-v0 Base and Instruct publish separate vocabulary and merge files. Pass these files with their tokenizer config to `load_qwen_bpe`. The loader uses the Qwen2 byte-level tokenizer graph and keeps the published added token IDs and Dream's named special token behavior.

```python
from pathlib import Path
from tokenicer_serialized import load_qwen_bpe

checkpoint = Path("dream-checkpoint")
tokenizer = load_qwen_bpe(
    checkpoint / "vocab.json",
    merges_file=checkpoint / "merges.txt",
    tokenizer_config_file=checkpoint / "tokenizer_config.json",
)
ids = tokenizer.encode("Continue this text.", add_special_tokens=False)
```

## Execution options

Tokenicer enables JIT compilation by default. Building the extension requires a C compiler and Python development headers. Tokenicer caches the compiled extension under `~/.cache/tokenicer/jit` and falls back to Python if compilation fails. To select Python for a single engine, pass `engine_config=EngineConfig(jit=False)` to `SentencePieceProcessor`, `SentencePieceBackend`, or `Encoding`. Import `EngineConfig` from `tokenicer`.

Large SentencePiece encode batches and tiktoken decode batches can use multiple CPU cores automatically on free-threaded CPython. Pass `threads=1` on a batch call to force serial execution, or set the instance default with `RuntimeConfig(threads=N)`. The default (`threads=0`) uses physical cores up to a small cap. Wrappers sharing a Transformers tokenizer coordinate calls that change padding and truncation settings. Calls made directly through the raw `.tokenizer` object bypass that coordination. [Batch thresholds, accuracy checks, and benchmarks](../benchmarks/corpus/README.md)
