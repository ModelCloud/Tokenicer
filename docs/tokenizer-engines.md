# Using a tokenizer vocabulary directly

Use `Tokenicer.load` when you need the Transformers interface and the checkpoint’s special tokens, chat template, and padding configuration. The lower-level engines let a model integration supply its own vocabulary and tokenization settings.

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

## Execution options

Tokenicer enables JIT compilation by default. Building the extension requires a C compiler and Python development headers. Tokenicer caches the compiled extension under `~/.cache/tokenicer/jit` and falls back to Python if compilation fails. To select Python for a single engine, pass `engine_config=EngineConfig(jit=False)` to `SentencePieceProcessor`, `SentencePieceBackend`, or `Encoding`. Import `EngineConfig` from `tokenicer`.

Large SentencePiece encode batches and tiktoken decode batches can use multiple CPU cores automatically on free-threaded CPython. Pass `num_threads=1` on a batch call to force serial execution. Wrappers sharing a Transformers tokenizer coordinate calls that change padding and truncation settings. Calls made directly through the raw `.tokenizer` object bypass that coordination. [Batch thresholds, accuracy checks, and benchmarks](../benchmarks/corpus/README.md)
