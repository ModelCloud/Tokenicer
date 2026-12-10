# Lean loading

`tokenicer.load()` reads a checkpoint's own Hugging Face-format tokenizer files
and builds a Tokenicer engine. It does not import `transformers` or the
Hugging Face `tokenizers` runtime, and it does not call `from_pretrained`.

```python
from tokenicer import load

tokenizer = load("/path/to/checkpoint")
ids = tokenizer.encode("Hello world", add_special_tokens=False)
text = tokenizer.decode(ids)
batch = tokenizer(["Hello", "How are you?"], padding=True)
```

## What it reads

- `tokenizer.json`: the BPE model, merge list, pre-tokenizer regex, normalizer,
  decoder, and added tokens.
- `tokenizer.model`: SentencePiece BPE or unigram models.
- `tokenizer_config.json`: special-token ids and `add_bos_token` /
  `add_eos_token`.

## Supported graphs

- Byte-level BPE with a `Split`/`ByteLevel` pre-tokenizer (Qwen, Llama-3,
  DeepSeek, GPT-2, and compatible checkpoints).
- SentencePiece BPE and unigram models loaded from `tokenizer.model`
  (Llama-2, Mistral, TinyLlama, Gemma, and compatible checkpoints).
- NFC/NFKC/NFD/NFKD, lowercase, strip, prepend, and simple replace
  normalizers.
- Added and special tokens, padding, truncation, and chat templates through
  `tokenicer.chat_asset`.

Unsupported normalizers, pre-tokenizers, or model types raise a descriptive
`ValueError` instead of silently producing different ids.

## Why

The Hugging Face tokenizer runtime is a large dependency and its
`from_pretrained` path pulls model-loading machinery that a tokenizer does not
need. The lean loader keeps the tokenizer layer small, deterministic, and
fast: the same native engine that powers `Encoding` handles the BPE path, and
`SentencePieceProcessor` handles SentencePiece models.
