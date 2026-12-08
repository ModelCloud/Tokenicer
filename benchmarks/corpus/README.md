# Tokenizer accuracy and throughput corpus

The bundled fixture contains 12,306 inputs and 1,353,155 UTF-8 bytes of source text. It covers 22 language/locale labels including English, Arabic, Persian, Bengali, Japanese, Korean and both Chinese translations. Each input is one JSONL record containing its label and original text. The same records, in the same order, exercise T5 SentencePiece unigram, Llama SentencePiece BPE with byte fallback, and Qwen byte-level BPE.

From the repository root, with Python 3.11+ and a C compiler available:

```sh
python -m pip install '.[corpus]'
python benchmarks/engine_corpus.py accuracy
python benchmarks/engine_corpus.py bench --repeats 5
```

The first run downloads three revision-pinned, checksum-verified vocabulary files. For offline runs pass `--model-dir DIR` with `spiece.model` (T5), `tokenizer.model` (Llama), and `qwen.tiktoken` (Qwen). Use `--model t5`, `--model llama`, or `--model qwen` to run one vocabulary.

The accuracy command compares the compiled engine's token IDs and decoded text against Tokenicer's Python engine. The benchmark times model loading, the first encode pass, and repeated encoding and decoding. It reports median single-thread rates in tokens and source UTF-8 bytes per second. The timed runs exclude compilation and validation.

The unit test compares both Tokenicer engines with the upstream tokenizers on the same corpus:

```sh
python -m pip install '.[corpus]' pytest sentencepiece==0.2.3 tiktoken==0.14.0
python -m pytest -q tests/test_engine_corpus_accuracy.py
```

## Sources and regeneration

The 12,292 course excerpts are from *Comprehensive Rust*, by Google and the Comprehensive Rust contributors and translators. We selected and serialized English messages and translations from the course's gettext catalogs. Course text is licensed under CC BY 4.0 and embedded code examples under Apache 2.0. [Pinned source](https://github.com/google/comprehensive-rust/tree/101e49d8fae9f4b829c3a9eb96a4129e9c306cab) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Apache 2.0](../../LICENSE)

The generator selects up to 768 distinct texts per locale in SHA-256 order, then appends 14 Tokenicer cases for whitespace, normalization, bidirectional text, emoji sequences, NUL, special tokens, repeated pieces and long lines. To regenerate, clone the source repository with the pinned commit available and run:

```sh
python -m pip install polib==1.2.0
python benchmarks/corpus/generate.py /path/to/comprehensive-rust
```

The runner checks SHA-256 of the uncompressed JSONL before every run.

## Multicore batches

Run `python benchmarks/engine_corpus.py threads` to compare 1, 2, 4, and 8 workers with automatic selection on the same inputs. Each timing includes pool startup and checks output order and equality against serial execution. The thread benchmark uses the internal engines and can run on free-threaded CPython without either native tokenizer package.

SentencePiece `encode(list_of_texts)` and tiktoken `decode_batch(list_of_id_lists)` automatically use up to four available CPUs on free-threaded CPython for batches with at least 16 inputs and 65,536 total characters or token IDs. These thresholds amortize scheduling overhead. Automatic execution is serial on regular CPython. SentencePiece decoding and tiktoken encoding also default to serial execution because these workloads showed contention with multiple workers. Pass `num_threads=1` to force serial processing or a positive worker count to measure your own batch. Texts are processed independently in input order.
