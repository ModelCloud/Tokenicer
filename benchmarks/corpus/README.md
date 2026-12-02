# Tokenizer accuracy and throughput corpus

The bundled fixture contains 12,306 inputs and 1,353,155 UTF-8 bytes of source text. It covers 22 language/locale labels including English, Arabic, Persian, Bengali, Japanese, Korean and both Chinese translations. Each input is one JSONL record containing its label and original text. The same records, in the same order, exercise T5 SentencePiece unigram, Llama SentencePiece BPE with byte fallback, and Qwen byte-level BPE.

From the repository root, with a C compiler available:

```sh
python -m pip install . sentencepiece==0.2.3 tiktoken==0.14.0
python benchmarks/engine_corpus.py accuracy
python benchmarks/engine_corpus.py bench --repeats 5
```

The first run downloads three revision-pinned, checksum-verified vocabulary files. For offline runs pass `--model-dir DIR` with `spiece.model` (T5), `tokenizer.model` (Llama), and `qwen.tiktoken` (Qwen). Use `--model t5`, `--model llama`, or `--model qwen` to run one vocabulary.

Accuracy compares token IDs and decoded reference IDs against each native implementation for both Python and compiled kernels. A mismatch identifies the model, backend, zero-based corpus row, and input. Benchmark timings start after this correctness pass has warmed the engines. The table reports the median single-thread encode and decode rates for each backend, in tokens and original UTF-8 bytes per second. Compilation, model loading, reference generation, and validation are outside the timed loops. These figures describe steady-state processing of short course excerpts plus a few long inputs. Language representation varies with translation coverage.

## Sources and regeneration

The 12,292 course excerpts are from *Comprehensive Rust*, by Google and the Comprehensive Rust contributors and translators. We selected and serialized English messages and translations from the course's gettext catalogs. Course text is licensed under CC BY 4.0 and embedded code examples under Apache 2.0. The original licenses accompany this fixture. [Pinned source](https://github.com/google/comprehensive-rust/tree/101e49d8fae9f4b829c3a9eb96a4129e9c306cab) · [CC BY 4.0](LICENSE-CC-BY) · [Apache 2.0](LICENSE-Apache)

The generator selects up to 768 distinct texts per locale in SHA-256 order, then appends 14 Tokenicer cases for whitespace, normalization, bidirectional text, emoji sequences, NUL, special tokens, repeated pieces and long lines. To regenerate, clone the source repository with the pinned commit available and run:

```sh
python -m pip install polib==1.2.0
python benchmarks/corpus/generate.py /path/to/comprehensive-rust
```

The runner checks SHA-256 of the uncompressed JSONL before every run.
