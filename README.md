![TokeNicer — a nicer tokenizer](https://raw.githubusercontent.com/ModelCloud/Tokenicer/main/docs/assets/tokenicer-banner.webp)

<p align="center">
  <a href="https://github.com/ModelCloud/Tokenicer/releases"><img src="https://img.shields.io/github/release/ModelCloud/Tokenicer.svg" alt="GitHub release"></a>
  <a href="https://pypi.org/project/tokenicer/"><img src="https://img.shields.io/pypi/v/tokenicer" alt="PyPI version"></a>
  <a href="https://pepy.tech/projects/tokenicer"><img src="https://static.pepy.tech/badge/tokenicer" alt="PyPI downloads"></a>
</p>

# TokeNicer

TokeNicer is a standalone tokenizer for LLM training and inference. It reads a checkpoint's own tokenizer files, resolves padding for batching, and runs a native GIL-free BPE engine. It runs without a model framework.

## Install

Tokenicer requires CPython 3.10 or newer. Use CPython 3.14 for free-threaded installs.
A clean PyPI install may compile the PyPcre dependency, which requires a compatible C compiler and Python development headers. Tokenicer uses those tools for its own native engines on first use and falls back to Python if its native extensions cannot build or load.

```sh
pip install tokenicer
```

The base install covers checkpoint loading, the native SentencePiece and BPE engines, and chat-template rendering. TokeNicer runs saved checkpoint graphs through its own engines. The only runtime dependency is PyPcre, for regex matching. The native engine compiles on first use with the system C compiler and needs neither Cython nor setuptools at runtime; without a compiler Tokenicer runs its pure-Python kernels. Hugging Face Tokenizers is used in development tests and benchmarks as a reference.

## Load and tokenize a batch

Pass a checkpoint directory to `tokenicer.load`. It reads `tokenizer.json`, `tokenizer.model` (or `spiece.model`), and `tokenizer_config.json` directly. The attention mask identifies which positions contain input tokens and which contain padding.

```python
from tokenicer import load

t = load("/path/to/checkpoint")
t(["Hello", "How are you?"], padding=True)
```

## Render chats

`render_chat(tokenizer, messages)` returns the checkpoint's rendered prompt
string. `encode_chat(tokenizer, messages, special_tokens=False)` renders and
encodes it in one call. Both forward extra options (for example
`add_generation_prompt`) to the tokenizer's own chat formatter. Applications
can pass `compile=` with a compatible compiler to render simple, single-line
text templates from a local checkpoint or an external tokenizer. Otherwise,
the helpers use the tokenizer's chat formatter and request prompt text from
formatters with a `tokenize` option.

## Features

- Resolve missing padding information from the tokenizer and model configuration, with explicit padding overrides when needed.
- Preserve the checkpoint’s serialized tokenization when a legacy tokenizer class would produce different IDs.
- Use SentencePiece BPE, SentencePiece unigram, and tiktoken-compatible vocabularies directly, with batch encoding and decoding.

## Native GIL-free BPE engine

The tiktoken-compatible `Encoding` uses a native C engine that is compiled
on first use into the JIT cache. PyPI hosts Tokenicer's source distribution,
which installers build into a pure-Python wheel.

- PyPcre's PCRE2 JIT C ABI and an immutable BPE table, with the GIL released
  for the whole encode path. TokeNicer consumes PyPcre's ABI rather than
  linking or binding PCRE2 itself.
- Safe concurrent calls on free-threaded CPython (`PYTHON_GIL=0`); the module
  declares `Py_MOD_GIL_NOT_USED`.
- Thread-local piece cache, heap-based merging, and a parallel
  `encode_ordinary_batch`.
- Validated against `tiktoken` and the TokeNicer corpus, including adversarial
  Unicode, long pieces, and missing-byte `KeyError` behavior.
- On the TokeNicer corpus with a Qwen vocabulary the native engine is roughly
  6x faster than `tiktoken` and 1.3x faster than Rust `tokenizers` 1.0rc at
  1M-character encode, and roughly 2x faster than Rust `tokenizers` 1.0rc at
  1M-token decode. It scales across cores in batch mode.

See [the native engine design, memory-safety notes, and algorithm credits](https://github.com/ModelCloud/Tokenicer/blob/main/docs/native-engine.md).

## Checkpoint loading

`tokenicer.load()` reads a checkpoint's own `tokenizer.json`,
`tokenizer.model`, and `tokenizer_config.json` and builds a TokeNicer engine.
It does not call `from_pretrained` or any framework tokenizer API.

```python
from tokenicer import load

tokenizer = load("/path/to/checkpoint")
ids = tokenizer.encode("Hello world", special_tokens=False)
batch = tokenizer(["Hello", "How are you?"], padding=True)
```

Byte-level BPE (Qwen, Llama-3, DeepSeek, GPT-2) and SentencePiece BPE/unigram
models are supported, with special tokens, padding, truncation, and chat
templates. See [checkpoint loading](https://github.com/ModelCloud/Tokenicer/blob/main/docs/lean-loading.md).

## Model integration

`tokenicer.compat` provides checkpoint tokenizer classes for model runtimes that
use the Transformers tokenizer call conventions. It owns tokenizer selection,
initialization, encode/decode, and chat templating. An integrating package can
register its checkpoint asset policy with
`tokenicer.compat.host.bind_asset_services`. The default resolves local assets.
The Parakeet CTC provider preserves the serialized normalizer and decoder so
checkpoints such as OmniASR produce the published grouped transcripts.

Install `tokenicer[compat]` to use this layer. It uses Hugging Face Hub,
Hugging Face Tokenizers, NumPy, packaging, and PyTorch. Checkpoints that use
specialized text normalization may need additional language packages. The
standard `tokenicer` API retains its native engines and base dependencies.

## Documentation

- [Tokenizer engines, configuration, and batch processing](https://github.com/ModelCloud/Tokenicer/blob/main/docs/tokenizer-engines.md)
- [Native GIL-free BPE engine](https://github.com/ModelCloud/Tokenicer/blob/main/docs/native-engine.md)
- [C ABI for other extensions](https://github.com/ModelCloud/Tokenicer/blob/main/docs/c-abi.md)
- [Checkpoint loading](https://github.com/ModelCloud/Tokenicer/blob/main/docs/lean-loading.md)
- [Provider runtime helpers](https://github.com/ModelCloud/Tokenicer/blob/main/docs/provider-runtime.md)
- [Contracts: ABI reachability, GIL=0, memory safety, accuracy](https://github.com/ModelCloud/Tokenicer/blob/main/docs/contracts.md)
- [Changelog](https://github.com/ModelCloud/Tokenicer/blob/main/CHANGELOG.md) and [published releases](https://github.com/ModelCloud/Tokenicer/releases)

## Load a serialized tokenizer graph

`load()` accepts either a checkpoint directory or a `tokenizer.json` file.
Given a file, it applies the normalizer, pre-tokenizer, vocabulary,
post-processor and decoder stored in that graph. Use `load_chat_template` for
an explicit local Jinja file.

```python
from tokenicer import load

tokenizer = load("/path/to/checkpoint/tokenizer.json")
ids = tokenizer.encode("Hello", special_tokens=True)
text = tokenizer.decode(ids, skip_special_tokens=True)
```

TokeNicer runs saved BPE, WordPiece, Unigram, and WordLevel graphs directly.
Local SentencePiece and BPE loaders are available from
`tokenicer.local_asset`.

## Attributions and citations

Please cite TokeNicer and the upstream tokenizer you use.

### TokeNicer

ModelCloud.ai, Qubitium, and the TokeNicer contributors. If you use TokeNicer,
please cite it.

```bibtex
@misc{modelcloud2025tokenicer,
  author = {{ModelCloud.ai} and Qubitium and {TokeNicer contributors}},
  title = {{TokeNicer}},
  year = {2025},
  url = {https://github.com/ModelCloud/Tokenicer}
}
```

### SentencePiece

Taku Kudo and John Richardson presented SentencePiece at EMNLP 2018. TokeNicer follows the original project’s model format, normalization rules, and BPE and unigram segmentation behavior. [Paper](https://aclanthology.org/D18-2012/) · [Original implementation](https://github.com/google/sentencepiece)

```bibtex
@inproceedings{kudo-richardson-2018-sentencepiece,
  author = {Kudo, Taku and Richardson, John},
  title = {{SentencePiece}: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing},
  booktitle = {Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations},
  year = {2018},
  pages = {66--71},
  doi = {10.18653/v1/D18-2012}
}
```

### tiktoken

OpenAI, Shantanu Jain, and the tiktoken contributors developed the original tokenizer. TokeNicer follows its byte-level BPE encoding, merge ranks, and special-token behavior. The software citation below credits the names in the upstream copyright notice. [Original implementation](https://github.com/openai/tiktoken) · [Upstream notice](https://github.com/ModelCloud/Tokenicer/blob/main/LICENSE-tiktoken)

```bibtex
@misc{openai2022tiktoken,
  author = {{OpenAI} and Jain, Shantanu},
  title = {tiktoken},
  year = {2022},
  url = {https://github.com/openai/tiktoken}
}
```

### Native engine algorithms

TokeNicer's native engine is an independent implementation. These works
informed its design. The full list, including the GB/s engineering projects,
is in [docs/native-engine.md](https://github.com/ModelCloud/Tokenicer/blob/main/docs/native-engine.md#algorithm-credits).

```bibtex
@inproceedings{kudo-richardson-2018-sentencepiece,
  author = {Kudo, Taku and Richardson, John},
  title = {{SentencePiece}: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing},
  booktitle = {Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations},
  year = {2018},
  pages = {66--71},
  doi = {10.18653/v1/D18-2012}
}

@inproceedings{song-etal-2021-fast-wordpiece,
  author = {Song, Xinying and Salcianu, Alex and Song, Yang and Dopson, Dave and Zhou, Denny},
  title = {Fast WordPiece Tokenization},
  booktitle = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  year = {2021},
  url = {https://arxiv.org/abs/2012.15524}
}

@article{zouhar-etal-2023-formal-bpe,
  author = {Zouhar, Vil{\'e}m and Meister, Clara and Gastaldi, Juan Luis and Du, Li and Vieira, Tim and Sachan, Mrinmaya and Cotterell, Ryan},
  title = {A Formal Perspective on Byte-Pair Encoding},
  journal = {arXiv preprint arXiv:2306.16837},
  year = {2023}
}

@article{you-2025-blockbpe,
  author = {You, Amos},
  title = {BlockBPE: Parallel BPE Tokenization},
  journal = {arXiv preprint arXiv:2507.11941},
  year = {2025}
}

@article{zai-klampanos-2026-peek2,
  author = {Zai, Liu and Klampanos, Iraklis},
  title = {Peek2: Regex-free Byte-level Byte-Pair Encoding Pretokenizer for LLM Inference on Edge Devices},
  journal = {arXiv preprint arXiv:2601.05833},
  year = {2026}
}
```
