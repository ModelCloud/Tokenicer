<div align="center">
  <img width="40%" alt="Tokenicer" src="https://github.com/user-attachments/assets/af392964-8d3f-47a6-89e6-337743398051">
</div>

# Tokenicer

Tokenicer loads Hugging Face tokenizers for training and inference. It resolves padding tokens for batching and handles known checkpoint compatibility issues. The returned tokenizer works with the familiar Transformers calls for encoding, decoding, and preparing model inputs.

## Install

Install the Transformers integration for `Tokenicer.load`, `render_chat`, and `SentencePieceBackend`.

```sh
pip install 'tokenicer[transformers]'
```

Install `tokenicer` for serialized tokenizer graphs and the native SentencePiece and BPE engines. Add the `moses` extra for BioGPT and XLM vocabularies or `roformer` for RoFormer Chinese word segmentation. XLM also uses language-specific segmenters for Chinese, Japanese and Thai.

## Load and tokenize a batch

Pass a Hugging Face model ID or a local checkpoint directory to `Tokenicer.load`. The attention mask identifies which positions contain input tokens and which contain padding.

```python
from tokenicer import Tokenicer

tokenizer = Tokenicer.load("Qwen/Qwen2.5-0.5B-Instruct")
batch = tokenizer(["Hello", "How are you?"], padding=True, return_attention_mask=True)
print(batch["input_ids"])
print(batch["attention_mask"])
```

## Use an existing Transformers tokenizer

If your application already has a model and its tokenizer, pass both the tokenizer and the model config. You can then pass the resulting batch directly to the model.

```python
from tokenicer import Tokenicer

def prepare_inputs(model, tokenizer, prompts):
    tokenizer = Tokenicer.load(tokenizer, model_config=model.config)
    return tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
```

## Render chats through a tokenizer or processor

`render_chat(tokenizer, messages, tokenize=False)` returns the provider’s rendered prompt. It also forwards tokenization options, including assistant masks, to providers that support them. Applications can pass `compile_template=` with a compatible compiler to render simple, single-line text templates. Requests outside that subset use the provider’s chat formatter.

## Features

- Resolve missing padding information from the tokenizer and model configuration, with explicit padding overrides when needed.
- Preserve the checkpoint’s serialized tokenization when a legacy tokenizer class would produce different IDs.
- Load supported legacy tokenizer formats and apply model-specific compatibility fixes. Running checkpoint Python requires explicit opt-in.
- Use SentencePiece BPE, SentencePiece unigram, and tiktoken-compatible vocabularies directly, with batch encoding and decoding.

## Native GIL-free BPE engine

The tiktoken-compatible `Encoding` uses a clean-room C engine that is compiled
on first use into the JIT cache. Tokenicer publishes source wheels only, so
nothing is compiled during `pip install`.

- PyPcre's PCRE2 JIT C ABI and an immutable BPE table, with the GIL released
  for the whole encode path. Tokenicer consumes PyPcre's ABI rather than
  linking or binding PCRE2 itself.
- Safe concurrent calls on free-threaded CPython (`PYTHON_GIL=0`); the module
  declares `Py_MOD_GIL_NOT_USED`.
- Thread-local piece cache, heap-based merging, and a parallel
  `encode_ordinary_batch`.
- Validated against `tiktoken` and the Tokenicer corpus, including adversarial
  Unicode, long pieces, and missing-byte `KeyError` behavior.
- On the Tokenicer corpus with a Qwen vocabulary the native engine is roughly
  6x faster than `tiktoken` and 1.3x faster than Rust `tokenizers` 1.0rc at
  1M-character encode, and roughly 2x faster than Rust `tokenizers` 1.0rc at
  1M-token decode. It scales across cores in batch mode.

See [the native engine design, memory-safety notes, and algorithm credits](docs/native-engine.md).

## Lean loading (no Transformers tokenizer APIs)

`tokenicer.load()` reads a checkpoint's own `tokenizer.json`,
`tokenizer.model`, and `tokenizer_config.json` and builds a Tokenicer engine.
It does not import `transformers` or the Hugging Face `tokenizers` runtime and
does not call `from_pretrained`.

```python
from tokenicer import load

tokenizer = load("/path/to/checkpoint")
ids = tokenizer.encode("Hello world", add_special_tokens=False)
batch = tokenizer(["Hello", "How are you?"], padding=True)
```

Byte-level BPE (Qwen, Llama-3, DeepSeek, GPT-2) and SentencePiece BPE/unigram
models are supported, with special tokens, padding, truncation, and chat
templates. See [lean loading](docs/lean-loading.md).

## Documentation

- [Tokenizer engines, configuration, and batch processing](docs/tokenizer-engines.md)
- [Native GIL-free BPE engine](docs/native-engine.md)
- [Lean loading without Transformers tokenizer APIs](docs/lean-loading.md)
- [Checkpoint trust and custom tokenizer classes](docs/tokenizer-trust-policy.md)
- [Preparing tokenizer metadata for a custom loader](docs/tokenizer-preload-metadata.md)
- [Legacy Metaspace](docs/legacy-metaspace.md), [historical SentencePiece checkpoints](docs/historical-sentencepiece.md), [Mistral regex selection](docs/config-selected-mistral-regex.md), and [ERNIE 4.5 VL](docs/ernie-vl-tokenizer-loading.md)
- [Changelog](CHANGELOG.md) and [published releases](https://github.com/ModelCloud/Tokenicer/releases)

## Attributions and citations

Please cite Tokenicer and the upstream tokenizer you use.

### SentencePiece

Taku Kudo and John Richardson presented SentencePiece at EMNLP 2018. Tokenicer follows the original project’s model format, normalization rules, and BPE and unigram segmentation behavior. [Paper](https://aclanthology.org/D18-2012/) · [Original implementation](https://github.com/google/sentencepiece)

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

OpenAI, Shantanu Jain, and the tiktoken contributors developed the original tokenizer. Tokenicer follows its byte-level BPE encoding, merge ranks, and special-token behavior. The software citation below credits the names in the upstream copyright notice. [Original implementation](https://github.com/openai/tiktoken) · [Upstream notice](LICENSE-tiktoken)

```bibtex
@misc{openai2022tiktoken,
  author = {{OpenAI} and Jain, Shantanu},
  title = {tiktoken},
  year = {2022},
  url = {https://github.com/openai/tiktoken}
}
```

### Native engine algorithms

Tokenicer's native engine is an independent clean-room implementation. These
works informed its design; no source code was copied. The full list, including
the GB/s engineering projects, is in
[docs/native-engine.md](docs/native-engine.md#algorithm-credits).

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

### Tokenicer

```bibtex
@misc{modelcloud2025tokenicer,
  author = {{ModelCloud.ai} and {Tokenicer contributors}},
  title = {Tokenicer},
  year = {2025},
  url = {https://github.com/ModelCloud/Tokenicer}
}
```

### Encode and decode a serialized local tokenizer

`load_serialized` applies the normalizer, pre-tokenizer, vocabulary, post-processor and decoder stored in the supplied file. It also handles Tokenicer’s legacy Metaspace translation. Pass the file explicitly to select these semantics. Use `load_chat_template` for an explicit local Jinja file. `Tokenicer.load` handles checkpoint integration and template discovery.

```python
from tokenicer import load_serialized

tokenizer = load_serialized("/path/to/checkpoint/tokenizer.json")
ids = tokenizer.encode("Hello", add_special_tokens=True)
text = tokenizer.decode(ids, skip_special_tokens=True)
```

The `tokenicer-serialized` wheel exposes this same API through `from tokenicer_serialized import load_serialized` and depends directly on `tokenizers`. Build and install it from a Tokenicer source checkout with a supported version of Setuptools.

```sh
python -m pip install 'setuptools>=84.2.1,<85'
python scripts/build_serialized_wheel.py
python -m pip install dist/tokenicer_serialized-*.whl
```

Install the wheel with the `chat` extra to render a local chat template without Transformers. [Standalone chat rendering](docs/tokenizer-engines.md#render-a-local-chat-template)

The base Tokenicer distribution includes `from tokenicer import load_serialized` and depends directly on `tokenizers` for this API. Its local SentencePiece and BPE loaders are available from `tokenicer.local_asset`.

Install the wheel with its `native` extra to encode directly from local SentencePiece models and BPE rank files. [Local assets and the CPython JIT](docs/tokenizer-engines.md#standalone-wheel)
