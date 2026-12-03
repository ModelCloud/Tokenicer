<div align="center">
  <img width="40%" alt="Tokenicer" src="https://github.com/user-attachments/assets/af392964-8d3f-47a6-89e6-337743398051">
</div>

# Tokenicer

Tokenicer loads Hugging Face tokenizers for training and inference. It resolves padding tokens for batching and handles known checkpoint compatibility issues. The returned tokenizer works with the familiar Transformers calls for encoding, decoding, and preparing model inputs.

## Install

```sh
pip install tokenicer
```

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

## Features

- Resolve missing padding information from the tokenizer and model configuration, with explicit padding overrides when needed.
- Preserve the checkpoint’s serialized tokenization when a legacy tokenizer class would produce different IDs.
- Load supported legacy tokenizer formats and apply model-specific compatibility fixes. Running checkpoint Python requires explicit opt-in.
- Use SentencePiece BPE, SentencePiece unigram, and tiktoken-compatible vocabularies directly, with batch encoding and decoding.

## Documentation

- [Tokenizer engines, configuration, and batch processing](docs/tokenizer-engines.md)
- [Checkpoint trust and custom tokenizer classes](docs/tokenizer-trust-policy.md)
- [Preparing tokenizer metadata for a custom loader](docs/tokenizer-preload-metadata.md)
- [Legacy Metaspace](docs/legacy-metaspace.md), [historical SentencePiece checkpoints](docs/historical-sentencepiece.md), [Mistral regex selection](docs/config-selected-mistral-regex.md), and [ERNIE 4.5 VL](docs/ernie-vl-tokenizer-loading.md)
- [Changelog](CHANGELOG.md) and [published releases](https://github.com/ModelCloud/Tokenicer/releases)

## Attributions and citations

Tokenicer’s SentencePiece engine builds on the tokenizer described by Taku Kudo and John Richardson. Its tiktoken-compatible engine builds on the byte-pair tokenizer from OpenAI, Shantanu Jain, and the tiktoken contributors. Please cite the upstream tokenizer you use alongside Tokenicer. [Citation reference and BibTeX](docs/citations.md)
