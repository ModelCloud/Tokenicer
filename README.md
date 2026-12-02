<div align=center>


<img width="40%" alt="image" src="https://github.com/user-attachments/assets/af392964-8d3f-47a6-89e6-337743398051" />
<h1 align="center">Toke(n)icer</h1>
</div>

<p align="center">A (nicer) tokenizer you want to use for model inference and training: with all known peventable gotchas normalized or auto-fixed.</p>
<p align="center">
    <a href="https://github.com/ModelCloud/Tokenicer/releases" style="text-decoration:none;"><img alt="GitHub release" src="https://img.shields.io/github/release/ModelCloud/Tokenicer.svg"></a>
    <a href="https://pypi.org/project/tokenicer/" style="text-decoration:none;"><img alt="PyPI - Version" src="https://img.shields.io/pypi/v/tokenicer"></a>
    <a href="https://pepy.tech/projects/tokenicer" style="text-decoration:none;"><img src="https://static.pepy.tech/badge/tokenicer" alt="PyPI Downloads"></a>
    <a href="https://github.com/ModelCloud/tokenicer/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/tokenicer"></a>
    <a href="https://huggingface.co/modelcloud/"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-ModelCloud-%23ff8811.svg"></a>
</p>

## CPU tokenizer kernels

Tokenicer 0.0.23 compiles its SentencePiece normalization, BPE and unigram loops
and its tiktoken byte-pair merge to a C extension on first engine construction.
The build uses Cython, setuptools, a host C compiler and Python development
headers. Subsequent processes reuse the compiled module. The default mode
logs a build failure once per process and uses the Python implementation.

JIT is enabled by default with `EngineConfig(jit=True)`. To select the Python
kernels for one engine, pass its constructor an explicit configuration.

```python
from tokenicer import EngineConfig, SentencePieceProcessor

processor = SentencePieceProcessor(model_file="tokenizer.model", engine_config=EngineConfig(jit=False))
```

`Encoding` and `SentencePieceBackend` accept the same `engine_config` keyword.
Engines with different configurations can run in the same process. Compiled
extensions are cached under `~/.cache/tokenicer/jit`.

On free-threaded CPython the extension supports concurrent calls on a shared
engine with the GIL disabled. Each SentencePiece encode or decode, including
a batch, uses one model snapshot even when another thread reloads the processor.
Calls through wrappers sharing a Transformers tokenizer are serialized because
the provider changes padding and truncation settings during encoding. Accessing
the raw provider via `.tokenizer` bypasses that coordination.

## News
* 0.0.20 candidate (unreleased): [Prepare legacy Metaspace JSON before construction](docs/legacy-metaspace.md), preserving source bytes and caller options through an immutable derived cache. Direct tokenizer retries/serialized rebuilds no longer retain Auto-only model configs that break JSON saving.
* 0.0.18: Respect supplied text `config`/`model_config` when defaulting the Mistral regex repair; preserve original MiniCPM token IDs when old checkpoint JSON omits `model_type`. Explicit `fix_mistral_regex` overrides and affected Mistral-family defaults are unchanged. See [config-selected regex correction](docs/config-selected-mistral-regex.md).
* 0.0.19: [`Tokenicer.prepare_load_kwargs(path, **kwargs)`](docs/tokenizer-preload-metadata.md) prepares legacy AddedToken metadata before native or package-owned tokenizer construction, preserving explicit caller values and selected Hub assets.
* 0.0.19: [Historical identity-SentencePiece BPE conversion](docs/historical-sentencepiece.md) is explicit opt-in (`normalize_sentencepiece=True`, default off); native Llama keeps authoritative serialized SP pipelines and declared special-token IDs across reloads.
* 0.0.17 security follow-up: [Tokenizer trust policy](docs/tokenizer-trust-policy.md) applies to every fallback. Unknown custom tokenizer classes fail closed without explicit trust or an already loaded instance; retries never turn trust on.
* 11/17/2026 0.0.17: [Load legacy ERNIE 4.5 VL tokenizers natively](docs/ernie-vl-tokenizer-loading.md) without checkpoint Python; normalize image/video tokens and chat placeholders. SentencePiece-only bundles require `sentencepiece` and `protobuf`.
* 10/15/2026 [0.0.16](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.16): Keep the tokenization of the checkpoint's serialized `tokenizer.json` when a `*TokenizerFast` class resolves to a legacy tokenizer that rebuilds its own backend. Fixes `DeepSeek-R1-Distill-Llama-*` and other Llama-3-style checkpoints loaded from a local directory, where every word lost its leading whitespace.
* 07/22/2026 [0.0.14](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.14): Auto-fix affected Mistral-family tokenizer regexes, including Laguna S 2.1.
* 03/03/2026 [0.0.7](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.7): Fix Qwen 3.5 MoE compat.
* 02/09/2026 [0.0.6](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.6): Fix ChatGLM compat. 
* 09/04/2025 [0.0.5](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.5): Fix `pad_token_id` detection for `LongCat` model. 
* 02/21/2025 [0.0.4](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.4): ⚡ Now `tokenicer` instance dynamically inherits the `native` `tokenizer.__class__` of tokenizer passed in or loaded via our `tokenicer.load()` api. CI now tests tokenizer compat from `64` different models.



* 02/10/2025 [0.0.2](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.2): 🤗 Initial release!

## Features:

* Compatible with all HF `Transformers` recognized tokenizers
* [Checkpoint tokenizer Python requires explicit `trust_remote_code=True`](docs/tokenizer-trust-policy.md). The default and `None` fail closed for unknown custom classes; a serialized backend alone does not establish custom/scientific normalization semantics. Already loaded tokenizer instances retain their implementation.
* Loads the tokenizer the checkpoint asks for: a checkpoint that declares a `*TokenizerFast` class keeps the tokenization of its serialized `tokenizer.json`, even when `Transformers` aliases that name to a legacy class that rebuilds its own backend (`LlamaTokenizer` hardcodes a sentencepiece `Metaspace` pre-tokenizer, which drops the leading whitespace of every word for Llama-3-style checkpoints). Pass `prefer_serialized_tokenizer=False` to keep the class `Transformers` resolves.
* Auto-fix `models` not setting `padding_token`
* Auto-Fix `models` released with wrong `padding_token`: many `models` incorrectly use `eos_token` as `pad_token` which leads to subtle and hidden errors in post-training and inference when `batching` is used which is almost always.
* Zero external dependency outside of `Transformers`
  
## Upcoming Features:

* Add `automatic` tokenizer validation to `model` `training` and subsequent `inference` so that not only tokenizer config but actual `decode`/`encode` are 100% re-validated on model load. Often the case, `inference` and `training` engines modifies the traditional tokenizers causing subtle and inaccurate output when `inference` performed on a platform that is disjointed from the `trainer`. 

## Install

### PIP/UV 

```bash
pip install -v tokenicer
uv pip install -v tokenicer
```

### Install from source

```bash
# clone repo
git clone https://github.com/ModelCloud/Tokencier.git && cd Tokenicer

# compile
pip install -v . 
```

## Usage

* Replace all calls to `AutoTokenizer.from_pretrained()` with `Tokenizer.load()`: args are 100% compatible with `AutoTokenizer`

```py
# Replace `AutoTokenizer.from_pretrained()`
# from tokenizer import AutoTokenizer
# tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')

# With `Tokenicer.load()`
from tokenicer import Tokenicer

# Returns `Tokenicer` instance that inherits original `Qwen2TokenizerFast` type.
tokenizer = Tokenicer.load('Qwen/Qwen2.5-0.5B-Instruct')

# That's it! Toke(n)icer has auto-fixed Qwen2.5-0.5B-Instruct's incorrect `pad_token`.
# Now this this model can be `trained` and `inferenced` correctly with `batch` and `masks`.
# Now use the new tokenizer like any normal HF PretrainedTokenizer(Fast)
print(f"pad_token: `{tokenizer.pad_token}`")
```

* If you already have a loaded or composite config, pass it directly so Tokenicer
  can normalize the resolved text config in-place:

```py
tokenizer = Tokenicer.load(tokenizer, model_config=model.config)
```

* Tokenizer classes are validated against the checkpoint's serialized `tokenizer.json`.
  Checkpoints that declare a `*TokenizerFast` class never fall back to a legacy class that
  tokenizes differently:

```py
tokenizer = Tokenicer.load('deepseek-ai/DeepSeek-R1-Distill-Llama-8B')
print(tokenizer('Hello world, this is a test.')['input_ids'])
# [9906, 1917, 11, 420, 374, 264, 1296, 13]

# Opt out and keep whatever class `Transformers` resolves for the checkpoint:
tokenizer = Tokenicer.load('deepseek-ai/DeepSeek-R1-Distill-Llama-8B', prefer_serialized_tokenizer=False)
```

## Citation

```
@misc{gptqmodel,
    author = {ModelCloud.ai and qubitium@modelcloud.ai},
    title = {Toke(n)icer},
    year = {2025},
    publisher = {GitHub},
    journal = {GitHub repository},
    howpublished = {\url{https://github.com/modelcloud/tokenicer}},
    note = {Contact: qubitium@modelcloud.ai}
}

The [engine corpus and benchmark](benchmarks/corpus/README.md) compare Python and JIT tokenization against native SentencePiece and tiktoken on multilingual inputs.
