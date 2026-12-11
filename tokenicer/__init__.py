# Copyright 2025 ModelCloud.ai, Qubitium, and contributors
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from importlib import import_module

from sys import implementation as _implementation

if _implementation.name != "cpython":
    raise ImportError("Tokenicer requires CPython 3.10 or newer")

from .local_asset import load_chat_template, load_qwen_bpe  # noqa: E402

_EXPORT_MODULES = {
    "Encoding": ".engines",
    "EngineConfig": ".engines",
    "RuntimeConfig": ".engines",
    "SentencePieceProcessor": ".engines",
    "load_tiktoken_bpe": ".engines",
    "render_chat": ".chat",
    "encode_chat": ".chat",
    "load": ".lean",
    "LeanTokenizer": ".lean",
}


def __getattr__(name):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def abi():
    """Return the ``tokenicer._abi`` capsule for the native C ABI.

    Builds the JIT extension on first use.  Raises ``RuntimeError`` when the
    native engine is unavailable, because the C ABI has no Python fallback.
    """
    from .engines._jit import native
    from .engines.config import EngineConfig

    module = native(EngineConfig())
    if module is None:
        raise RuntimeError(
            "Tokenicer native engine is unavailable; the C ABI needs a working JIT build"
        )
    return module._abi


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [  # noqa: PLE0604 - the dict keys are the exported names
    *_EXPORT_MODULES,
    "abi",
    "load_chat_template",
    "load_qwen_bpe",
]
