# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Fuse decoding for the package-owned OmniASR LLM tokenizer."""

from tokenicer.compat.runtime.tokenization import TokenizersBackend as _RustTokenizersBackend
from tokenicer.compat.tokenization.owned_bytelevel import _EXPLICIT_PIPELINE, OwnedByteLevelDecode
from tokenicer.compat.tokenization.saved_graph_encode import SavedGraphEncodeMixin, saved_graph_supported
from tokenicer.runtime import owned_fuse_decode


class TokenizersBackend(SavedGraphEncodeMixin, OwnedByteLevelDecode, _RustTokenizersBackend):
    def _enable_owned_decode(self, factory):
        state = factory(self._tokenizer)
        if state is not None:
            self._owned_decode = state


def select_owned_provider(provider, load_kwargs):
    if (
        provider is _RustTokenizersBackend
        and load_kwargs.get("use_fast") is not False
        and not _EXPLICIT_PIPELINE.intersection(load_kwargs)
        and saved_graph_supported()
    ):
        return TokenizersBackend, owned_fuse_decode
    return provider, None


def load_owned_provider(src, **kwargs):
    """Load the owned OmniASR backend and enable native Fuse decoding when available."""
    from tokenicer.compat.tokenization._hf_assets import load_provider as load_tokenizer_provider

    provider, factory = select_owned_provider(_RustTokenizersBackend, kwargs)
    tokenizer = load_tokenizer_provider(provider, src, **kwargs)
    if factory is not None and type(tokenizer) is provider:
        tokenizer._enable_owned_decode(factory)
    return tokenizer
