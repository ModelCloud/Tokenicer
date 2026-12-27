# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native ByteFallback decoding for the package-owned Fuyu tokenizer."""

from ..runtime.tokenization import TokenizersBackend as RuntimeTokenizersBackend
from ..tokenization.owned_bytelevel import OwnedByteLevelDecode
from ..tokenization.saved_graph_encode import SavedGraphEncodeMixin


class TokenizersBackend(SavedGraphEncodeMixin, OwnedByteLevelDecode, RuntimeTokenizersBackend):
    """Owned decode plus a native ID-only encode for plain strings."""
