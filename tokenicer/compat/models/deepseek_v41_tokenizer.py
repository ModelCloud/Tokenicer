# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read and normalize the vocabulary used by DeepSeek V4.1 Engram."""

from tokenizers import Regex, Tokenizer, normalizers


class Vocabulary:
    def __init__(self, src):
        self.backend_tokenizer = Tokenizer.from_file(str(src))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def compressed_vocabulary(tokenizer):
    # Keep a single space distinct from whitespace removed by Strip.
    sentinel = "\ue000"
    normalize = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex("^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = tokenizer.backend_tokenizer
    groups = {}
    token_map = []
    for token in range(len(tokenizer)):
        text = backend.decode([token], skip_special_tokens=False)
        key = backend.id_to_token(token) if "\ufffd" in text else normalize.normalize_str(text) or text
        token_map.append(groups.setdefault(key, len(groups)))
    return token_map, len(groups)
