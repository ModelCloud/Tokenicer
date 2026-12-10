# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the offline fixture from a clean Comprehensive Rust checkout (polib 1.2.0)."""

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import polib

REVISION = "101e49d8fae9f4b829c3a9eb96a4129e9c306cab"
OUTPUT = Path(__file__).with_name("texts.jsonl.gz")


def main(source):
    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args])

    samples = {}
    for filename in (
        git("ls-tree", "--name-only", REVISION + ":po").decode().splitlines()
    ):
        if not filename.endswith(".po"):
            continue
        entries = polib.pofile(git("show", f"{REVISION}:po/{filename}").decode())
        samples.setdefault("en", set()).update(
            e.msgid for e in entries if not e.obsolete
        )
        samples[filename[:-3]] = {
            e.msgstr for e in entries if e.translated() and e.msgid != e.msgstr
        }
    rows = []
    seen = set()
    for language, texts in sorted(samples.items()):
        candidates = (t for t in texts if t.strip() and t not in seen)
        chosen = sorted(candidates, key=lambda t: hashlib.sha256(t.encode()).digest())[
            :768
        ]
        rows.extend((language, t) for t in chosen)
        seen.update(chosen)
    rows.extend(
        ("edge", text)
        for text in [
            "",
            " \t\r\n\n\u00a0\u2003",
            "a\x00b",
            "é e\u0301 ﬁ Ａ ①",
            "👩🏽‍💻 🇯🇵 ❤️‍🔥",
            "א\u2067العربية\u2069?",
            "<|endoftext|><|endoftext|>",
            "𠀀\U0010ffff",
            *("a" * n for n in (99, 100, 101, 4096)),
            "漢字🙂 " * 1024,
            '{"id":1234567890,"text":"Καλημέρα"}\r\n' * 128,
        ]
    )
    data = "".join(json.dumps({"language": language, "text": text}, ensure_ascii=False) + "\n" for language, text in rows).encode()
    with (
        OUTPUT.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as out,
    ):
        out.write(data)
    print(
        len(rows),
        sum(len(t.encode()) for _, t in rows),
        hashlib.sha256(data).hexdigest(),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
