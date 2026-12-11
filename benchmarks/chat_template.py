# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the chat-template engine against Jinja2.

Usage:
    python benchmarks/chat_template.py [/path/to/model/dir]

Reports compile and render time for each matching template found under the
model directory. Install Jinja2 separately to run the reference comparison.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from tokenicer.chat_template import Template

DEFAULT_ROOT = Path("/monster/data/model")


def templates(root: Path) -> dict[str, str]:
    if not root.is_dir():
        return {}
    found: dict[str, str] = {}
    for checkpoint in sorted(root.iterdir()):
        if not checkpoint.is_dir():
            continue
        standalone = checkpoint / "chat_template.jinja"
        try:
            if standalone.is_file():
                template = standalone.read_bytes().decode("utf-8")
            else:
                config = checkpoint / "tokenizer_config.json"
                data = json.loads(config.read_text(encoding="utf-8"))
                template = data.get("chat_template") if isinstance(data, dict) else None
        except (OSError, ValueError):
            continue
        if isinstance(template, str) and template.strip():
            found.setdefault(template, checkpoint.name)
    return found


def best_of(function, repeat: int) -> float:
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else DEFAULT_ROOT
    corpus = templates(root)
    if not corpus:
        print(f"no chat templates under {root}")
        return 1
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        print("install jinja2 for the reference comparison")
        return 1
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    context = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "How are you?"},
        ],
        "add_generation_prompt": False,
    }
    print(f"{len(corpus)} templates")
    print(
        f"{'compile us':>11s} {'render us':>10s} {'x compile':>10s} {'x render':>9s}  model"
    )
    totals = [0.0, 0.0, 0.0, 0.0]
    measured = skipped = mismatched = 0
    for source, model in corpus.items():
        try:
            reference = environment.from_string(source)
            ours = Template(source)
            expected = reference.render(context)
            actual = ours.render(context)
        except Exception:  # noqa: BLE001 - skip templates needing more context
            skipped += 1
            continue
        if actual != expected:
            mismatched += 1
            print(f"output mismatch: {model}")
            continue
        measured += 1
        ours_compile = best_of(lambda source=source: Template(source), 5)
        ref_compile = best_of(lambda source=source: environment.from_string(source), 5)
        ours_render = best_of(lambda ours=ours: ours.render(context), 50)
        ref_render = best_of(lambda reference=reference: reference.render(context), 50)
        totals[0] += ours_compile
        totals[1] += ref_compile
        totals[2] += ours_render
        totals[3] += ref_render
        print(
            f"{ours_compile * 1e6:11.1f} {ours_render * 1e6:10.2f} "
            f"{ref_compile / ours_compile:10.1f} {ref_render / ours_render:9.2f}  {model}"
        )
    print(f"{measured} measured, {skipped} skipped, {mismatched} mismatched")
    if not measured:
        print("no chat templates could be measured")
        return 1
    print(
        f"{'TOTAL':>11s} {totals[0] * 1e6:11.1f} {totals[2] * 1e6:10.2f} "
        f"{totals[1] / totals[0]:10.1f} {totals[3] / totals[2]:9.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
