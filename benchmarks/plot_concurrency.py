# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the 1-1024 concurrent-request charts.

Usage:
    python benchmarks/bench_concurrency.py /path/to/checkpoint > conc1.txt
    python benchmarks/bench_concurrency.py /path/to/checkpoint > conc2.txt
    python benchmarks/plot_concurrency.py docs/assets/concurrency.svg \
        conc1.txt conc2.txt

When several runs are given, each level keeps the best throughput observed,
which filters the scheduler noise of a shared host.  Output format follows the
destination suffix (``.svg`` or ``.png``).
"""

from __future__ import annotations

import sys
from pathlib import Path

LEVELS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
OPS = ("encode", "decode")
ENGINES = ("tokenicer", "hf-rust")


def parse(paths: list[Path]) -> dict[tuple[str, str, int], float]:
    best: dict[tuple[str, str, int], float] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 6 or parts[0] not in OPS or parts[1] not in ENGINES:
                continue
            key = (parts[0], parts[1], int(parts[2]))
            best[key] = max(best.get(key, 0.0), float(parts[5]))
    return best


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best = parse([Path(value) for value in argv[2:]])
    colors = {"tokenicer": "#1f77b4", "hf-rust": "#ff7f0e"}
    names = {"tokenicer": "Tokenicer", "hf-rust": "HF tokenizers 1.0rc"}

    # One full-width panel per chart, stacked vertically and x-aligned.
    fig, axes = plt.subplots(3, 1, figsize=(15, 16), constrained_layout=True)
    for axis, op in zip(axes[:2], OPS):
        for engine in ENGINES:
            values = [best.get((op, engine, level), 0.0) for level in LEVELS]
            axis.plot(
                LEVELS,
                values,
                marker="o",
                linewidth=2,
                label=names[engine],
                color=colors[engine],
            )
        axis.set_xscale("log", base=2)
        axis.set_xticks(LEVELS)
        axis.set_xticklabels([str(level) for level in LEVELS])
        axis.set_xlabel("Concurrent requests")
        axis.set_ylabel("MB/s (higher is better)")
        axis.set_title(f"{op.capitalize()} throughput vs concurrency")
        axis.legend()
        axis.grid(alpha=0.25)

    speedup = axes[2]
    for op, style in (("encode", "-"), ("decode", "--")):
        values = []
        for level in LEVELS:
            ours = best.get((op, "tokenicer", level), 0.0)
            theirs = best.get((op, "hf-rust", level), 0.0)
            values.append(ours / theirs if theirs else 0.0)
        speedup.plot(
            LEVELS,
            values,
            marker="o",
            linewidth=2,
            linestyle=style,
            label=f"Tokenicer vs HF ({op})",
        )
    speedup.axhline(1.0, color="black", linewidth=1, linestyle=":")
    speedup.text(
        0.01,
        1.02,
        "parity",
        transform=speedup.get_yaxis_transform(),
        fontsize=8,
        va="bottom",
    )
    speedup.set_xscale("log", base=2)
    speedup.set_xticks(LEVELS)
    speedup.set_xticklabels([str(level) for level in LEVELS])
    speedup.set_xlabel("Concurrent requests")
    speedup.set_ylabel("Tokenicer speedup (x, higher is better)")
    speedup.set_title("Tokenicer speedup vs concurrency")
    speedup.legend()
    speedup.grid(alpha=0.25)

    fig.suptitle(
        "Tokenicer vs HF tokenizers 1.0rc, 1-1024 concurrent requests", fontsize=16
    )
    fig.supxlabel(
        "Each request encodes/decodes a 64 KiB batch on one thread; the outer "
        "concurrency provides the parallelism.",
        fontsize=10,
    )
    output = Path(argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
