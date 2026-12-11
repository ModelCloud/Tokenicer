# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the small/medium/large speedup charts from benchmark output.

Usage:
    python benchmarks/bench_vs_tiktoken_hf.py /path/to/checkpoint > bench.txt
    python benchmarks/plot_speedup.py bench.txt docs/assets/speedup.svg

The chart is generated from the text tables the benchmark already prints, so
the figure and the numbers in the docs come from the same run.  The output
format follows the destination suffix (``.svg`` or ``.png``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pcre

ROW = pcre.compile(
    r"^(?P<case>.+?)\s+(?P<engine>tokenicer|tiktoken|hf-rust)\s+"
    r"(?P<ms>[\d.]+)\s+(?P<mbs>[\d.]+)\s+(?P<mtok>[\d.]+)$"
)
SECTIONS = {"ENCODE", "DECODE", "BATCH ENCODE", "BATCH DECODE"}
ENCODE_ORDER = ["small", "medium", "128K", "512K", "1M"]
DECODE_ORDER = ["small", "medium", "128K", "512K", "1M"]


def parse(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    data: dict[str, dict[str, dict[str, float]]] = {}
    section = None
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped in SECTIONS:
            section = stripped
            data.setdefault(section, {})
            continue
        match = ROW.match(line)
        if not match or section is None:
            continue
        case = match.group("case").strip()
        data[section].setdefault(case, {})[match.group("engine")] = {
            "ms": float(match.group("ms")),
            "mbs": float(match.group("mbs")),
        }
    return data


def short(label: str) -> str:
    return label.split("(")[0].strip()


def ordered(cases: dict, order: list[str]) -> list[str]:
    return [case for case in cases if any(case.startswith(key) for key in order)]


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = parse(Path(argv[1]))
    encode = data["ENCODE"]
    decode = data["DECODE"]
    encode_cases = ordered(encode, ENCODE_ORDER)
    decode_cases = ordered(decode, DECODE_ORDER)

    # One full-width panel per chart, stacked vertically.  Every panel uses the
    # same x positions and limits, so bars line up from row to row.
    fig, axes = plt.subplots(4, 1, figsize=(15, 22), constrained_layout=True)
    colors = {"tokenicer": "#1f77b4", "hf-rust": "#ff7f0e", "tiktoken": "#7f7f7f"}
    names = {
        "tokenicer": "Tokenicer",
        "hf-rust": "HF tokenizers 1.0rc",
        "tiktoken": "tiktoken",
    }
    panels = (
        (encode_cases, encode, "Encode", "throughput"),
        (encode_cases, encode, "Encode", "speedup"),
        (decode_cases, decode, "Decode", "throughput"),
        (decode_cases, decode, "Decode", "speedup"),
    )
    for axis, (cases, table, title, kind) in zip(axes, panels):
        labels = [short(case) for case in cases]
        if kind == "throughput":
            width = 0.26
            for offset, engine in enumerate(("tokenicer", "hf-rust", "tiktoken")):
                values = [table[case][engine]["mbs"] / 1000.0 for case in cases]
                positions = [x + (offset - 1) * width for x in range(len(cases))]
                axis.bar(
                    positions,
                    values,
                    width,
                    label=names[engine],
                    color=colors[engine],
                )
            axis.set_ylabel("GB/s (decimal)")
            axis.set_title(f"{title} throughput, one core (higher is better)")
        else:
            # Bar height is Tokenicer's speedup over that engine, so a taller
            # bar always means Tokenicer is faster.
            for offset, engine in enumerate(("hf-rust", "tiktoken")):
                values = [
                    table[case][engine]["ms"] / table[case]["tokenicer"]["ms"]
                    for case in cases
                ]
                positions = [x + (offset - 0.5) * 0.34 for x in range(len(cases))]
                axis.bar(
                    positions,
                    values,
                    0.34,
                    label=f"Tokenicer vs {names[engine]}",
                    color=colors[engine],
                )
                for x, value in zip(positions, values):
                    axis.text(
                        x,
                        value,
                        f"{value:.2f}x",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )
            axis.axhline(1.0, color="black", linewidth=1, linestyle="--")
            axis.text(
                0.01,
                1.02,
                "parity",
                transform=axis.get_yaxis_transform(),
                fontsize=8,
                va="bottom",
            )
            axis.set_ylabel("Tokenicer speedup (x, higher is better)")
            axis.set_title(f"{title}: Tokenicer is Nx faster")
        axis.set_xticks(range(len(cases)))
        axis.set_xticklabels(labels)
        axis.set_xlim(-0.5, len(cases) - 0.5)
        axis.legend(loc="best")
        axis.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Tokenicer native engine vs tiktoken and HF tokenizers 1.0rc", fontsize=16
    )
    fig.supxlabel(
        "Speedup rows: bar height is how many times faster Tokenicer is "
        "(higher is better).",
        fontsize=10,
    )
    output = Path(argv[2])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
