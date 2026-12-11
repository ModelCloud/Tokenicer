# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
import os
import sys
from dataclasses import dataclass


_THREAD_CAP = 8


@dataclass(frozen=True)
class EngineConfig:
    """Execution options for a Tokenicer engine."""

    jit: bool = True

    def __post_init__(self):
        if not isinstance(self.jit, bool):
            raise TypeError("jit must be a bool")


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime execution options for batch tokenization.

    ``threads`` is the worker count for batch APIs.  ``0`` (the default) lets
    the engine pick the optimal count for the host; ``1`` runs inline.
    """

    threads: int = 0

    def __post_init__(self):
        if isinstance(self.threads, bool) or not isinstance(self.threads, int):
            raise TypeError("threads must be an int")
        if self.threads < 0:
            raise ValueError("threads must be >= 0; use 0 for the optimal default")


def _logical_cores() -> int:
    return os.cpu_count() or 1


def _physical_cores() -> int:
    logical = _logical_cores()
    if sys.platform.startswith("linux"):
        try:
            allowed = sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            allowed = list(range(logical))
        keys = set()
        cap = min(logical, _THREAD_CAP)
        for cpu in allowed:
            try:
                with open(
                    f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list",
                    encoding="ascii",
                ) as stream:
                    first = stream.read().strip().split(",", 1)[0].split("-", 1)[0]
                keys.add(int(first))
            except (OSError, ValueError):
                keys.add(cpu)
            if len(keys) >= cap:
                break
        if keys:
            return min(len(keys), logical)
    return logical


def default_threads() -> int:
    """Optimal batch worker count for the current host.

    Physical cores, not SMT siblings, with a small cap: beyond that the
    per-item regex and merge work is smaller than the scheduling overhead.
    """
    return max(1, min(_physical_cores(), _THREAD_CAP))
