from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Callable, TypeVar

import psutil


T = TypeVar("T")


@dataclass
class ProfileResult:
    value: object
    elapsed_seconds: float
    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float
    peak_python_memory_mb: float

    def as_dict(self) -> dict[str, float]:
        return {
            "elapsed_seconds": self.elapsed_seconds,
            "rss_before_mb": self.rss_before_mb,
            "rss_after_mb": self.rss_after_mb,
            "rss_delta_mb": self.rss_delta_mb,
            "peak_python_memory_mb": self.peak_python_memory_mb,
        }


def profile_callable(func: Callable[..., T], *args, **kwargs) -> ProfileResult:
    process = psutil.Process()
    rss_before = process.memory_info().rss / (1024**2)
    tracemalloc.start()
    start = time.perf_counter()
    value = func(*args, **kwargs)
    elapsed = time.perf_counter() - start
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = process.memory_info().rss / (1024**2)
    return ProfileResult(
        value=value,
        elapsed_seconds=float(elapsed),
        rss_before_mb=float(rss_before),
        rss_after_mb=float(rss_after),
        rss_delta_mb=float(rss_after - rss_before),
        peak_python_memory_mb=float(peak / (1024**2)),
    )
