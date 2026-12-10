from __future__ import annotations
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def span(name: str, timings: dict[str, float]):
    start = perf_counter()
    try: yield
    finally: timings[f"{name}_ms"] = (perf_counter() - start) * 1000

