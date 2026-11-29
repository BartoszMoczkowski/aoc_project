"""Thread-pool helpers that guard OpenCV's internal thread count."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import cv2

T = TypeVar("T")
R = TypeVar("R")


class OpenCVThreadPool:
    """Context manager that runs a ThreadPoolExecutor with cv2 threads pinned to 1."""

    def __init__(self, n_workers: int) -> None:
        self.n_workers = max(1, int(n_workers))
        self.executor: ThreadPoolExecutor | None = None
        self._prev_cv_threads: int | None = None

    def __enter__(self) -> OpenCVThreadPool:
        if self.n_workers > 1:
            self._prev_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(1)
            self.executor = ThreadPoolExecutor(max_workers=self.n_workers)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None
        finally:
            if self._prev_cv_threads is not None:
                cv2.setNumThreads(self._prev_cv_threads)
                self._prev_cv_threads = None


def ordered_map(
    fn: Callable[[T], R],
    items: list[T] | Iterable[T],
    executor: ThreadPoolExecutor | None = None,
    n_workers: int = 1,
) -> Iterator[R]:
    """Map fn over items in order using an existing pool, a local pool, or sequentially."""
    if executor is not None:
        yield from executor.map(fn, items)
        return

    item_list = items if isinstance(items, list) else list(items)
    if n_workers > 1 and len(item_list) > 1:
        with OpenCVThreadPool(n_workers) as pool:
            assert pool.executor is not None
            yield from pool.executor.map(fn, item_list)
        return

    for item in item_list:
        yield fn(item)
