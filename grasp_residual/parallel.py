"""Play several seeds at once, each in its own process.

The room is rebuilt for every seed, so the seeds cannot share one environment.
A pool keeps the processes and returns each result next to the seed that
produced it.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def zip_seeds(seeds: Sequence[int], results: Sequence[R]) -> dict[int, R]:
  """Pair each seed with the result at the same index."""
  if len(results) != len(seeds):
    raise RuntimeError(f"{len(seeds)} seeds went out and {len(results)} came back")
  return {int(seed): result for seed, result in zip(seeds, results, strict=True)}


def sleep_job(seconds: float) -> float:
  """Block for ``seconds`` and return them. A test uses this to see overlap."""
  time.sleep(seconds)
  return seconds


def echo_seed(payload: tuple[Any, ...]) -> int:
  """Return the seed in a rollout payload. Odd seeds wait, so finish order moves."""
  seed = int(payload[2])
  time.sleep(0.05 if seed % 2 else 0.0)
  return seed


def _ping(item: int) -> int:
  return item


class SeedPool:
  """Up to ``workers`` calls of ``fn`` at once. One worker stays in this process."""

  def __init__(
    self,
    workers: int,
    fn: Callable[[T], R],
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
  ) -> None:
    if workers < 1:
      raise ValueError("workers starts at 1")
    self._fn = fn
    self._workers = workers
    self._pool: ProcessPoolExecutor | None = None
    self._closed = False
    if workers == 1:
      if initializer is not None:
        initializer(*initargs)
      return
    self._pool = ProcessPoolExecutor(
      max_workers=workers,
      mp_context=mp.get_context("spawn"),
      initializer=initializer,
      initargs=initargs,
    )

  def map(self, items: Iterable[T]) -> list[R]:
    """Run ``fn`` on each item. The list follows ``items``."""
    if self._closed:
      raise RuntimeError("the pool is closed")
    pending = list(items)
    if self._pool is None:
      return [self._fn(item) for item in pending]
    return list(self._pool.map(self._fn, pending))

  def warm(self) -> None:
    """Start the processes so the first seeds are not waiting on imports."""
    if self._pool is None:
      return
    list(self._pool.map(_ping, range(self._workers)))

  def close(self) -> None:
    self._closed = True
    pool = self._pool
    self._pool = None
    if pool is not None:
      pool.shutdown(wait=True)

  def __enter__(self) -> SeedPool:
    return self

  def __exit__(self, *exc: object) -> bool:
    self.close()
    return False
