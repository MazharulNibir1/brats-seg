"""Load cases ahead of time on threads, keep some in memory, and plan the memory first."""

import math
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count, islice

import numpy as np

from brats_seg.config import LoaderConfig, TrainingConfig
from brats_seg.data.dataset import Case
from brats_seg.data.transforms import ORDER_STREAM, Sample

BYTES_PER_VOXEL = 4 * 2 + 1  # four fp16 scans and a uint8 label map
PROCESS_GIB = 3.0  # Python, CUDA libraries and the models while loading; an estimate
LOADING_GIB = 0.45  # highest use while one thread reads a 240x240x155 case; measured
PROGRESS_EVERY = 50


def prefetch[Item, Loaded](
    load: Callable[[Item], Loaded], items: Iterable[Item], ahead: int, threads: int | None = None
) -> Iterator[Loaded]:
    """Yield `load(item)` in order, holding at most `ahead` results in memory.

    MONAI's ThreadDataLoader is not used: if loading fails it just ends early, without an error.
    """
    waiting: deque[Future[Loaded]] = deque()
    pool = ThreadPoolExecutor(threads or ahead)
    try:
        for item in items:
            waiting.append(pool.submit(load, item))
            if len(waiting) == ahead:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    finally:
        pool.shutdown(cancel_futures=True)


@dataclass(frozen=True)
class MemoryPlan:
    cached_cases: int
    cache_gib: float
    total_gib: float


def plan_memory(
    train: list[Case], boxes: dict[str, list[int]], minimum: int, config: LoaderConfig
) -> MemoryPlan:
    """Predict memory use from the measured brain boxes. Raises if it is over either limit."""
    if missing := [case.name for case in train if not boxes.get(case.name)]:
        raise ValueError(
            f"no measured brain box for {len(missing)} cases, such as {missing[0]}. "
            "Run `inspect` without --limit first."
        )
    sizes = [
        BYTES_PER_VOXEL * math.prod(max(length, minimum) for length in boxes[case.name]) / 2**30
        for case in train
    ]
    cached = round(config.cache_rate * len(train))
    cache = sum(sizes[:cached])
    queued = (config.cases_ahead + config.threads) * max(sizes)  # train and val queues
    total = cache + queued + config.threads * LOADING_GIB + PROCESS_GIB
    if cache >= config.max_cache_gib or total >= config.max_memory_gib:
        raise ValueError(
            f"{cached} cached cases need {cache:.1f} GiB (limit {config.max_cache_gib}) and "
            f"{total:.1f} GiB in total (limit {config.max_memory_gib}). Lower loader.cache_rate."
        )
    return MemoryPlan(cached, cache, total)


class CachedCases:
    """Loads a case, or returns it from memory if it is one of the first `limit`."""

    def __init__(
        self, load: Callable[[Case], Sample], cases: list[Case], limit: int, threads: int
    ) -> None:
        self._load = load
        self._kept: dict[str, Sample] = {}
        kept = cases[:limit]
        for case, sample in zip(kept, prefetch(load, kept, threads), strict=True):
            self._kept[case.name] = sample
            if len(self._kept) % PROGRESS_EVERY == 0 or len(self._kept) == limit:
                print(f"cached {len(self._kept)}/{limit} cases", flush=True)

    def __call__(self, case: Case) -> Sample:
        return self._kept.get(case.name) or self._load(case)


def training_order(cases: int, seed: int, position: int) -> Iterator[int]:
    """Case numbers from `position` onwards: every case once per pass, reshuffled each pass."""
    epoch, skip = divmod(position, cases)
    for number in count(epoch):
        yield from np.random.default_rng((seed, ORDER_STREAM, number)).permutation(cases)[skip:]
        skip = 0


class TrainBatches:
    """(step, samples) for steps `first` to `steps` - 1. The length counts the skipped steps too.

    `wait_seconds` is the total time that training has waited for data.
    """

    def __init__(
        self,
        cases: list[Case],
        load: Callable[[Case], Sample],
        training: TrainingConfig,
        loader: LoaderConfig,
        first: int,
        steps: int,
    ) -> None:
        self._cases, self._load, self._loader = cases, load, loader
        self._seed, self._size = training.seed, training.batch_size
        self._first, self._steps = first, steps
        self.wait_seconds = 0.0

    def __len__(self) -> int:
        return self._steps

    def __iter__(self) -> Iterator[tuple[int, list[Sample]]]:
        order = training_order(len(self._cases), self._seed, self._first * self._size)
        wanted = (self._cases[i] for i in islice(order, (self._steps - self._first) * self._size))
        samples = prefetch(self._load, wanted, self._loader.cases_ahead, self._loader.threads)
        for step in range(self._first, self._steps):
            start = time.perf_counter()
            batch = list(islice(samples, self._size))
            self.wait_seconds += time.perf_counter() - start
            yield step, batch


class ValidationCases:
    def __init__(self, cases: list[Case], load: Callable[[Case], Sample], threads: int) -> None:
        self._cases, self._load, self._threads = cases, load, threads

    def __len__(self) -> int:
        return len(self._cases)

    def __iter__(self) -> Iterator[Sample]:
        return prefetch(self._load, self._cases, self._threads)
