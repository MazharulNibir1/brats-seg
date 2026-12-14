"""Load cases ahead of time on threads."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor


def prefetch[Item, Loaded](
    load: Callable[[Item], Loaded], items: Iterable[Item], ahead: int
) -> Iterator[Loaded]:
    """Yield `load(item)` in order, holding at most `ahead` results in memory.

    MONAI's ThreadDataLoader is not used: if loading fails it just ends early, without an error.
    """
    waiting: deque[Future[Loaded]] = deque()
    with ThreadPoolExecutor(ahead) as pool:
        for item in items:
            waiting.append(pool.submit(load, item))
            if len(waiting) == ahead:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
