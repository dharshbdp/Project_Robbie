"""Request-local status events. Counts describe completed items in the current batch."""

from contextlib import contextmanager
from contextvars import ContextVar

_sink = ContextVar("progress_sink", default=None)


@contextmanager
def report_to(callback):
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


def progress(message: str, completed: int = 0, total: int = 0):
    sink = _sink.get()
    if sink is not None:
        sink({"message": " ".join(message.split()), "completed": completed, "total": total})


def tracked(items, label):
    """Announce an item before starting it and count it only after the loop body."""
    total = len(items)
    for index, item in enumerate(items):
        progress(label(item), index, total)
        yield item
    if total:
        progress(label(items[-1]), total, total)
