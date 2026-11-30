"""Scheduler-call-local paired-prefix controller, never a process-global hit."""
from contextlib import contextmanager
from contextvars import ContextVar

_CURRENT = ContextVar("recent128_prefix_controller", default=None)


def current_controller():
    return _CURRENT.get()


@contextmanager
def controller_scope(controller):
    token = _CURRENT.set(controller)
    try:
        yield controller
    finally:
        _CURRENT.reset(token)
