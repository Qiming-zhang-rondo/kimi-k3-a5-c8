"""Observe native Mooncake send completion without consuming scheduler events.

Reviewed VA c09d3e20 ``mooncake_connector.py``: KVCacheTaskTracker methods
``update_done_task_count`` (198-211) and ``add_not_transfer_request`` (193-196)
publish into ``finished_requests`` under ``done_task_lock``. Its destructive
``get_and_clear_finished_requests`` also checks timeouts; neither operation is
used here. Notifications run only after the original completion method returns,
so the bridge is never called while its native lock is held.
"""
from functools import wraps

_MARKER = "_recent128_send_progress_bridge"


def observe_native_done(thread):
    """Return a locked copy of already-finished IDs, leaving native state intact."""
    tracker = getattr(thread, "task_tracker", None)
    lock = getattr(tracker, "done_task_lock", None)
    if lock is None or not hasattr(tracker, "finished_requests"):
        return set()
    with lock:
        return set(tracker.finished_requests)


def install_send_progress(thread, bridge):
    """Attach completion notifications to this tracker's two native methods.

    Returns True on installation and False for the same installed bridge or an
    incomplete host fixture. No class, completion set, expiry policy, or return
    value is replaced. An original exception propagates before notification.
    """
    tracker = getattr(thread, "task_tracker", None)
    lock = getattr(tracker, "done_task_lock", None)
    update = getattr(tracker, "update_done_task_count", None)
    unused = getattr(tracker, "add_not_transfer_request", None)
    if (lock is None or not hasattr(tracker, "finished_requests")
            or not callable(update) or not callable(unused)):
        return False
    installed = getattr(tracker, _MARKER, None)
    if installed is not None:
        if installed is not bridge:
            raise RuntimeError("Native send tracker already belongs to another BF16 bridge")
        return False
    callback = getattr(bridge, "discard_unrequested", None)
    if not callable(callback):
        raise RuntimeError("BF16 bridge lacks its native-completion callback")

    def wrap(original):
        @wraps(original)
        def complete(request_id, *args, **kwargs):
            result = original(request_id, *args, **kwargs)
            if request_id in observe_native_done(thread):
                callback({request_id})
            return result
        return complete

    tracker.update_done_task_count = wrap(update)
    tracker.add_not_transfer_request = wrap(unused)
    setattr(tracker, _MARKER, bridge)
    return True
