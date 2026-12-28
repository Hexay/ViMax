"""Run paid provider requests side by side without wasting the ones in progress.

The first failure stops new requests. Requests that already started run to the end, so their results are
saved and the next run reuses them. Cancelling the caller (Ctrl-C) still cancels everything at once.
"""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar


class _Batch:
    def __init__(self, on_failure):
        self.on_failure = on_failure
        self.failures = []
        self.stopped = False
        self.waiting = set()

    def stop(self):
        self.stopped = True
        for task in tuple(self.waiting):
            task.cancel()

    def record(self, exc):
        # A nested gather_paid raises an exception its own task already recorded.
        if any(exc is failure for failure in self.failures):
            return
        self.failures.append(exc)
        detail = f"{type(exc).__name__}: {exc}"
        if len(self.failures) == 1:
            print(f"❌ {detail}")
            print("⏳ Starting no new requests. Waiting for those in progress to keep their results; Ctrl-C stops now and loses them.")
        else:
            print(f"❌ Another request failed: {detail}")
        if self.on_failure is not None:
            self.on_failure(exc)


_current: ContextVar[_Batch | None] = ContextVar("paid_requests", default=None)


def ensure_not_stopped() -> None:
    """Call before starting paid work. Raises CancelledError once another request in the batch has failed."""
    batch = _current.get()
    if batch is not None and batch.stopped:
        raise asyncio.CancelledError("Not started because another request failed")


@contextmanager
def free_wait():
    """Wrap a wait that has nothing paid in progress, so a failure elsewhere ends it."""
    ensure_not_stopped()
    batch = _current.get()
    if batch is None:
        yield
        return
    task = asyncio.current_task()
    batch.waiting.add(task)
    try:
        yield
    finally:
        batch.waiting.discard(task)


async def gather_paid(*coros, on_failure=None):
    """Like asyncio.gather, but see the module docstring for failures.

    Raises the first error, with later ones attached as notes. Nested calls belong to the outermost batch.
    """
    outer = _current.get()
    batch = outer or _Batch(on_failure)

    async def run(coro):
        try:
            return await coro
        except BaseException as exc:
            batch.stop()
            if isinstance(exc, Exception):
                batch.record(exc)
            raise

    token = _current.set(batch)
    try:
        results = await asyncio.gather(*(run(coro) for coro in coros), return_exceptions=True)
    finally:
        _current.reset(token)

    if outer is None and batch.failures:
        first, *others = batch.failures
        for exc in others:
            first.add_note(f"Also failed: {type(exc).__name__}: {exc}")
        raise first
    errors = [result for result in results if isinstance(result, BaseException)]
    if errors:
        raise next((exc for exc in errors if isinstance(exc, Exception)), errors[0])
    return results
