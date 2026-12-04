"""Stream stage messages and measured iteration counts to one compact UI panel."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from queue import Empty, Queue
from threading import Thread
import time


@dataclass(frozen=True)
class ProgressUpdate:
    message: str
    completed: int | None = None
    total: int | None = None
    unit: str = "steps"
    ready: object | None = None

    def __str__(self):
        count = "" if self.completed is None else f" | {self.completed}/{self.total} {self.unit}"
        return self.message + count


def steps(progress, message, completed, total, unit="steps", ready=None):
    progress(ProgressUpdate(message, completed, total, unit, ready))


def status_html(message, elapsed=None, update=None, busy=False):
    details = []
    if update is not None and update.completed is not None:
        details.append(f"{update.completed} / {update.total} {escape(update.unit)}")
    if elapsed is not None:
        details.append(f"{elapsed:.0f}s elapsed")
    meta = f'<div class="status-meta">{" · ".join(details)}</div>' if details else ""
    bar = ""
    if busy:
        if update is not None and update.total:
            fraction = max(0.0, min(1.0, update.completed / update.total))
            bar = (f'<div class="status-track" role="progressbar" aria-valuemin="0" '
                   f'aria-valuemax="{update.total}" aria-valuenow="{update.completed}">'
                   f'<div style="width:{fraction * 100:.1f}%"></div></div>')
        else:
            bar = '<div class="status-track status-indeterminate"><div></div></div>'
    return f'<div class="compact-status" role="status"><div>{escape(str(message))}</div>{meta}{bar}</div>'


def stream_operation(operation, work, status, log):
    """Keep the GPU work serialized while yielding status and elapsed time."""
    events = Queue()
    started = time.perf_counter()

    def worker():
        try:
            with StageProgress(operation, events.put, log) as report:
                result = work(report)
        except BaseException as exc:
            events.put(("error", exc))
        else:
            events.put(("result", result))

    thread = Thread(target=worker, name=f"EditVerse3D {operation}", daemon=True)
    current = ProgressUpdate(f"Starting {operation.lower()}")
    pending = []
    yield {status: status_html(current.message, 0, current, busy=True)}
    thread.start()
    try:
        while True:
            try:
                kind, value = events.get(timeout=0.25)
            except Empty:
                kind, value = "heartbeat", None
            if kind == "result":
                value = dict(value)
                value[status] = status_html(value.get(status, "Complete"), time.perf_counter() - started)
                yield value
                return
            if kind == "error":
                yield {status: status_html(f"Failed: {value}", time.perf_counter() - started)}
                raise value
            if kind == "progress":
                if value.ready is None:
                    current = value
                    pending.clear()
                else:
                    pending.append(value)
            # CUDA event queries do not block the GPU or synchronize sampling.
            while pending and pending[0].ready.query():
                current = pending.pop(0)
            yield {status: status_html(current.message, time.perf_counter() - started, current, busy=True)}
    finally:
        # Closing a browser tab must not release the GPU slot while work continues.
        thread.join()


class StageProgress:
    """Log stage boundaries and throttle iteration updates without GPU barriers."""

    def __init__(self, operation, update, log):
        self.operation, self.update, self.log = operation, update, log
        self.started = time.perf_counter()
        self.stage = None
        self.last_update = 0.0

    def __enter__(self):
        self.log(f"{self.operation}: START callback")
        return self

    def _end_stage(self, failed=False):
        if self.stage is not None:
            message, started = self.stage
            state = "FAILED" if failed else "END"
            self.log(f"{self.operation}: {state} {message} | wall={time.perf_counter() - started:.3f}s")
            self.stage = None

    def __call__(self, message):
        item = message if isinstance(message, ProgressUpdate) else ProgressUpdate(message)
        if item.message.startswith("Output directory:"):
            self.log(f"{self.operation}: {item.message}")
            return
        changed = self.stage is None or self.stage[0] != item.message
        if changed:
            self._end_stage()
            self.stage = item.message, time.perf_counter()
            self.log(f"{self.operation}: START {item.message}")
        now = time.perf_counter()
        if (changed or item.ready is not None or item.completed is None
                or item.completed in (0, item.total) or now - self.last_update >= 0.15):
            self.update(("progress", item))
            self.last_update = now

    def __exit__(self, exc_type, exc, traceback):
        self._end_stage(failed=exc_type is not None)
        seconds = time.perf_counter() - self.started
        if exc_type is not None:
            self.log(f"{self.operation}: FAILED callback | wall={seconds:.3f}s | {exc_type.__name__}: {exc}")
        else:
            self.log(f"{self.operation}: CALLBACK RETURN | wall={seconds:.3f}s | "
                     "Gradio output processing, file transfer, and browser rendering follow")
