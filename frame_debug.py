"""Collect frame timings only while a debug capture is active."""
from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import cProfile
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import Condition
from time import perf_counter


CURRENT_TRACE = ContextVar("frame_debug_trace", default=None)
NO_SPAN = nullcontext()
PLAYBACK_FILES = {str(Path(__file__).with_name(name)) for name in ("playback.py", "playback_pose.py")}
OPENCV_FUNCTIONS = {
    code: f"cv2.{name}"
    for name in ("imdecode", "imencode", "remap", "warpPerspective", "cvtColor", "transform", "convertMaps")
    for code in (f"<{name}>", f"<built-in method cv2.{name}>")
}


def span(name):
    trace = CURRENT_TRACE.get()
    return trace.span(name) if trace is not None else NO_SPAN


def measure(name, operation, *args, **kwargs):
    with span(name):
        return operation(*args, **kwargs)


@contextmanager
def profile_functions():
    trace = CURRENT_TRACE.get()
    if trace is None or trace.source is None:
        yield
        return
    profiler = cProfile.Profile()
    try:
        with profiler:
            yield
    finally:
        for stat in profiler.getstats():
            filename = getattr(stat.code, "co_filename", "")
            if filename in PLAYBACK_FILES or filename.startswith(trace.source):
                name = getattr(stat.code, "co_qualname", stat.code.co_name)
                location = f"{Path(filename).stem}:{stat.code.co_firstlineno}"
                name = f"{name} · {location}"
            else:
                name = OPENCV_FUNCTIONS.get(stat.code)
            if name:
                trace.functions.append({"name": name, "calls": stat.callcount,
                                        "ms": stat.totaltime * 1000, "self_ms": stat.inlinetime * 1000})


class FrameTrace:
    def __init__(self, source):
        self.source = source
        self.stages = {}
        self.functions = []

    @contextmanager
    def span(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.add(name, (perf_counter() - start) * 1000)

    def add(self, name, ms):
        stage = self.stages.setdefault(name, {"name": name, "ms": 0.0, "max_ms": 0.0, "calls": 0})
        stage["ms"] += ms
        stage["max_ms"] = max(stage["max_ms"], ms)
        stage["calls"] += 1


class DebugCapture:
    """Keep a small live history and flush every sample to the session log."""
    def __init__(self, log, threshold_ms, source=None):
        self.log = log
        self.threshold_ms = threshold_ms
        self.source = str(source / "cuboid_pose") + os.sep if source else None
        self.changed = Condition()
        self.active = 0
        self.closing = False
        self.samples = deque(maxlen=120)
        self.sequence = 0
        log.parent.mkdir(parents=True, exist_ok=True)
        self.stream = log.open("x", encoding="utf-8")

    def close(self):
        with self.changed:
            self.closing = True
            self.changed.wait_for(lambda: not self.active)
            self.stream.close()

    def recent(self, after):
        with self.changed:
            return [sample for sample in self.samples if sample["sequence"] > after]

    @contextmanager
    def sample(self, index, mode, *, record=False):
        trace = FrameTrace(self.source)
        status = "ok"
        timestamp = datetime.now(timezone.utc).isoformat()
        with self.changed:
            if self.closing:
                raise OSError("Timing capture is closing.")
            self.active += 1
        token = CURRENT_TRACE.set(trace)
        try:
            yield trace
        except BaseException:
            status = "error"
            raise
        finally:
            CURRENT_TRACE.reset(token)
            with self.changed:
                try:
                    for row in trace.stages.values():
                        row["max_over_threshold"] = row["max_ms"] > self.threshold_ms
                    for row in [*trace.stages.values(), *trace.functions]:
                        row["over_threshold"] = row["ms"] > self.threshold_ms
                    entry = {
                        "sequence": self.sequence + 1, "timestamp": timestamp, "index": index,
                        "mode": mode, "record": record, "status": status, "threshold_ms": self.threshold_ms,
                        "stages": list(trace.stages.values()), "functions": trace.functions,
                    }
                    self.stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                    self.stream.flush()
                    self.sequence = entry["sequence"]
                    self.samples.append(entry)
                finally:
                    self.active -= 1
                    self.changed.notify_all()
