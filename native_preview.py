"""Replay synchronized frames through the native OpenCV Fixed BEV pipeline."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from math import ceil
import os
from statistics import mean
import sys
from threading import Condition
from time import perf_counter

import cv2
import numpy as np

from frame_debug import measure, profile_functions
from playback import CAMERAS, fixed_remap_bounds, require


WINDOW = "TrailerView Python Fixed BEV"


@dataclass(frozen=True)
class CameraFrame:
    index: int
    pixels: np.ndarray
    ready: float
    decode: float


class PairBuffer:
    """Keep one frame per camera and the newest complete pair in memory."""

    def __init__(self):
        self.changed = Condition()
        self.frames = [None, None]
        self.pending = None
        self.finished = 0
        self.stopped = False
        self.paired = self.replaced = self.unpaired = 0

    def submit(self, camera, frame):
        with self.changed:
            if self.stopped:
                return
            self.unpaired += self.frames[camera] is not None
            self.frames[camera] = frame
            first, second = self.frames
            if first is None or second is None:
                return
            if first.index != second.index:
                self.frames[int(first.index > second.index)] = None
                self.unpaired += 1
                return
            self.paired += 1
            self.replaced += self.pending is not None
            self.pending = first, second
            self.frames[:] = None, None
            self.changed.notify_all()

    def wait_until(self, deadline):
        with self.changed:
            return not self.changed.wait_for(lambda: self.stopped, max(0, deadline - perf_counter()))

    def finish(self):
        with self.changed:
            self.finished += 1
            if self.finished == 2:
                self.unpaired += sum(frame is not None for frame in self.frames)
                self.frames[:] = None, None
            self.changed.notify_all()

    def take(self):
        with self.changed:
            self.changed.wait_for(lambda: self.pending is not None or self.finished == 2 or self.stopped, 0.01)
            pair, self.pending = self.pending, None
            return not self.stopped and (self.finished < 2 or pair is not None), pair

    def stop(self):
        with self.changed:
            self.stopped = True
            self.changed.notify_all()


def decode(reader, index, size):
    start = perf_counter()
    pixels = reader.read(index)
    ready = perf_counter()
    require(pixels.shape == (*size[::-1], 3) and pixels.dtype == np.uint8,
            f"{reader.path.name}: decoded frame does not match the camera calibration.")
    return CameraFrame(index, pixels, ready, ready - start)


def capture(camera, reader, size, first, count, deadline, buffer):
    try:
        buffer.submit(camera, first)
        for index in range(1, count):
            if not buffer.wait_until(deadline(index)):
                break
            buffer.submit(camera, decode(reader, index, size))
    except Exception:
        buffer.stop()
        raise
    finally:
        buffer.finish()


def window_closed(delay):
    return cv2.waitKey(delay) in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def replay(player, fps, threads=None, preview=False, *, debug=None):
    if preview:
        require(not sys.platform.startswith("linux") or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"),
                "A desktop display is required for --preview.")
        gui = next((line.split(":", 1)[1].strip() for line in cv2.getBuildInformation().splitlines()
                    if line.lstrip().startswith("GUI:")), "NONE")
        require(gui != "NONE", "Install a GUI-enabled OpenCV build in this Python environment to use --preview.")

    threads = threads if threads is not None else min(8, cv2.getNumberOfCPUs())
    cv2.setNumThreads(threads)
    startup = perf_counter()
    with debug.sample(None, "native-fixed") if debug is not None else nullcontext():
        with profile_functions():
            maps = measure("Prepare native fixed BEV maps", player.prepare_fixed_bev)
        map_ms = (perf_counter() - startup) * 1000
    sizes = [player.pairs[0]["images"][camera]["size_px"] for camera in CAMERAS]
    first = [decode(player.readers[camera], 0, size) for camera, size in zip(CAMERAS, sizes)]
    height, width = maps[0][0].shape[:2]
    joined = np.zeros((height, width * 2, 3), dtype=np.uint8)
    views = joined[:, :width], joined[:, width:]
    remap_targets = []
    for (coordinates, fractions), view in zip(maps, views):
        bounds = fixed_remap_bounds(coordinates[..., 0])
        remap_targets.append(
            (coordinates[bounds], fractions[bounds], view[bounds]) if bounds is not None else None
        )
    count = len(player.pairs)
    period = 1 / fps
    print(f"Python Fixed BEV, {count} pairs at {fps:.2f} simulated pairs/s "
          f"(budget {period * 1000:.2f} ms), OpenCV {cv2.__version__}, {threads} OpenCV workers")
    print(f"Prepare maps {map_ms:.2f} ms, startup after opening videos "
          f"{(perf_counter() - startup) * 1000:.2f} ms")

    if preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1200, 600)
    buffer = PairBuffer()
    renders = []
    ages = []
    quit_preview = False
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            start = perf_counter()

            def deadline(index):
                return start + index * period

            futures = []
            try:
                for i, (camera, size, frame) in enumerate(zip(CAMERAS, sizes, first)):
                    futures.append(pool.submit(capture, i, player.readers[camera], size, frame, count, deadline, buffer))
                while not quit_preview:
                    active, pair = buffer.take()
                    if not active:
                        break
                    if pair is None:
                        quit_preview = preview and window_closed(1)
                        continue
                    index = pair[0].index
                    with debug.sample(index, "native-fixed") if debug is not None else nullcontext() as trace:
                        begin = perf_counter()
                        # Remapping both cameras. Update the covered region in
                        # each half of the reusable, initially black image.
                        for number, (current, target) in enumerate(zip(pair, remap_targets), 1):
                            if target is not None:
                                coordinates, fractions, view = target
                                measure(f"Remap fixed BEV · camera {number}", cv2.remap,
                                        current.pixels, coordinates, fractions, cv2.INTER_LINEAR, dst=view)
                        render_end = perf_counter()
                        if preview:
                            cv2.imshow(WINDOW, joined)
                            quit_preview = window_closed(1)
                        end = perf_counter() if preview else render_end
                        render_ms = (render_end - begin) * 1000
                        age_ms = (end - deadline(index)) * 1000
                        if trace is not None:
                            for number, current in enumerate(pair, 1):
                                trace.add(f"Decode video · camera {number}", current.decode * 1000)
                            trace.add("Native render total", render_ms)
                            trace.add("Native replay age", age_ms)
                            if index:
                                trace.add("Wait in native pair queue", (begin - max(frame.ready for frame in pair)) * 1000)
                            if preview:
                                trace.add("Submit native preview and handle window events", (end - render_end) * 1000)
                    queue = ready_gap = "n/a"
                    if index:
                        queue = f"{(begin - max(frame.ready for frame in pair)) * 1000:.2f} ms"
                        ready_gap = f"{abs(pair[0].ready - pair[1].ready) * 1000:.2f} ms"
                    renders.append(render_ms)
                    ages.append(age_ms)
                    print(f"Pair {index}  render {render_ms:.2f} ms  replay age {age_ms:.2f} ms"
                          f"  queue {queue}  decoder ready gap {ready_gap}"
                          f"  decode camera 1/2 {pair[0].decode * 1000:.2f} / {pair[1].decode * 1000:.2f} ms",
                          flush=True)
            finally:
                buffer.stop()
                for future in futures:
                    future.result()

        print(f"Rendered {len(renders)}/{count} pairs, matched {buffer.paired}, "
              f"replaced pending pairs {buffer.replaced}, unpaired camera frames {buffer.unpaired}")
        if renders:
            p95 = sorted(renders)[ceil(0.95 * len(renders)) - 1]
            late = sum(age > period * 1000 for age in ages)
            print(f"Average / max render {mean(renders):.2f} / {max(renders):.2f} ms, "
                  f"p95 render {p95:.2f} ms, max replay age {max(ages):.2f} ms, "
                  f"{late}/{len(ages)} displayed pairs over budget")
        elif not quit_preview:
            raise ValueError("No synchronized pairs reached the renderer.")

        while preview and not quit_preview:
            quit_preview = window_closed(25)
    finally:
        if preview:
            cv2.destroyAllWindows()
