"""Write the three browser-rendered playback views at the input video rate."""
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock

import cv2
import numpy as np


RECORDING_VIEWS = {"perspective": "perspective", "bev": "ground_bev", "split": "container_split"}


def decode_frames(payload):
    frames = {}
    offset = 0
    for view in RECORDING_VIEWS:
        size = int.from_bytes(payload[offset:offset + 4], "big")
        offset += 4
        if size == 0 or offset + size > len(payload):
            raise ValueError("Incomplete recording frame.")
        png = np.frombuffer(payload, dtype=np.uint8, count=size, offset=offset)
        frame = cv2.imdecode(png, cv2.IMREAD_COLOR)
        if frame is None or any(side % 2 for side in frame.shape[:2]):
            raise ValueError(f"Invalid recording image for {view}.")
        frames[view] = frame
        offset += size
    if offset != len(payload):
        raise ValueError("Unexpected data after the recording frames.")
    return frames


class VideoRecording:
    def __init__(self, output, fps):
        self.output = output
        self.fps = fps
        self.folder = None
        self.writers = {}
        self.sizes = {}
        self.next_number = 0
        self.last_index = None
        self.saved = None

    def write(self, payload, *, number, index, last):
        if number == self.next_number - 1 and index == self.last_index:
            return self.saved
        if number != self.next_number:
            raise ValueError("Recording frame arrived out of order.")
        frames = decode_frames(payload)
        sizes = {view: frame.shape[1::-1] for view, frame in frames.items()}
        if not self.writers:
            self.open_writers(sizes)
        if self.sizes != sizes:
            raise ValueError("Recording images changed size during playback.")
        for view, frame in frames.items():
            self.writers[view].write(frame)
        self.next_number += 1
        self.last_index = index
        self.saved = self.finish() if last else None
        return self.saved

    def open_writers(self, sizes):
        self.output.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("%Y%m%d-%H%M%S-")
        self.folder = Path(mkdtemp(prefix=prefix, dir=self.output))
        try:
            for view, name in RECORDING_VIEWS.items():
                path = self.folder / f"{name}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, sizes[view])
                self.writers[view] = writer
                if not writer.isOpened():
                    raise ValueError(f"Cannot create recording video {path.name}.")
        except BaseException:
            folder = self.folder
            for writer in self.writers.values():
                writer.release()
            self.writers.clear()
            self.folder = None
            for name in RECORDING_VIEWS.values():
                (folder / f"{name}.mp4").unlink(missing_ok=True)
            folder.rmdir()
            raise
        self.sizes = sizes

    def finish(self):
        for writer in self.writers.values():
            writer.release()
        self.writers.clear()
        folder, self.folder = self.folder, None
        if folder:
            print(f"Saved playback videos to {folder}", flush=True)
        return folder


class VideoRecordings:
    def __init__(self, output, fps):
        self.output = output
        self.fps = fps
        self.lock = Lock()
        self.clients = {}
        self.closed = False

    def write(self, client, payload, *, number, index, last):
        with self.lock:
            if self.closed:
                raise ValueError("Recording has closed.")
            if client not in self.clients:
                self.clients[client] = VideoRecording(self.output, self.fps)
            return self.clients[client].write(payload, number=number, index=index, last=last)

    def close(self):
        with self.lock:
            self.closed = True
            for recording in self.clients.values():
                recording.finish()
