#!/usr/bin/env python3
"""Decode and render TrailerView playback on the local device."""
import argparse
import errno
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from uuid import UUID

ROOT = Path(__file__).resolve().parent
SOURCE = (ROOT.parent / "TrailerView_zero_to_one").resolve()
STATIC = {"index.html", "player.css", "player.js"}
SHARED = {
    "/app-shell.css": ("tools/app_shell.css", "text/css; charset=utf-8"),
    "/synthetic-blend.js": ("tools/synthetic_blend.js", "text/javascript; charset=utf-8"),
}


def relative_file(root, name):
    """Resolve a portable POSIX path and keep it beneath its input root."""
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid relative path: {name}")
    resolved = root.joinpath(*path.parts).resolve()
    if root.resolve() not in resolved.parents or not resolved.is_file():
        raise ValueError(f"Missing file under {root.name}: {name}")
    return resolved



class PlaybackHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, playback, recording=None, **kwargs):
        self.playback = playback
        self.recording = recording
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def reply(self, status, content, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json_reply(self, status, value):
        self.reply(status, json.dumps(value, allow_nan=False, separators=(",", ":")).encode())

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path == "/api/sequence":
            self.json_reply(200, {**self.playback.metadata(), "save": self.recording is not None})
        elif path.startswith("/api/frame/"):
            try:
                index, mode = path.removeprefix("/api/frame/").split("/")
                record = self.recording is not None and url.query == "record=1"
                if record:
                    frame = self.playback.frame(int(index), mode, record=True)
                    self.json_reply(200, frame)
                else:
                    self.reply(200, self.playback.display_payload(int(index), mode))
            except (ValueError, OSError, KeyError, TypeError, IndexError, cv2.error) as exc:
                self.json_reply(422, {"error": str(exc)})
                return
        elif path in SHARED:
            name, content_type = SHARED[path]
            self.reply(200, relative_file(SOURCE, name).read_bytes(), content_type)
        else:
            super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if self.recording is None or not path.startswith("/api/save/"):
            self.json_reply(404, {"error": "Playback recording is unavailable."})
            return
        if self.headers.get_content_type() != "application/octet-stream":
            self.json_reply(415, {"error": "Expected binary recording frames."})
            return
        try:
            client, number, index = path.removeprefix("/api/save/").split("/")
            client, number, index = UUID(client), int(number), int(index)
            count = len(self.playback.pairs)
            if number < 0 or not 0 <= index < count:
                raise ValueError("Frame index is outside the video.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64 * 1024**2:
                raise ValueError("Invalid recording payload size.")
            payload = self.rfile.read(length)
            if len(payload) != length:
                raise ValueError("Incomplete recording payload.")
            folder = self.recording.write(client, payload, number=number, index=index, last=index == count - 1)
        except (ValueError, OSError, cv2.error) as exc:
            self.json_reply(422, {"error": str(exc)})
            return
        self.json_reply(200, {"saved": f"output/{folder.name}/" if folder else None})

    def send_head(self):
        name = unquote(urlsplit(self.path).path).lstrip("/") or "index.html"
        if name not in STATIC:
            self.send_error(404, "Playback asset not found")
            return None
        self.path = "/" + name
        return super().send_head()


def load_playback():
    global cv2
    try:
        import cv2
        from playback import Playback
    except ModuleNotFoundError as exc:
        options = [ROOT / ".venv", SOURCE / ".venv", Path.home() / ".venv_custom_env_only"]
        if os.environ.get("TRAILERVIEW_PLAYER_REEXEC") != "1":
            for env in options:
                program = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                if program.is_file() and program != Path(sys.executable):
                    environment = {**os.environ, "TRAILERVIEW_PLAYER_REEXEC": "1"}
                    os.execve(str(program), [str(program), "-B", str(ROOT / "run.py"), *sys.argv[1:]], environment)
        raise ValueError(f"Missing {exc.name}. Run with the source project’s Python environment.") from exc
    return Playback()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=1111,
                        help="Local port to bind (default: %(default)s). Use 0 to pick a free port.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="Verify the video frames, labels, and geometry, then exit.")
    actions.add_argument("--save", action="store_true", help="Save played frames as three MP4s under output/.")
    actions.add_argument("--native", action="store_true", help="Replay Fixed BEV directly through OpenCV and print timings.")
    parser.add_argument("--fps", type=float, help="Simulate this input rate for native replay (default: video rate).")
    parser.add_argument("--threads", type=int, help="OpenCV worker count for native replay.")
    parser.add_argument("--preview", action="store_true", help="Show the native Fixed BEV window.")
    args = parser.parse_args()
    if not args.native and (args.preview or args.fps is not None or args.threads is not None):
        parser.error("--preview, --fps, and --threads require --native")
    if args.fps is not None and not 0.1 <= args.fps <= 240:
        parser.error("--fps must be between 0.1 and 240")
    if args.threads is not None and not 0 < args.threads <= 2**31 - 1:
        parser.error("--threads must be a positive OpenCV worker count")
    playback = recording = None
    try:
        playback = load_playback()
        if args.check:
            playback.check()
            print(f"Verified {len(playback.pairs)} video frame pairs, COCO labels, and saved geometry.")
            return 0
        if args.native:
            from native_preview import replay

            try:
                replay(playback, args.fps if args.fps is not None else playback.fps,
                       args.threads, args.preview)
            except cv2.error as exc:
                raise ValueError(str(exc)) from exc
            return 0
        if args.save:
            from recording import VideoRecordings

            recording = VideoRecordings(ROOT / "output", playback.fps)
        handler = partial(PlaybackHandler, playback=playback, recording=recording)
        try:
            server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE and args.port:
                parser.exit(1, f"TrailerView Play: Port {args.port} is already in use. "
                            "Use --port 0 to select a free port.\n")
            raise
        with server:
            print(f"Open http://127.0.0.1:{server.server_port}/ for TrailerView Play.", flush=True)
            if recording:
                print("Recording enabled. Let playback finish or press Ctrl+C to finalize the videos.", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"TrailerView Play: {exc}\n")
    finally:
        if playback:
            playback.close()
        if recording:
            recording.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
