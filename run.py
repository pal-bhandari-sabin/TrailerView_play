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
SOURCE = ROOT.parent / "TrailerView_zero_to_one"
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
    parser.add_argument("--check", action="store_true", help="Verify the video frames, labels, and geometry, then exit.")
    parser.add_argument("--save", action="store_true", help="Save played frames as three MP4s under output/.")
    parser.add_argument("--prepare", action="store_true", help="Prepare the display views for fast playback, then exit.")
    args = parser.parse_args()
    playback = recording = None
    try:
        playback = load_playback()
        if args.check:
            playback.check()
            print(f"Verified {len(playback.pairs)} video frame pairs, COCO labels, and saved geometry.")
            return 0
        if args.prepare:
            from playback import DISPLAY_MODES

            for index in range(len(playback.pairs)):
                for mode in DISPLAY_MODES:
                    print(f"Preparing frame {index + 1}/{len(playback.pairs)} ({mode})", flush=True)
                    playback.display_payload(index, mode, prepare=True)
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
