#!/usr/bin/env python3
"""Decode synchronized MP4 frame pairs and render the selected view in memory."""
import base64
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from types import SimpleNamespace

import cv2
import numpy as np
import scipy

from run import ROOT, SOURCE, relative_file
from recording import RECORDING_VIEWS

sys.path.insert(0, str(SOURCE))
from cuboid_pose.cuboid_reconstruction import reconstruction_preview
from cuboid_pose.metric_cuboid import calibrated_scenes
from cuboid_pose.ground_blend import (
    _decode_png, _ground_homography, _ground_quad, _warp_context,
)
from cuboid_pose.homography_binding import mapping_compatibility_reason, resolve_pair_homography
from cuboid_pose.paired_image_annotator import ANNOTATION_EDGES, MeiRectifier, POINT_LABELS
from cuboid_pose.pin_point import CAMERAS, PinPointStore
from cuboid_pose.surface_canvas import surface_canvas_preview
from cuboid_pose.synthetic_preview_cache import full_frame_processing_surface
from cuboid_pose.wide_perspective import _ground_sign, context_normalisation, context_pixels, context_rays, wide_camera_preview

# Match the defaults of Synthetic poses → Ground BEV → Container split.
BEV_EXTENT_M = 6
BEV_SIZE_PX = 1500
VIDEO_DIR = Path("DATA/raw_video_test")
EXPORT = "DATA/container_pose_coco.json"
DISPLAY_MODES = ("raw", "perspective", "bev", "split", "fixed")
DISPLAY_CACHE = ROOT / ".playback-cache"


def json_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def renderer_signature():
    # Prepared images depend on both the player and the shared geometry implementation.
    signature = hashlib.sha256(json_bytes([cv2.__version__, np.__version__, scipy.__version__]))
    for path in [Path(__file__), *sorted((SOURCE / "cuboid_pose").rglob("*.py"))]:
        signature.update(path.name.encode())
        signature.update(hashlib.sha256(path.read_bytes()).digest())
    return signature.hexdigest()


def read_prepared(path, key):
    try:
        with path.open("rb") as stream:
            if stream.readline(66) != key + b"\n":
                return None
            checksum = stream.readline(66)
            payload = stream.read()
            if checksum == hashlib.sha256(payload).hexdigest().encode() + b"\n":
                return payload
    except OSError:
        pass
    return None


def write_prepared(path, key, payload):
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(key + b"\n" + hashlib.sha256(payload).hexdigest().encode() + b"\n")
            temp.write(payload)
            temp.close()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)



def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class SourceFiles:
    """Check for changes to protected source files within a player session."""
    def __init__(self):
        self.hashes = {}

    def read(self, name):
        data = relative_file(SOURCE, name).read_bytes()
        checksum = digest(data)
        require(self.hashes.setdefault(name, checksum) == checksum, f"Protected source changed during playback. Restart after restoring: {name}")
        return data

    def json(self, name):
        return json.loads(self.read(name))


def parse_camera(camera, count):
    stem = VIDEO_DIR / f"{camera}_fisheye_1fps"
    media = stem.with_suffix(".mp4").as_posix()
    labels_file = stem.with_suffix(".json").as_posix()
    media_path = relative_file(ROOT, media)
    labels = json.loads(relative_file(ROOT, labels_file).read_bytes())
    category, = labels["categories"]
    require(category["keypoints"] == list(POINT_LABELS.values())
            and category["skeleton"] == [list(edge) for edge in ANNOTATION_EDGES],
            f"{labels_file}: unexpected corner order or skeleton.")
    images = sorted(labels["images"], key=lambda image: image["frame_index"])
    require([image["frame_index"] for image in images] == list(range(count)), f"{labels_file}: invalid frame indices.")
    annotations = {label["image_id"]: label for label in labels["annotations"]}
    require(len(annotations) == len(labels["annotations"]) == count
            and {image["id"] for image in images} == annotations.keys(), f"{labels_file}: invalid annotation links.")
    return media_path, [(image, annotations[image["id"]]) for image in images]


@contextmanager
def video_capture(path, count):
    capture = cv2.VideoCapture(str(path))
    try:
        require(capture.isOpened(), f"Cannot decode {path.name} with OpenCV.")
        require(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == count,
                f"{path.name}: video frame count differs from the JSON.")
        yield capture
    finally:
        capture.release()


class VideoReader:
    def __init__(self, path, capture):
        self.path = path
        self.capture = capture
        self.next_index = 0
        self.last_index = None
        self.last_frame = None

    def read(self, index):
        if index == self.last_index:
            return self.last_frame
        next_index, self.next_index = self.next_index, None
        if index != next_index:
            require(self.capture.set(cv2.CAP_PROP_POS_FRAMES, index),
                    f"{self.path.name}: cannot seek to frame {index}.")
        ok, frame = self.capture.read()
        require(ok, f"{self.path.name}: missing frame {index}.")
        self.next_index = index + 1
        self.last_index, self.last_frame = index, frame
        return frame


def verified_frame(files, frame, pair, camera, image):
    info = pair["images"][camera]
    require(info["input_space"] == "fisheye", f"{camera}: expected an original fisheye image.")
    require(image["file_name"] == info["path"] and image["pair_id"] == pair["pair_id"]
            and image["camera"] == camera and [image["width"], image["height"]] == info["size_px"],
            f"{camera} frame {image['frame_index']}: annotation references a different image.")
    archive = files.read(info["path"])
    require(digest(archive) == info["sha256"], f"Saved fisheye image checksum changed: {info['path']}")
    original = cv2.imdecode(np.frombuffer(archive, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(np.array_equal(frame, original), f"{camera} frame {image['frame_index']}: MP4 pixels differ from the archive.")
    require(list(frame.shape[1::-1]) == info["size_px"],
            f"{camera} frame {image['frame_index']}: MP4 dimensions differ from the annotations.")
    return info


def encode_png(frame):
    ok, png = cv2.imencode(".png", frame)
    require(ok, "Unable to encode playback frame.")
    return png.tobytes()


def png_base64(frame):
    return base64.b64encode(encode_png(frame)).decode("ascii")


def geometry(files, store, pair):
    id_ = pair["pair_id"]
    current = store.saved("ground", id_)["pair"]
    require(all(current.get(key) == pair.get(key)
                for key in ("revision", "images", "points", "calibrations", "cuboid", "homography_reference")),
            f"{id_}: the exported pair differs from the current saved pair. Refresh the playback inputs.")
    relative = pair["homography_reference"]["result_path"]
    files.read(relative)
    saved = resolve_pair_homography(store, pair)
    mode = saved["result"]["source"].get("mode", "surface")
    path = store.dataset_path(mode)
    dataset = files.json(path.relative_to(SOURCE).as_posix())
    used_pairs = {entry["pair_id"] for entry in saved["result"]["source"]["pairs"]}
    for observation in dataset["pairs"]:
        if observation["pair_id"] in used_pairs:
            for image in observation["images"].values():
                require(digest(files.read(image["path"])) == image["sha256"],
                        f"Saved calibration image checksum changed: {image['path']}")
    require(not saved["stale"], f"{id_}: assigned homography is stale. {' '.join(saved['stale_reasons'])}")
    reason = mapping_compatibility_reason(pair, saved["result"])
    require(reason is None, reason)
    return saved


def render_bev(store, pair, saved, reconstruction):
    # The same projection, anchored footprint, and aligned context used by the
    # original Ground BEV tab.
    result = surface_canvas_preview(
        store, pair, {"reconstruction": reconstruction}, view="bev_full", saved_mapping=saved,
        bev_extent_m=BEV_EXTENT_M, bev_size_px=BEV_SIZE_PX,
    )
    require(result["status"] == "ok", result.get("reason", "Ground BEV is unavailable."))
    surface = full_frame_processing_surface(result)
    require(surface["status"] == "ok", surface.get("reason", "Ground BEV sizes differ."))
    return surface


def render_split(surface):
    frames = surface["cameras"]
    reference = frames["camera1"]["context"]
    donor = frames["camera2"]["context"]
    reference_quad = _ground_quad(frames["camera1"]["anchored"])
    donor_quad = _ground_quad(frames["camera2"]["anchored"])
    inverse = np.linalg.inv(_ground_homography(donor_quad, reference_quad))
    sign = np.sign(inverse[2] @ [*reference_quad.mean(axis=0), 1.])
    require(sign != 0, "Reference footprint lies on an alignment horizon.")
    side = reference["size_px"][0]
    normalise = context_normalisation(side)
    transform = sign * (normalise @ inverse @ np.linalg.inv(normalise))
    donor_layer = _warp_context(_decode_png(donor["png_base64"]),
                                _decode_png(donor["coverage"]["png_base64"], alpha=True), transform, side)
    return {"size": reference["size_px"], "ground_points": reference["anchored"]["ground_points"],
            "reference": reference["png_base64"], "reference_mask": reference["coverage"]["png_base64"],
            "donor": png_base64(donor_layer)}


def fixed_bev_maps(camera, reference, transform):
    side = BEV_SIZE_PX
    width, height = reference["raw_size"]
    rectifier = MeiRectifier({camera: reference}, tuple(reference["output_size"]))
    inverse = np.linalg.solve(np.asarray(reference["K_rect"]), np.linalg.inv(transform))
    axis = np.arange(side)
    maps = np.empty((2, side, side), np.float32)
    for start in range(0, side, 128):
        rows = slice(start, start + 128)
        x, y = np.meshgrid(axis, axis[rows])
        pixels = np.column_stack((x.ravel(), y.ravel()))
        raw = rectifier.rectified_rays_to_raw(camera, context_rays(pixels, side) @ inverse.T)
        valid = (np.isfinite(raw).all(axis=1) & (pixels > 0).all(axis=1)
                 & (raw[:, 0] >= 0) & (raw[:, 0] <= width - 1)
                 & (raw[:, 1] >= 0) & (raw[:, 1] <= height - 1))
        raw[~valid] = -1
        maps[:, rows] = raw.T.reshape(2, *x.shape)
    return maps[0], maps[1]


def pack_keypoints(uv, visibility, size, coverage=None):
    """Keep COCO order and only mark pixels represented in this view."""
    width, height = size
    keypoints = np.zeros((len(visibility), 3))
    for index, ((x, y), visible) in enumerate(zip(uv, visibility)):
        if not visible or not (0 <= x < width and 0 <= y < height):
            continue
        if coverage is not None and not coverage[min(round(y), height - 1), min(round(x), width - 1)]:
            continue
        keypoints[index] = [x, y, visible]
    return keypoints.ravel().tolist()


def predicted_keypoints(points, visibility, size, transform=None):
    """Collect inferred corner IDs separately from the manual labels."""
    uv = np.full((len(visibility), 2), np.nan)
    for point in points:
        index = point["id"] - 1
        if (point.get("predicted") or point.get("transferred")) and visibility[index] == 0:
            uv[index] = point["pixel_uv"]
    if transform is not None:
        mapped = np.column_stack((uv, np.ones(len(uv)))) @ np.asarray(transform).T
        uv = mapped[:, :2] / mapped[:, 2:3]
    return pack_keypoints(uv, np.ones(len(uv)), size)


def render_perspective(pixels, reference, saved, camera, uv, visibility, inferred):
    labeled = visibility > 0
    points = [{"id": point_id} for point_id, keep in zip(POINT_LABELS, labeled) if keep]
    mapping = saved["result"]
    camera_number = CAMERAS.index(camera) + 1
    wide = wide_camera_preview(
        pixels, reference, uv[labeled, :2], points, mapping["matrices"][f"H{camera_number}_to_canvas"],
        mapping["canvas"], extent_m=BEV_EXTENT_M, view="perspective_full",
    )["wide_perspective"]
    wide_uv = uv @ np.asarray(wide["saved_to_wide"]).T
    keypoints = pack_keypoints(wide_uv[:, :2] / wide_uv[:, 2:3], visibility, wide["size_px"])
    predictions = predicted_keypoints(inferred, visibility, wide["size_px"], wide["saved_to_wide"])
    return wide["png_base64"], keypoints, predictions


def bev_keypoints(context, uv, visibility):
    size = context["size_px"]
    rays = uv @ np.asarray(context["saved_to_context"]).T
    coverage = _decode_png(context["coverage"]["png_base64"], alpha=True)
    return pack_keypoints(context_pixels(rays, size[0]), visibility, size, coverage)


class VideoStore(PinPointStore):
    """Use verified decoded frames for the source BEV renderer."""
    def __init__(self, frames):
        super().__init__(SimpleNamespace(project_root=SOURCE))
        self.frames = frames

    def image(self, value):
        path = value.get("path")
        if path in self.frames:
            return {}, self.frames[path]
        return super().image(value)


class Playback:
    def __init__(self):
        self.renderer = renderer_signature()
        self.sources = SourceFiles()
        self.store = PinPointStore(SimpleNamespace(project_root=SOURCE))
        self.pairs = json.loads(relative_file(ROOT, EXPORT).read_bytes())["pairs"]
        require(bool(self.pairs), "The Pin Point export contains no frame pairs.")
        self.cameras = {c: parse_camera(c, len(self.pairs)) for c in CAMERAS}
        self.readers = {}
        with ExitStack() as stack:
            rates = []
            for camera, (path, _) in self.cameras.items():
                capture = stack.enter_context(video_capture(path, len(self.pairs)))
                fps = capture.get(cv2.CAP_PROP_FPS)
                require(math.isfinite(fps) and fps > 0, f"{path.name}: missing video frame rate.")
                rates.append(fps)
                self.readers[camera] = VideoReader(path, capture)
            self.fps = rates[0]
            require(all(math.isclose(fps, self.fps, abs_tol=1e-6) for fps in rates),
                    "Both camera videos must have the same frame rate.")
            self.captures = stack.pop_all()
        self.lock = Lock()
        self.fixed_maps = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        with self.lock:
            self.captures.close()

    def metadata(self):
        return {"fps": self.fps, "frames": len(self.pairs),
                "keypoints": list(POINT_LABELS.values()), "skeleton": ANNOTATION_EDGES}

    def check(self):
        for index, pair in enumerate(self.pairs):
            self.read_pair(index, pair)
            geometry(self.sources, self.store, pair)

    def read_pair(self, index, pair):
        observations = {}
        for camera, (_, labels) in self.cameras.items():
            image, annotation = labels[index]
            pixels = self.readers[camera].read(index)
            info = verified_frame(self.sources, pixels, pair, camera, image)
            observations[camera] = (pixels, info, annotation, self.keypoints(index, camera, annotation, info))
        return observations

    def keypoints(self, index, camera, annotation, info):
        raw = np.asarray(annotation["keypoints"], dtype=float).reshape(len(POINT_LABELS), 3)
        visibility = raw[:, 2]
        labeled = visibility > 0
        width, height = info["size_px"]
        require(np.isfinite(raw).all() and np.isin(visibility, [0, 1, 2]).all()
                and int(labeled.sum()) == annotation["num_keypoints"]
                and np.all((raw[labeled, :2] >= 0) & (raw[labeled, :2] < [width, height])),
                f"{camera} frame {index}: invalid COCO keypoints.")
        return raw

    def frame(self, index, mode, *, record=False):
        if not record:
            return json.loads(self.display_payload(index, mode))
        require(0 <= index < len(self.pairs), "Frame index is outside the video.")
        require(mode in DISPLAY_MODES, "Unknown playback view.")
        require(mode != "fixed", "Fixed BEV preview does not record.")
        views = dict.fromkeys((mode, *RECORDING_VIEWS))
        with self.lock:
            return self.render_frame(index, views)

    def verified_inputs(self, index, views):
        pair = self.pairs[index]
        observations = self.read_pair(index, pair)
        saved = geometry(self.sources, self.store, pair) if tuple(views) != ("raw",) else None
        return observations, saved

    def display_payload(self, index, mode, *, prepare=False):
        require(0 <= index < len(self.pairs), "Frame index is outside the video.")
        require(mode in DISPLAY_MODES, "Unknown playback view.")
        pair = self.pairs[index]
        with self.lock:
            # Validate the actual decoded pixels and current source files even on a cache hit.
            observations, saved = self.verified_inputs(index, (mode,))
            labels = [annotation for _, _, annotation, _ in observations.values()]
            inputs = [self.renderer, index, mode, pair, labels, saved and saved["result"]]
            key = digest(json_bytes(inputs)).encode()
            path = DISPLAY_CACHE / f"{index}-{mode}.frame"
            cached = read_prepared(path, key)
            if cached is not None:
                return cached
            frame = self.render_frame(index, (mode,), verified=(observations, saved))
            payload = json_bytes(frame)
            try:
                write_prepared(path, key, payload)
            except OSError:
                if prepare:
                    raise
            return payload

    def render_frame(self, index, views, *, verified=None):
        observations, saved = verified if verified is not None else self.verified_inputs(index, views)
        export = self.pairs[index]
        frame = {"index": index, "pair_id": export["pair_id"], "pair_name": export["name"],
                 "homography": (export.get("homography_reference") or {}).get("run_id", "Unassigned"),
                 "annotations": {}, "views": {view: {} for view in views}, "projected_keypoints": {},
                 "predicted_keypoints": {}}
        for camera, (pixels, info, annotation, _) in observations.items():
            frame["annotations"][camera] = {
                "filename": info["filename"], "keypoints": annotation["keypoints"],
                "num_keypoints": annotation["num_keypoints"],
            }
            if "raw" in views:
                frame["views"]["raw"][camera] = png_base64(pixels)
        if tuple(views) == ("raw",):
            return frame

        if "fixed" in views:
            frame["views"]["fixed"] = self.render_fixed_bev(observations, saved["result"])
            return frame

        pair, coordinates = self.project_annotations(index, {c: data[3] for c, data in observations.items()})
        reconstruction = reconstruction_preview(pair)
        self.render_views(frame, observations, pair, coordinates, saved, reconstruction)
        return frame

    def render_fixed_bev(self, observations, mapping):
        canvas = mapping["canvas"]
        floor = mapping.get("metric_ground", {}).get("reference", {})
        require(canvas.get("metric") and floor.get("width_mm") and floor.get("length_mm"),
                "Fixed BEV requires a metric ground mapping and a measured floor reference.")
        anchor = [floor["width_mm"] / 2000, floor["length_mm"] / 2000]
        side = BEV_SIZE_PX
        scale = (side / BEV_EXTENT_M) / canvas["pixels_per_metre"]
        fit = np.array([[scale, 0, (side - scale * canvas["width_px"]) / 2],
                        [0, scale, (side - scale * canvas["height_px"]) / 2], [0, 0, 1.]])
        images = {}
        for number, camera in enumerate(CAMERAS, 1):
            pixels, info, _, _ = observations[camera]
            reference = info["fisheye_reference"]
            require(info["size_px"] == reference["raw_size"], f"{camera}: fisheye calibration size mismatch.")
            matrix = np.asarray(mapping["matrices"][f"H{number}_to_canvas"], float)
            sign = _ground_sign(matrix, canvas, anchor)
            require(sign is not None, f"{camera}: invalid ground reference.")
            transform = sign * (context_normalisation(side) @ (fit @ matrix))
            # The source label can change between frames with identical calibration.
            lens = [reference[name] for name in ("K", "D", "xi", "K_rect", "raw_size", "output_size")]
            key = json.dumps([lens, reference.get("R_rect"), transform.tolist()])
            entry = self.fixed_maps.get(camera)
            if entry is None or entry[0] != key:
                entry = key, fixed_bev_maps(camera, reference, transform)
                self.fixed_maps[camera] = entry
            images[camera] = png_base64(cv2.remap(pixels, *entry[1], cv2.INTER_LINEAR))
        return images

    def project_annotations(self, index, keypoints):
        export = self.pairs[index]
        pair = {**export, "points": {}}
        coordinates = {}
        for camera, raw in keypoints.items():
            info = export["images"][camera]
            reference = info["fisheye_reference"]
            rectifier = MeiRectifier({camera: reference}, tuple(reference["output_size"]))
            visibility = raw[:, 2]
            labeled = visibility > 0
            uv = np.full((len(raw), 3), np.nan)
            if labeled.any():
                uv[labeled, :2] = rectifier.raw_to_perspective(camera, raw[labeled, :2])
                uv[labeled, 2] = 1
                require(np.isfinite(uv[labeled]).all(),
                        f"{camera} frame {index}: COCO corners are outside the calibrated projection.")
            coordinates[camera] = uv, visibility
            order = dict.fromkeys([p["id"] for p in export["points"][camera]] + list(POINT_LABELS))
            pair["points"][camera] = [
                {"id": point_id, "role": "corner", "label": POINT_LABELS[point_id],
                 "pixel_uv": raw[point_id - 1, :2].tolist(),
                 "perspective_pixel_uv": uv[point_id - 1, :2].tolist()}
                for point_id in order if labeled[point_id - 1]
            ]

        return pair, coordinates

    def render_views(self, frame, observations, pair, coordinates, saved, reconstruction):
        views = frame["views"]
        if "perspective" in views:
            mapping = saved["result"]
            scenes = calibrated_scenes(reconstruction["cameras"], pair["cuboid"], mapping["matrices"],
                                       mapping["canvas"].get("pixels_per_metre"))
            images = frame["views"]["perspective"]
            projected = frame["projected_keypoints"]["perspective"] = {}
            predicted = frame["predicted_keypoints"]["perspective"] = {}
            for camera, (pixels, info, _, _) in observations.items():
                uv, visibility = coordinates[camera]
                anchored = scenes.get(camera) or reconstruction["cameras"][camera]["anchored"]
                images[camera], projected[camera], predicted[camera] = render_perspective(
                    pixels, info["fisheye_reference"], saved, camera, uv, visibility, anchored["points"],
                )
        if "bev" in views or "split" in views:
            frame_store = VideoStore({info["path"]: encode_png(pixels)
                                      for pixels, info, _, _ in observations.values()})
            bev = render_bev(frame_store, pair, saved, reconstruction)
        if "bev" in views:
            images = frame["views"]["bev"]
            projected = frame["projected_keypoints"]["bev"] = {}
            predicted = frame["predicted_keypoints"]["bev"] = {}
            for camera, view in bev["cameras"].items():
                uv, visibility = coordinates[camera]
                context = view["context"]
                images[camera] = context["png_base64"]
                projected[camera] = bev_keypoints(context, uv, visibility)
                predicted[camera] = predicted_keypoints(context["points"], visibility, context["size_px"])
        if "split" in views:
            frame["views"]["split"] = render_split(bev)
