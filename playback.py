#!/usr/bin/env python3
"""Decode synchronized MP4 frame pairs and render the selected view in memory."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from frame_debug import CURRENT_TRACE, measure, profile_functions, span
from run import ROOT, SOURCE, relative_file
from recording import RECORDING_VIEWS

sys.path.insert(0, str(SOURCE))
from playback_pose import calibrated_pose, pose_reconstruction
from cuboid_pose.metric_cuboid import calibrated_scenes
from cuboid_pose.ground_blend import (
    _decode_png, _ground_homography, _ground_quad, _warp_context,
)
from cuboid_pose.homography_binding import mapping_compatibility_reason, resolve_pair_homography
from cuboid_pose.paired_image_annotator import ANNOTATION_EDGES, MeiRectifier, POINT_LABELS
from cuboid_pose.pin_point import CAMERAS, PinPointStore
from cuboid_pose.surface_canvas import _anchored_canvas, surface_canvas_preview
from cuboid_pose.synthetic_preview_cache import full_frame_processing_surface
from cuboid_pose.wide_perspective import _ground_sign, context_normalisation, context_pixels

# Match the defaults of Synthetic poses → Ground BEV → Container split.
BEV_EXTENT_M = 6
BEV_SIZE_PX = 1500
VIDEO_DIR = Path("DATA/raw_video_test")
EXPORT = "DATA/container_pose_coco.json"
DISPLAY_MODES = ("raw", "perspective", "bev", "split", "fixed")
PERSPECTIVE_SIZE = (2560, 1440)


def json_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class SourceFiles:
    """Check for changes to protected source files within a player session."""
    def __init__(self, root=SOURCE):
        self.root = root
        self.hashes = {}
        self.json_values = {}
        self.image_sizes = {}
        self.video_pixels = {}
        self.frame_reads = None

    @contextmanager
    def frame_snapshot(self):
        # Reuse the exact bytes when several checks read a file in one pair.
        # Start each new pair with fresh file reads and hashes.
        self.frame_reads = {}
        try:
            yield
        finally:
            self.frame_reads = None

    def read(self, name):
        return self.read_with_digest(name)[0]

    def read_with_digest(self, name):
        if self.frame_reads is not None and name in self.frame_reads:
            return self.frame_reads[name]
        data = relative_file(self.root, name).read_bytes()
        checksum = digest(data)
        require(self.hashes.setdefault(name, checksum) == checksum, f"Protected source changed during playback. Restart after restoring: {name}")
        if self.frame_reads is not None:
            self.frame_reads[name] = data, checksum
        return data, checksum

    def json(self, name):
        data = self.read(name)
        if name not in self.json_values:
            self.json_values[name] = json.loads(data)
        return self.json_values[name]


class PlaybackSourceStore(PinPointStore):
    """Supply verified image metadata to the shared saved-geometry checks."""

    def __init__(self, files):
        super().__init__(SimpleNamespace(project_root=files.root))
        self.files = files
        self.datasets = {}

    def dataset(self, mode):
        if mode not in ("surface", "disc"):
            return super().dataset(mode)
        path = self.dataset_path(mode)
        try:
            stamp = self.dataset_stamp(path)
        except FileNotFoundError:
            return super().dataset(mode)
        entry = self.datasets.get(mode)
        if entry is not None and entry[0] == stamp:
            return entry[1]
        dataset = super().dataset(mode)
        # Reuse the normalized read-only records. geometry still hashes the
        # assigned source dataset on every request.
        try:
            if self.dataset_stamp(path) == stamp:
                self.datasets[mode] = stamp, dataset
        except FileNotFoundError:
            pass
        return dataset

    @staticmethod
    def dataset_stamp(path):
        status = path.stat()
        return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns

    def image(self, value):
        if not isinstance(value, dict) or not value.get("path"):
            return super().image(value)
        path = self.safe_image_path(value["path"])
        name = path.relative_to(self.root).as_posix()
        data, checksum = self.files.read_with_digest(name)
        require(0 < len(data) <= 24 * 1024 * 1024, "Each image must be no larger than 24 MiB.")
        size = self.files.image_sizes.get(checksum)
        if size is None:
            pixels = measure("Decode calibration archive", cv2.imdecode,
                             np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            require(pixels is not None, f"Could not decode image: {path.name}")
            size = self.files.image_sizes[checksum] = pixels.shape[1::-1]
        return {"filename": path.name, "source_path": name, "size_px": list(size), "sha256": checksum}, data


def parse_camera(camera, count, dataset_path=None, dataset=None):
    if dataset_path is None:
        stem = VIDEO_DIR / f"{camera}_fisheye_1fps"
        media_path = relative_file(ROOT, stem.with_suffix(".mp4").as_posix())
        labels_file = relative_file(ROOT, stem.with_suffix(".json").as_posix())
        labels = json.loads(labels_file.read_bytes())
    else:
        labels_file = dataset_path
        media_path = relative_file(dataset_path.parent, dataset["info"]["videos"][camera])
        images = [image for image in dataset["images"] if image["camera"] == camera]
        image_ids = {image["id"] for image in images}
        labels = {
            "images": images,
            "annotations": [label for label in dataset["annotations"] if label["image_id"] in image_ids],
            "categories": dataset["categories"],
        }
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
        if next_index is not None and index == next_index + 1:
            # Dropping one late pair should not rewind both H.264 decoders to a keyframe.
            require(self.capture.grab(), f"{self.path.name}: missing frame {next_index}.")
        elif index != next_index:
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
    label = f"camera {CAMERAS.index(camera) + 1}"
    with span(f"Read and hash archived image · {label}"):
        archive, checksum = files.read_with_digest(info["path"])
        require(checksum == info["sha256"], f"Saved fisheye image checksum changed: {info['path']}")
    require(list(frame.shape[1::-1]) == info["size_px"],
            f"{camera} frame {image['frame_index']}: MP4 dimensions differ from the annotations.")
    cached = files.video_pixels.get(checksum)
    if cached is None:
        original = measure(f"Decode archived PNG · {label}", cv2.imdecode,
                           np.frombuffer(archive, dtype=np.uint8), cv2.IMREAD_COLOR)
        with span(f"Compare decoded pixels · {label}"):
            matches = np.array_equal(frame, original)
            if matches:
                files.image_sizes[checksum] = original.shape[1::-1]
                files.video_pixels[checksum] = original.shape, original.dtype, digest(original)
    else:
        with span(f"Compare decoded pixels · {label}"):
            matches = cached == (frame.shape, frame.dtype, digest(np.ascontiguousarray(frame)))
    require(matches, f"{camera} frame {image['frame_index']}: MP4 pixels differ from the archive.")
    return info


def encode_png(frame):
    # PNG encoding. OpenCV compresses the pixels here. png_base64 adds the
    # browser's text encoding after compression.
    ok, png = cv2.imencode(".png", frame)
    require(ok, "Unable to encode playback frame.")
    return png.tobytes()


def png_base64(frame):
    return base64.b64encode(encode_png(frame)).decode("ascii")


def timed_png(frame):
    start = perf_counter()
    encoded = png_base64(frame)
    return encoded, (perf_counter() - start) * 1000


def preview_images(frame, images, *, canvas_size=None):
    """Keep annotation coordinates in the original canvas, independent of JPEG resolution."""
    sizes = frame["canvas_sizes"] = {}
    encoded = {}
    for camera, pixels in images.items():
        with span(f"Encode preview JPEG · camera {CAMERAS.index(camera) + 1}"):
            width, height = pixels.shape[1::-1]
            sizes[camera] = canvas_size or (width, height)
            # Perspective already samples a smaller grid directly from the lens.
            if canvas_size is None and max(width, height) > 1024:
                scale = 1024 / max(width, height)
                pixels = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 82])
            require(ok, "Unable to encode preview frame.")
            encoded[camera] = base64.b64encode(data).decode("ascii")
    return encoded


def geometry(files, store, pair):
    # Saved geometry validation. Match the export to the saved pair, then
    # check the assigned homography, calibration images, and lens compatibility.
    id_ = pair["pair_id"]
    current = store.saved("ground", id_)["pair"]
    require(all(current.get(key) == pair.get(key)
                for key in ("revision", "images", "points", "calibrations", "cuboid", "homography_reference")),
            f"{id_}: the exported pair differs from the current saved pair. Refresh the playback inputs.")
    relative = pair["homography_reference"]["result_path"]
    files.read(relative)
    saved = measure("Resolve saved homography", resolve_pair_homography, store, pair)
    mode = saved["result"]["source"].get("mode", "surface")
    path = store.dataset_path(mode)
    dataset = files.json(path.relative_to(files.root).as_posix())
    used_pairs = {entry["pair_id"] for entry in saved["result"]["source"]["pairs"]}
    with span("Verify calibration images"):
        for observation in dataset["pairs"]:
            if observation["pair_id"] in used_pairs:
                for image in observation["images"].values():
                    _, checksum = files.read_with_digest(image["path"])
                    require(checksum == image["sha256"],
                            f"Saved calibration image checksum changed: {image['path']}")
    require(not saved["stale"], f"{id_}: assigned homography is stale. {' '.join(saved['stale_reasons'])}")
    reason = mapping_compatibility_reason(pair, saved["result"])
    require(reason is None, reason)
    return saved


def render_shared_bev(observations, pair, saved, reconstruction):
    # Retain the shared renderer for inputs outside the direct fisheye path.
    with span("Encode renderer input PNGs"):
        store = VideoStore({info["path"]: encode_png(pixels)
                            for pixels, info, _, _ in observations.values()})
    result = surface_canvas_preview(
        store, pair, {"reconstruction": reconstruction}, view="bev_full", saved_mapping=saved,
        bev_extent_m=BEV_EXTENT_M, bev_size_px=BEV_SIZE_PX,
    )
    require(result["status"] == "ok", result.get("reason", "Ground BEV is unavailable."))
    surface = full_frame_processing_surface(result)
    require(surface["status"] == "ok", surface.get("reason", "Ground BEV sizes differ."))
    contexts = {}
    for camera, view in surface["cameras"].items():
        context = view["context"]
        contexts[camera] = {
            **context,
            "coverage": dict(context["coverage"]),
            "metric_footprint": view.get("anchored", {}),
        }
    return contexts


def uses_direct_ground_bev(observations, mapping):
    floor = mapping.get("metric_ground", {}).get("reference", {})
    return (mapping["canvas"].get("metric") and floor.get("width_mm") and floor.get("length_mm")
            and all(info["size_px"] == info["fisheye_reference"]["raw_size"]
                    for _, info, _, _ in observations.values()))


def render_bev(player, observations, pair, saved, reconstruction, scenes):
    # BEV rendering. The player needs the context around the ground plane,
    # which maps straight from raw pixels. Reuse the Fixed BEV projection.
    mapping = saved["result"]
    if not uses_direct_ground_bev(observations, mapping):
        return render_shared_bev(observations, pair, saved, reconstruction)
    canvas = mapping["canvas"]
    width, height = canvas["width_px"], canvas["height_px"]
    require(2 <= min(width, height) and max(width, height) <= 16000 and width * height <= 24_000_000,
            "Surface calculation has an invalid canvas size.")
    reconstructed = reconstruction["cameras"] if reconstruction is not None else {}
    if scenes is None:
        scenes = measure("Fit calibrated scenes", calibrated_scenes, reconstructed, pair["cuboid"],
                         mapping["matrices"], canvas.get("pixels_per_metre"))
    contexts = {}
    side = BEV_SIZE_PX
    size = [side, side]
    for number, camera in enumerate(CAMERAS, 1):
        pixels, info, _, _ = observations[camera]
        matrix = np.asarray(mapping["matrices"][f"H{number}_to_canvas"], float)
        require(matrix.shape == (3, 3) and np.isfinite(matrix).all() and np.linalg.matrix_rank(matrix) == 3,
                f"{camera}: invalid surface-point mapping.")
        fit, saved_to_canvas, sign, transform = player.fixed_projection(camera, number, info, mapping)
        maps = measure(f"Get fixed BEV maps · camera {number}", player.fixed_map,
                       camera, number, info, mapping, transform=transform)
        image = measure(f"Remap ground BEV · camera {number}", player.remap_fixed_camera, camera, pixels, maps)
        coverage = player.ground_coverage.get(camera)
        if coverage is None or coverage["map"] is not maps[0]:
            # The map uses -1 for invalid source pixels. The mask and its
            # optional Split PNG can be reused as long as this map is current.
            coverage = {"map": maps[0], "mask": cv2.compare(maps[0], 0, cv2.CMP_GE)}
            player.ground_coverage[camera] = coverage

        camera_geometry = reconstructed.get(camera, {})
        anchored = scenes.get(camera) or camera_geometry.get("anchored")
        if anchored:
            points = anchored["points"]
            uv = np.asarray([point["pixel_uv"] for point in points], float).reshape(-1, 2)
            metric_footprint = _anchored_canvas(anchored, saved_to_canvas, size, sign * matrix[2],
                                               side / BEV_EXTENT_M, fit)
            ground = metric_footprint["ground_points"]
            xy = np.asarray([point["pixel_uv"] for point in ground]).reshape(-1, 2)
            rays = np.column_stack((xy * (2 / side) - 1, np.ones(len(xy))))
            context_ground = [dict(point, pixel_uv=uv.tolist())
                              for point, uv in zip(ground, context_pixels(rays, side))]
        else:
            points = camera_geometry.get("points", pair["points"][camera])
            reference = info["fisheye_reference"]
            rectifier = MeiRectifier({camera: reference}, tuple(reference["output_size"]))
            uv = np.asarray([point["pixel_uv"] for point in points], float).reshape(-1, 2)
            if len(uv):
                uv = rectifier.raw_to_perspective(camera, uv)
            metric_footprint, context_ground = {}, []
        rays = np.column_stack((uv, np.ones(len(uv)))) @ transform.T
        mapped = [dict(point, pixel_uv=xy.tolist(), in_frame=True)
                  for point, xy in zip(points, context_pixels(rays, side))
                  if np.isfinite(xy).all() and np.all((0 <= xy) & (xy < side))]
        contexts[camera] = {"size_px": size, "image": image, "coverage": coverage, "points": mapped,
                            "saved_to_context": transform, "metric_footprint": metric_footprint,
                            "anchored": {"ground_points": context_ground}}
    return contexts


def coverage_mask(context):
    coverage = context["coverage"]
    if "mask" not in coverage:
        coverage["mask"] = _decode_png(coverage["png_base64"], alpha=True)
    return coverage["mask"]


def split_transform(contexts):
    """Validate the ground footprints and return the mapping used by Container Split."""
    reference = contexts["camera1"]
    donor = contexts["camera2"]
    reference_quad = _ground_quad(reference["metric_footprint"])
    donor_quad = _ground_quad(donor["metric_footprint"])
    with span("Compute split alignment matrix"):
        inverse = np.linalg.inv(_ground_homography(donor_quad, reference_quad))
        sign = np.sign(inverse[2] @ [*reference_quad.mean(axis=0), 1.])
        require(sign != 0, "Reference footprint lies on an alignment horizon.")
        side = reference["size_px"][0]
        normalise = context_normalisation(side)
        return sign * (normalise @ inverse @ np.linalg.inv(normalise))


def render_split(player, contexts):
    transform = split_transform(contexts)
    reference = contexts["camera1"]
    donor = contexts["camera2"]
    side = reference["size_px"][0]
    donor_image = donor.get("image")
    if donor_image is None:
        with span("Decode split donor image and mask"):
            donor_image = _decode_png(donor["png_base64"])
            donor_mask = coverage_mask(donor)
    else:
        donor_mask = coverage_mask(donor)
    donor_layer = measure("Warp split donor", _warp_context, donor_image, donor_mask, transform, side)
    layers = {"Encode split donor PNG": donor_layer}
    if "png_base64" not in reference:
        layers["Encode split reference PNG"] = reference["image"]
    coverage = reference["coverage"]
    if "png_base64" not in coverage:
        alpha = coverage["mask"]
        mask = cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGRA)
        mask[:, :, 3] = alpha
        layers["Encode split reference mask PNG"] = mask
    encoded = player.encode_png_batch(layers, "Encode split PNG layers")
    if "Encode split reference mask PNG" in encoded:
        coverage["png_base64"] = encoded["Encode split reference mask PNG"]
    reference_png = reference.get("png_base64") or encoded["Encode split reference PNG"]
    return {"size": reference["size_px"], "ground_points": reference["anchored"]["ground_points"],
            "reference": reference_png, "reference_mask": coverage["png_base64"],
            "donor": encoded["Encode split donor PNG"]}


def fixed_bev_maps(camera, reference, transform):
    # Map construction. Trace each BEV output pixel back to its fisheye
    # source pixel. Return the two coordinate arrays consumed by cv2.remap.
    label = f"camera {CAMERAS.index(camera) + 1}"
    side = BEV_SIZE_PX
    width, height = reference["raw_size"]
    rectifier = MeiRectifier({camera: reference}, tuple(reference["output_size"]))
    with span(f"Solve fixed BEV inverse projection · {label}"):
        inverse = np.linalg.solve(np.asarray(reference["K_rect"]), np.linalg.inv(transform))
        intrinsic, distortion, xi, _, rotation = rectifier._camera(camera)
        k1, k2, p1, p2 = distortion
        turning_points = np.roots([5 * k2, 3 * k1, 1.])
        positive = turning_points[np.isreal(turning_points) & (turning_points.real > 0)].real
        turning_radius = positive.min() if positive.size else None
        rotate = not np.array_equal(rotation, np.eye(3))

    # The square-radius projection has only side + 1 distinct radii. Tabulate
    # their angle factors once so every tile can reuse the trigonometry.
    axis = np.arange(side)
    coordinates = (axis - side / 2) / (side / 4)
    radius_indices = np.abs(2 * axis - side)
    radius = np.arange(side + 1) / (side / 2)
    angle = np.where(radius <= 1, np.arctan(radius), np.pi / 4 + (radius - 1) * (3 * np.pi / 4))
    ray_scale = np.divide(np.sin(angle), radius, out=np.zeros_like(radius), where=radius > 0)
    ray_depth = np.cos(angle)
    maps = np.full((2, side, side), -1, dtype=np.float32)
    # The first output row and column are outside the valid context.
    for start in range(1, side, 128):
        rows = slice(start, start + 128)
        with span(f"Build fixed BEV pixel grid and rays · {label}"):
            radii = np.maximum(radius_indices[rows, None], radius_indices[None, 1:])
            factor = ray_scale[radii]
            rays = np.empty((*radii.shape, 3))
            rays[:, :, 0] = coordinates[None, 1:] * factor
            rays[:, :, 1] = coordinates[rows, None] * factor
            rays[:, :, 2] = ray_depth[radii]
            rays = rays.reshape(-1, 1, 3)
        # Ray matrix multiply loop. The tile timing covers only this multiply.
        # The following stages time lens projection and masking separately.
        with span(f"Multiply fixed BEV ray matrix · {label}"):
            projected = cv2.transform(rays, inverse)
        with span(f"Project fixed BEV rays to fisheye · {label}"):
            if rotate:
                projected = cv2.transform(projected, rotation.T)
            ray_x, ray_y, ray_z = projected.reshape(-1, 3).T
            radial_sq = ray_x * ray_x + ray_y * ray_y
            norm = np.sqrt(radial_sq + ray_z * ray_z)
            denominator = ray_z + xi * norm
            valid = denominator > 1e-12
            if xi > 1:
                valid &= xi * ray_z + norm >= 0
            if turning_radius is not None:
                valid &= radial_sq < turning_radius * denominator ** 2
            # Reuse the validity denominator for Mei projection. The shared
            # point projector would recompute norms and the lens turning radius.
            denominator[~valid] = np.nan
            x, y = ray_x / denominator, ray_y / denominator
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 * r2
            xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            u = intrinsic[0, 0] * xd + intrinsic[0, 1] * yd + intrinsic[0, 2]
            v = intrinsic[1, 1] * yd + intrinsic[1, 2]
        with span(f"Mask and store fixed BEV coordinates · {label}"):
            inside = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
            maps[0, rows, 1:] = np.where(inside, u, -1).reshape(radii.shape)
            maps[1, rows, 1:] = np.where(inside, v, -1).reshape(radii.shape)
    return maps[0], maps[1]


def fixed_remap_bounds(map_x):
    valid = map_x >= 0
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    if rows.size:
        return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
    return None


def fixed_lens(info):
    reference = info["fisheye_reference"]
    lens = ("K", "D", "xi", "K_rect", "R_rect", "raw_size", "output_size")
    return info["size_px"], [reference.get(name) for name in lens]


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


def wide_perspective_maps(camera, reference, size):
    # Wide intrinsics have zero skew. Reuse the X and Y ray components, and
    # process row blocks to bound memory while applying the shared Mei model.
    width, height = size
    rectifier = MeiRectifier({camera: reference}, size)
    K, D, xi, K_rect, R_rect = rectifier._camera(camera)
    inverse = np.linalg.inv(K_rect)
    x = np.arange(width) * inverse[0, 0] + inverse[0, 2]
    y = np.arange(height) * inverse[1, 1] + inverse[1, 2]
    mx = np.empty((height, width), dtype=np.float32)
    my = np.empty_like(mx)
    for start in range(0, height, 128):
        rows = slice(start, start + 128)
        rays = np.empty((len(y[rows]), width, 3))
        rays[:, :, 0] = x
        rays[:, :, 1] = y[rows, None]
        rays[:, :, 2] = 1.
        directions = cv2.transform(rays, R_rect.T).reshape(-1, 3)
        raw = rectifier._mei_project(directions, K, D, xi).reshape(rays.shape[:2] + (2,))
        mx[rows], my[rows] = raw[:, :, 0], raw[:, :, 1]
    return mx, my


def render_perspective(pixels, reference, camera, uv, visibility, inferred, cache, *, preview=False):
    # Match the shared wide preview's focal length, including its adjustment
    # to keep the observed corners inside the 2560 x 1440 output.
    width, height = size = PERSPECTIVE_SIZE
    inverse_saved_K = np.linalg.inv(np.asarray(reference["K_rect"], float))
    default_focal = width / (2 * math.tan(math.radians(80))) * math.sqrt(6 / BEV_EXTENT_M)
    focal = default_focal
    observed = uv[visibility > 0]
    rays = observed @ inverse_saved_K.T
    frame_fraction = np.max(np.abs(rays[:, :2]) / [width / 2 - 2, height / 2 - 2], initial=0.)
    if frame_fraction > 0:
        focal = min(focal, 1 / frame_fraction)
    intrinsic = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
    conversion = intrinsic @ inverse_saved_K
    # Keep the full-resolution fit and overlay transform. Only change the sampling grid.
    sample_size = size
    if preview:
        sample_size = (width // 2, height // 2)
        intrinsic[:2] *= 0.5
    number = CAMERAS.index(camera) + 1
    raw_height, raw_width = pixels.shape[:2]
    key = json_bytes([*(reference.get(name) for name in ("K", "D", "xi", "R_rect")),
                      intrinsic.tolist(), pixels.shape[:2]])
    # Keep the usual preview maps across short zoom changes. Bound memory to
    # one normal and one adjusted preview grid plus one full grid per camera.
    slot = (camera, preview, preview and focal != default_focal)
    entry = cache.get(slot)
    if entry is None or entry[0] != key:
        with span(f"Build wide perspective maps · camera {number}"):
            wide_reference = {**reference, "K_rect": intrinsic.tolist(), "output_size": sample_size}
            mx, my = wide_perspective_maps(camera, wide_reference, sample_size)
            invalid = ~(np.isfinite(mx) & np.isfinite(my) & (mx >= 0) & (mx <= raw_width - 1)
                        & (my >= 0) & (my <= raw_height - 1))
            # OpenCV's constant black border can handle these on every remap.
            mx[invalid] = my[invalid] = -1
            entry = cache[slot] = key, mx, my
    _, mx, my = entry
    image = measure(f"Remap wide perspective · camera {number}", cv2.remap,
                    pixels, mx, my, cv2.INTER_LINEAR)
    wide_uv = uv @ conversion.T
    keypoints = pack_keypoints(wide_uv[:, :2] / wide_uv[:, 2:3], visibility, size)
    predictions = predicted_keypoints(inferred, visibility, size, conversion)
    return image, keypoints, predictions


def bev_keypoints(context, uv, visibility):
    size = context["size_px"]
    rays = uv @ np.asarray(context["saved_to_context"]).T
    return pack_keypoints(context_pixels(rays, size[0]), visibility, size, coverage_mask(context))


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
    def __init__(self, dataset_path=None):
        self.sources = SourceFiles()
        self.store = PlaybackSourceStore(self.sources)
        if dataset_path is not None:
            dataset_path = Path(dataset_path).expanduser().resolve()
        export_path = dataset_path if dataset_path is not None else relative_file(ROOT, EXPORT)
        dataset = json.loads(export_path.read_bytes())
        self.export_info = dataset.get("info", {})
        self.categories = dataset.get("categories")
        self.pairs = dataset["pairs"]
        require(bool(self.pairs), "The Pin Point export contains no frame pairs.")
        self.cameras = {
            camera: parse_camera(camera, len(self.pairs), dataset_path, dataset) for camera in CAMERAS
        }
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
        self.encoders = ThreadPoolExecutor(max_workers=len(CAMERAS))
        self.fixed_maps = {}
        self.wide_maps = {}
        self.ground_coverage = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        with self.lock:
            self.captures.close()
            self.encoders.shutdown()

    def metadata(self):
        return {"fps": self.fps, "frames": len(self.pairs),
                "keypoints": list(POINT_LABELS.values()), "skeleton": ANNOTATION_EDGES}

    def check(self):
        for index in range(len(self.pairs)):
            self.verified_inputs(index, ("fixed",))

    def read_pair(self, index, pair):
        observations = {}
        for number, (camera, (_, labels)) in enumerate(self.cameras.items(), 1):
            label = f"camera {number}"
            image, annotation = labels[index]
            pixels = measure(f"Read video frame · {label}", self.readers[camera].read, index)
            info = verified_frame(self.sources, pixels, pair, camera, image)
            keypoints = measure(f"Validate COCO keypoints · {label}",
                                self.keypoints, index, camera, annotation, info)
            observations[camera] = (pixels, info, annotation, keypoints)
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

    def frame(self, index, mode, *, record=False, preview=False, predictions=False):
        require(0 <= index < len(self.pairs), "Frame index is outside the video.")
        require(mode in DISPLAY_MODES, "Unknown playback view.")
        require(not record or mode != "fixed", "Fixed BEV preview does not record.")
        views = dict.fromkeys((mode, *RECORDING_VIEWS)) if record else (mode,)
        trace = CURRENT_TRACE.get()
        queued = perf_counter() if trace is not None else None
        with self.lock:
            start = perf_counter()
            if trace is not None:
                trace.add("Wait for playback lock", (start - queued) * 1000)
            with profile_functions():
                # Recordings and alpha-composited split layers always use the full renderer.
                frame = self.render_frame(index, views, preview=preview and not record and mode != "split",
                                          predictions=predictions)
            frame["processing_ms"] = (perf_counter() - start) * 1000
            return frame

    def verified_inputs(self, index, views):
        pair = self.pairs[index]
        with self.sources.frame_snapshot():
            observations = self.read_pair(index, pair)
            saved = (measure("Validate saved geometry", geometry, self.sources, self.store, pair)
                     if tuple(views) != ("raw",) else None)
        return observations, saved

    def display_payload(self, index, mode, *, record=False, preview=False, predictions=False):
        frame = self.frame(index, mode, record=record, preview=preview, predictions=predictions)
        return measure("Serialize response JSON", json_bytes, frame)

    def encode_camera_pngs(self, images, stage):
        labels = {camera: f"{stage} · camera {CAMERAS.index(camera) + 1}" for camera in images}
        encoded = self.encode_png_batch({labels[camera]: pixels for camera, pixels in images.items()},
                                        f"{stage} · pair")
        return {camera: encoded[label] for camera, label in labels.items()}

    def encode_png_batch(self, images, stage):
        trace = CURRENT_TRACE.get()
        with span(stage):
            # cProfile observes the current thread. A single encode also
            # needs no worker dispatch.
            if len(images) == 1 or (trace is not None and trace.source is not None):
                return {label: measure(label, png_base64, pixels) for label, pixels in images.items()}
            if trace is None:
                return dict(zip(images, self.encoders.map(png_base64, images.values())))
            encoded = {}
            for label, (png, ms) in zip(images, self.encoders.map(timed_png, images.values())):
                trace.add(label, ms)
                encoded[label] = png
            return encoded

    def render_frame(self, index, views, *, preview=False, predictions=False):
        observations, saved = self.verified_inputs(index, views)
        export = self.pairs[index]
        frame = {"index": index, "pair_id": export["pair_id"], "pair_name": export["name"],
                 "homography": (export.get("homography_reference") or {}).get("run_id", "Unassigned"),
                 "annotations": {}, "views": {view: {} for view in views}, "projected_keypoints": {},
                 "predicted_keypoints": {}}
        for camera, (_, info, annotation, _) in observations.items():
            frame["annotations"][camera] = {
                "filename": info["filename"], "keypoints": annotation["keypoints"],
                "num_keypoints": annotation["num_keypoints"],
            }
        if "raw" in views:
            originals = {camera: data[0] for camera, data in observations.items()}
            frame["views"]["raw"] = (preview_images(frame, originals) if preview else
                                     self.encode_camera_pngs(originals, "Encode fisheye PNG"))
        if tuple(views) == ("raw",):
            return frame

        if "fixed" in views:
            images = self.render_fixed_bev(observations, saved["result"])
            frame["views"]["fixed"] = (preview_images(frame, images) if preview else
                                       self.encode_camera_pngs(images, "Encode fixed BEV PNG"))
            return frame

        pair, coordinates = measure("Project annotations", self.project_annotations, index,
                                    {c: data[3] for c, data in observations.items()})
        mapping = saved["result"]
        ground = "bev" in views or "split" in views
        direct = not ground or uses_direct_ground_bev(observations, mapping)
        # Measured points project directly. Only predicted points, split alignment
        # and the shared fallback need a fitted cuboid during preview.
        scenes = {}
        reconstruction = None
        if not preview or predictions or not direct:
            scenes, reconstruction = self.fit_pose(pair, mapping, direct)
        self.render_views(frame, observations, pair, coordinates, saved, reconstruction,
                          scenes=scenes, preview=preview)
        return frame

    @staticmethod
    def fit_pose(pair, mapping, direct):
        # Container pose fitting. The shared metric fit can use the rectified
        # observations directly. Keep the independent fits for fallback views.
        scenes = calibrated_pose(pair, mapping) if direct else None
        reconstruction = None
        if not scenes or any(not scenes.get(camera) for camera in CAMERAS):
            reconstruction = measure("Fit container pose", pose_reconstruction, pair)
        return scenes, reconstruction

    @staticmethod
    def fixed_projection(camera, number, info, mapping):
        canvas = mapping["canvas"]
        floor = mapping.get("metric_ground", {}).get("reference", {})
        require(canvas.get("metric") and floor.get("width_mm") and floor.get("length_mm"),
                "Fixed BEV requires a metric ground mapping and a measured floor reference.")
        anchor = [floor["width_mm"] / 2000, floor["length_mm"] / 2000]
        side = BEV_SIZE_PX
        scale = (side / BEV_EXTENT_M) / canvas["pixels_per_metre"]
        fit = np.array([[scale, 0, (side - scale * canvas["width_px"]) / 2],
                        [0, scale, (side - scale * canvas["height_px"]) / 2], [0, 0, 1.]])
        reference = info["fisheye_reference"]
        require(info["size_px"] == reference["raw_size"], f"{camera}: fisheye calibration size mismatch.")
        matrix = np.asarray(mapping["matrices"][f"H{number}_to_canvas"], float)
        sign = _ground_sign(matrix, canvas, anchor)
        require(sign is not None, f"{camera}: invalid ground reference.")
        saved_to_canvas = fit @ matrix
        transform = sign * (context_normalisation(side) @ saved_to_canvas)
        return fit, saved_to_canvas, sign, transform

    def fixed_map(self, camera, number, info, mapping, *, transform=None):
        if transform is None:
            _, _, _, transform = self.fixed_projection(camera, number, info, mapping)
        reference = info["fisheye_reference"]
        # Map construction runs when this camera has no cached entry or its
        # effective transform or lens parameters have changed.
        key = fixed_lens(info), transform.tolist()
        entry = self.fixed_maps.get(camera)
        if entry is None or entry[0] != key:
            maps = measure(f"Build fixed BEV maps · camera {number}", fixed_bev_maps, camera, reference, transform)
            entry = key, maps, fixed_remap_bounds(maps[0])
            self.fixed_maps[camera] = entry
        return entry[1]

    def remap_fixed_camera(self, camera, pixels, maps):
        # Keep regions of the canvas with no source pixels black. Limiting
        # OpenCV to the cached bounds avoids sampling the empty outer strips.
        bounds = self.fixed_maps[camera][2]
        warped = np.zeros((*maps[0].shape, *pixels.shape[2:]), dtype=pixels.dtype)
        if bounds is not None:
            cv2.remap(pixels, maps[0][bounds], maps[1][bounds], cv2.INTER_LINEAR, dst=warped[bounds])
        return warped

    def render_fixed_bev(self, observations, mapping):
        # Remapping both cameras. Each cv2.remap samples one frame using its
        # cached maps. Encode the camera outputs after the remap loop.
        images = {}
        for number, camera in enumerate(CAMERAS, 1):
            pixels, info, _, _ = observations[camera]
            maps = measure(f"Get fixed BEV maps · camera {number}", self.fixed_map, camera, number, info, mapping)
            images[camera] = measure(f"Remap fixed BEV · camera {number}",
                                     self.remap_fixed_camera, camera, pixels, maps)
        return images

    def prepare_fixed_bev(self):
        first = self.pairs[0]
        assignment = first["homography_reference"]
        for pair in self.pairs[1:]:
            assigned = pair["homography_reference"]
            require(all(assigned[key] == assignment[key] for key in ("run_id", "result_path"))
                    and all(fixed_lens(pair["images"][camera]) == fixed_lens(first["images"][camera])
                            for camera in CAMERAS),
                    "Native Fixed BEV requires the same calibration and ground mapping for every pair.")
        mapping = measure("Validate saved geometry", geometry, self.sources, self.store, first)["result"]
        maps = tuple(measure(f"Convert fixed BEV maps · camera {number}", cv2.convertMaps,
                             *self.fixed_map(camera, number, first["images"][camera], mapping), cv2.CV_16SC2)
                     for number, camera in enumerate(CAMERAS, 1))
        self.fixed_maps.clear()
        return maps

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

    def render_views(self, frame, observations, pair, coordinates, saved, reconstruction, *,
                     scenes=None, preview=False):
        views = frame["views"]
        if "perspective" in views:
            mapping = saved["result"]
            if scenes is None:
                scenes = measure("Fit calibrated scenes", calibrated_scenes, reconstruction["cameras"],
                                 pair["cuboid"], mapping["matrices"], mapping["canvas"].get("pixels_per_metre"))
            images = {}
            projected = frame["projected_keypoints"]["perspective"] = {}
            predicted = frame["predicted_keypoints"]["perspective"] = {}
            for camera, (pixels, info, _, _) in observations.items():
                uv, visibility = coordinates[camera]
                anchored = scenes.get(camera)
                if not anchored and reconstruction is not None:
                    anchored = reconstruction["cameras"][camera]["anchored"]
                number = CAMERAS.index(camera) + 1
                images[camera], projected[camera], predicted[camera] = measure(
                    f"Render wide perspective · camera {number}", render_perspective,
                    pixels, info["fisheye_reference"], camera, uv, visibility,
                    anchored["points"] if anchored else [], self.wide_maps, preview=preview,
                )
            frame["views"]["perspective"] = (
                preview_images(frame, images, canvas_size=PERSPECTIVE_SIZE) if preview else
                self.encode_camera_pngs(images, "Encode wide perspective PNG"))
        if "bev" in views or "split" in views:
            bev = measure("Render ground BEV", render_bev, self, observations, pair, saved, reconstruction, scenes)
        if "bev" in views:
            images = frame["views"]["bev"]
            projected = frame["projected_keypoints"]["bev"] = {}
            predicted = frame["predicted_keypoints"]["bev"] = {}
            if preview:
                pixels = {camera: context["image"] if "image" in context else _decode_png(context["png_base64"])
                          for camera, context in bev.items()}
                images.update(preview_images(frame, pixels))
            else:
                pending = {camera: context["image"] for camera, context in bev.items() if "png_base64" not in context}
                if pending:
                    for camera, png in self.encode_camera_pngs(pending, "Encode ground BEV PNG").items():
                        bev[camera]["png_base64"] = png
                images.update({camera: context["png_base64"] for camera, context in bev.items()})
            for camera, context in bev.items():
                uv, visibility = coordinates[camera]
                number = CAMERAS.index(camera) + 1
                projected[camera] = measure(f"Project ground BEV keypoints · camera {number}",
                                            bev_keypoints, context, uv, visibility)
                predicted[camera] = predicted_keypoints(context["points"], visibility, context["size_px"])
        if "split" in views:
            frame["views"]["split"] = render_split(self, bev)
