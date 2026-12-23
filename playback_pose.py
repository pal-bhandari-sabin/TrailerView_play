"""Build the pose geometry used by the playback views."""
from copy import deepcopy
from functools import lru_cache
import json

import numpy as np

from frame_debug import measure
from cuboid_pose.cuboid_reconstruction import anchored_projection
from cuboid_pose.metric_cuboid import calibrated_scenes
from cuboid_pose.pinned_cuboid import fit_record, project_model


def pose_reconstruction(pair):
    """Fit the verified fisheye inputs and copy geometry before view-specific edits."""
    image_keys = ("size_px", "fisheye_reference", "path", "filename")
    record = {key: pair[key] for key in ("cuboid", "points", "calibrations")}
    record["images"] = {
        camera: {key: info[key] for key in image_keys if key in info}
        for camera, info in pair["images"].items()
    }
    return deepcopy(_reconstruct(json.dumps(record, sort_keys=True, allow_nan=False)))


def calibrated_pose(pair, mapping):
    """Fit the shared ground pose directly from rectified pins when order is stable."""
    canvas = mapping["canvas"]
    if not canvas.get("metric"):
        return None
    views = {}
    for camera, points in pair["points"].items():
        ids = [point["id"] for point in points]
        # anchored_projection may sort the points depending on the independent
        # fit status. Use the shortcut only when that cannot change the order.
        if len(ids) < 4 or ids != sorted(ids):
            return None
        views[camera] = {"anchored": {
            "K": pair["images"][camera]["fisheye_reference"]["K_rect"],
            "points": [{"id": point["id"], "pixel_uv": point["perspective_pixel_uv"], "predicted": False}
                       for point in points],
        }}
    inputs = (views, pair["cuboid"], mapping["matrices"], canvas.get("pixels_per_metre"))
    serialized = json.dumps(inputs, sort_keys=True, allow_nan=False)
    return deepcopy(measure("Fit calibrated scenes", _fit_calibrated, serialized))


@lru_cache(maxsize=16)
def _fit_calibrated(serialized):
    #  json.
    return calibrated_scenes(*json.loads(serialized))


@lru_cache(maxsize=16)
def _reconstruct(serialized):
    record = json.loads(serialized)
    # The editor's leave-one-out diagnostic adds reports to these fits.
    # Playback needs the poses fitted with all observed corners.
    model = fit_record(record, validate=False)
    vertices = np.asarray(model["vertices_m"])
    dimensions = record["cuboid"]
    lower = vertices[[4, 5, 7, 6]]
    upper = vertices[[0, 1, 3, 2]]
    ground = lower + dimensions["clearance_m"] / dimensions["d3_m"] * (lower - upper)
    cameras = {}
    for camera, fit in model["cameras"].items():
        image = record["images"][camera]
        reference = image["fisheye_reference"]
        calibration = record["calibrations"][camera]
        points = [dict(point, predicted=False) for point in record["points"][camera]]
        observed = {point["id"] for point in points}
        view = {
            "fit": fit,
            "points": points,
            "ground_points": [],
            "size_px": image["size_px"],
            "display_image": {key: image[key] for key in ("path", "filename", "size_px") if key in image},
            "projection": {"model": "mei", "parameters": reference},
        }
        view["anchored"] = anchored_projection(camera, view, points, vertices)
        if fit["status"] == "ok":
            for point_id, uv in enumerate(fit["projected_image_uv"], 1):
                if point_id not in observed:
                    points.append({"id": point_id, "pixel_uv": uv, "predicted": True,
                                   "perspective_pixel_uv": fit["projected_uv"][point_id - 1]})
            raw, rectified, depths = project_model(ground, fit["rvec"], fit["tvec_m"], calibration, reference)
            for point_id, raw_uv, rectified_uv, depth in zip((5, 6, 8, 7), raw, rectified, depths):
                if depth > 1e-6 and np.isfinite(raw_uv).all():
                    view["ground_points"].append({
                        "id": point_id, "pixel_uv": raw_uv.tolist(),
                        "perspective_pixel_uv": rectified_uv.tolist(), "predicted": point_id not in observed,
                    })
        cameras[camera] = view
    return {"vertices_m": model["vertices_m"], "edges": model["edges"], "dimensions_m": dimensions,
            "ground_vertices_m": ground.tolist(), "cameras": cameras}
