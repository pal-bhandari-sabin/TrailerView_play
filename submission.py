"""Build a separate, lossless two-camera export for Container Split."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from playback import (CAMERAS, Playback, calibrated_scenes, render_bev, require,
                      split_transform, uses_direct_ground_bev)
from cuboid_pose.ground_blend import _ground_quad


def rejection_reason(player, index):
    # A corrupt archive or stale calibration is a dataset error. Let it stop the export.
    observations, saved = player.verified_inputs(index, ("split",))
    sparse = [f"{camera} has {label['num_keypoints']} labeled corners (minimum 4)"
              for camera, (_, _, label, _) in observations.items() if label["num_keypoints"] < 4]
    if sparse:
        return ", ".join(sparse)

    pair, _ = player.project_annotations(index, {c: data[3] for c, data in observations.items()})
    mapping = saved["result"]
    scenes, reconstruction = player.fit_pose(pair, mapping, uses_direct_ground_bev(observations, mapping))
    if scenes is None:
        # When the direct shortcut is unavailable the renderer tries the joint fit
        # with the reconstructed views before using individual camera poses.
        scenes = calibrated_scenes(reconstruction["cameras"], pair["cuboid"], mapping["matrices"],
                                   mapping["canvas"].get("pixels_per_metre"))
    if reconstruction:
        failed = []
        for camera, view in reconstruction["cameras"].items():
            fit = view["fit"]
            if not scenes.get(camera) and fit["status"] != "ok":
                failed.append(f"{camera} {fit['status']}")
        if failed:
            return "No reliable pose: " + ", ".join(failed)

    contexts = render_bev(player, observations, pair, saved, reconstruction, scenes)
    try:
        split_transform(contexts)
        # The browser also needs the reference footprint in display coordinates.
        _ground_quad(contexts["camera1"]["anchored"])
    except (ValueError, np.linalg.LinAlgError) as exc:
        return str(exc)
    return ""


def write_video(source, target, rejected):
    # Remove the same source indices from both streams and close gaps at the source FPS.
    drop = "+".join(f"eq(n,{index})" for index in rejected) or "0"
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-map", "0:v:0",
        "-vf", f"select='not({drop})',setpts=N/FRAME_RATE/TB",
        "-c:v", "libx264rgb", "-crf", "0", "-preset", "veryfast", "-threads", "2", str(target),
    ], capture_output=True, text=True)
    require(result.returncode == 0, f"Cannot encode {target.name}: {result.stderr.strip()}")


def filtered_dataset(player, kept):
    videos = {camera: f"{camera}.mp4" for camera in CAMERAS}
    info = dict(player.export_info, videos=videos, fps=player.fps, frame_index_base=0)
    categories = player.categories
    if not categories:
        # The bundled 1 fps clip stores a separate COCO file beside each video.
        categories = json.loads(player.cameras["camera1"][0].with_suffix(".json").read_bytes())["categories"]
    images, annotations = [], []
    for output_index, source_index in enumerate(kept):
        for camera in CAMERAS:
            image, label = player.cameras[camera][1][source_index]
            if not player.categories:
                # Per-camera COCO IDs overlap. Make their links unique in the combined file.
                new_id = len(images) + 1
                image = dict(image, id=new_id)
                label = dict(label, id=new_id, image_id=new_id)
            images.append(dict(image, frame_index=output_index))
            annotations.append(label)
    return dict(info=info, categories=categories, images=images, annotations=annotations,
                pairs=[player.pairs[i] for i in kept])


def prepare_submission(player, destination):
    require(not destination.exists(), f"Destination already exists: {destination}. Choose a new folder.")
    require(shutil.which("ffmpeg"), "Preparing a submission requires FFmpeg with libx264rgb.")
    kept, rejected = [], []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp) / "export"
        folder.mkdir()
        with (folder / "selection.csv").open("w", newline="", encoding="utf-8") as stream:
            report = csv.writer(stream)
            report.writerow(["source_index", "output_index", "pair_id", "camera1_pins", "camera2_pins", "reason"])
            for index, pair in enumerate(player.pairs):
                reason = rejection_reason(player, index)
                counts = [player.cameras[c][1][index][1]["num_keypoints"] for c in CAMERAS]
                report.writerow([index, "" if reason else len(kept), pair["pair_id"], *counts, reason])
                if reason:
                    rejected.append(index)
                    print(f"Excluded pair {index}: {reason}", flush=True)
                else:
                    kept.append(index)
        require(kept, "No frame pairs passed the submission checks.")
        dataset = filtered_dataset(player, kept)
        for camera, name in dataset["info"]["videos"].items():
            write_video(player.cameras[camera][0], folder / name, rejected)
        manifest = folder / "keypoints.json"
        manifest.write_text(json.dumps(dataset, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        with Playback(manifest) as filtered:
            require(np.isclose(filtered.fps, player.fps), "The submission frame rate changed.")
            # Rendering verifies each decoded pair against the archive, exercises
            # the donor warp and checks the display footprint after reindexing.
            for index in range(len(kept)):
                frame = filtered.frame(index, "split")
                _ground_quad(frame["views"]["split"])
        folder.rename(destination)
    print(f"Verified {len(kept)}/{len(player.pairs)} pairs at {player.fps:g} fps in {destination}.")
