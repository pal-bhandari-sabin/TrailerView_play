"""Exercise the delivery command with the original two-camera recordings."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from playback import Playback
from run import DEFAULT_DATASET, ROOT
from submission import prepare_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "filtered"

    def prepare(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "run.py"), *args, "--prepare-submission", str(self.folder)],
            capture_output=True, text=True, cwd=ROOT,
        )

    @unittest.skipUnless(DEFAULT_DATASET.is_file() and shutil.which("ffmpeg"), "needs 2 fps export and ffmpeg")
    def test_pairs_stay_synchronized_across_rejections(self):
        source = json.loads(DEFAULT_DATASET.read_bytes())
        result = self.prepare("--dataset", str(DEFAULT_DATASET))
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.folder / "selection.csv").open(newline="") as report:
            rows = list(csv.DictReader(report))
        self.assertEqual(len(rows), 22)
        rejected = {int(row["source_index"]): row["reason"] for row in rows if not row["output_index"]}
        self.assertEqual(set(rejected), {6, 19})
        self.assertIn("poor_fit", rejected[6])
        self.assertIn("camera2", rejected[19])
        self.assertIn("3", rejected[19])
        kept = [*range(6), *range(7, 19), 20, 21]
        self.assertEqual([rows[i]["output_index"] for i in kept], list(map(str, range(20))))

        path = self.folder / "keypoints.json"
        export = json.loads(path.read_bytes())
        self.assertEqual(export["pairs"], [source["pairs"][i] for i in kept])
        self.assertEqual(len(export["images"]), 40)
        self.assertEqual(len(export["annotations"]), 40)
        original = {label["image_id"]: label for label in source["annotations"]}
        for label in export["annotations"]:
            self.assertEqual(label, original[label["image_id"]])
        with Playback(path) as player:
            self.assertEqual(player.fps, 2)
            player.check()  # Both decoded videos must match every archived original pixel for pixel.
            for index in (5, 6, 17, 18, 19):
                # The CLI verified every split in the pose environment. Independently
                # seek across the cuts and inspect the labels in the raw player.
                frame = player.frame(index, "raw", preview=True)
                self.assertEqual(frame["pair_id"], source["pairs"][kept[index]]["pair_id"])
                for image in source["images"]:
                    if image["frame_index"] == kept[index]:
                        self.assertEqual(frame["annotations"][image["camera"]]["keypoints"],
                                         original[image["id"]]["keypoints"])

    def test_existing_output_is_never_overwritten(self):
        self.folder.mkdir()
        marker = self.folder / "keypoints.json"
        marker.write_text("keep this")
        result = self.prepare("--bundled-1fps")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exists", result.stderr)
        self.assertEqual(marker.read_text(), "keep this")

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_bundled_camera_ids_are_unique_in_combined_export(self):
        result = self.prepare("--bundled-1fps")
        self.assertEqual(result.returncode, 0, result.stderr)
        path = self.folder / "keypoints.json"
        export = json.loads(path.read_bytes())
        self.assertEqual(len({image["id"] for image in export["images"]}), 10)
        self.assertEqual(len({label["id"] for label in export["annotations"]}), 10)
        with Playback(path) as player:
            self.assertEqual(player.fps, 1)
            self.assertEqual(len(player.pairs), 5)
            player.check()

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_sparse_pairs_do_not_hide_archive_failures_or_publish_empty_export(self):
        with Playback() as player:
            for _, label in player.cameras["camera1"][1]:
                label.update(keypoints=[0] * 24, num_keypoints=0)
            with self.assertRaisesRegex(ValueError, "No frame pairs"):
                prepare_submission(player, self.folder)
            self.assertFalse(self.folder.exists())
            player.pairs[0]["images"]["camera2"]["sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "checksum changed"):
                prepare_submission(player, self.folder)
            self.assertFalse(self.folder.exists())
