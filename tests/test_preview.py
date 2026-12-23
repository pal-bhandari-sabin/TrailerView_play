"""Integration checks using the two-camera exports and the shared geometry."""
import base64
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import playback
from playback import Playback, VideoReader
from run import DEFAULT_DATASET


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.player = Playback(DEFAULT_DATASET if DEFAULT_DATASET.is_file() else None)
        self.addCleanup(self.player.close)

    def test_preview_keeps_camera_coordinates_and_reduces_payload(self):
        for view in ("raw", "fixed", "bev", "perspective"):
            with self.subTest(view=view):
                preview = self.player.display_payload(0, view, preview=True)
                original = self.player.display_payload(0, view)
                self.assertLess(len(preview), len(original) / 5)
                fast, full = json.loads(preview), json.loads(original)
                self.assertEqual(fast["annotations"], full["annotations"])
                self.assertEqual(fast["projected_keypoints"], full["projected_keypoints"])
                for camera in ("camera1", "camera2"):
                    jpg = base64.b64decode(fast["views"][view][camera])
                    png = base64.b64decode(full["views"][view][camera])
                    self.assertTrue(jpg.startswith(b"\xff\xd8"))
                    self.assertTrue(png.startswith(b"\x89PNG"))
                    small = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    large = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                    self.assertEqual(fast["canvas_sizes"][camera], list(large.shape[1::-1]))
                    # Compare in the same coordinate system, allowing JPEG and resampling error.
                    restored = cv2.resize(small, large.shape[1::-1])
                    self.assertLess(np.mean(cv2.absdiff(restored, large)), 12)

    def test_preview_predictions_match_full_resolution(self):
        for view in ("perspective", "bev"):
            with self.subTest(view=view):
                fast = self.player.frame(0, view, preview=True, predictions=True)
                full = self.player.frame(0, view)
                self.assertEqual(fast["predicted_keypoints"], full["predicted_keypoints"])

    def test_preview_verifies_archive(self):
        self.player.pairs[0]["images"]["camera1"]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "checksum changed"):
            self.player.frame(0, "raw", preview=True)

    def test_skip_one_pair_on_a_forward_only_decoder(self):
        path = self.player.cameras["camera1"][0]

        capture = cv2.VideoCapture(str(path))
        self.addCleanup(capture.release)
        reader = VideoReader(path, SimpleNamespace(read=capture.read, grab=capture.grab))
        reader.read(0)
        for index in (2, 3):
            expected = self.player.readers["camera1"].read(index)
            np.testing.assert_array_equal(reader.read(index), expected)

    @unittest.skipUnless(DEFAULT_DATASET.is_file(), "needs the varying focal lengths of the 2 fps clip")
    def test_temporary_zoom_keeps_default_perspective_maps(self):
        self.player.frame(5, "perspective", preview=True)
        self.player.frame(6, "perspective", preview=True)
        # The camera intrinsics at frame 7 return to those used at frame 5.
        with patch.object(playback, "wide_perspective_maps", wraps=playback.wide_perspective_maps) as build:
            self.player.frame(7, "perspective", preview=True)
            build.assert_not_called()
