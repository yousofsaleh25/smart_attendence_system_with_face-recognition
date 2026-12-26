"""Tests for the detector and crops, using a public portrait and drawn images, never a student photo.

The portrait is NASA's public-domain photo of Eileen Collins, from scikit-image:
    <ATTENDANCE_WORK>/testdata/astronaut.png
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.faces import aligned_crop, build_detector, detect, make_crops, similarity_transform, square_crop
from attendance.photos import ROOT, WORK

SETTINGS = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))
TEMPLATE = np.array(SETTINGS["crops"]["lvface_112"]["template"])


class CropTest(unittest.TestCase):
    def test_template_is_the_one_in_lvface(self):
        source = (WORK / "repos/LVFace/onnx_ijbc.py").read_text("utf-8")
        start = source.index("[30.2946")
        numbers = source[start : source.index(", dtype", start)].replace("[", "").replace("]", "").split(",")
        expected = np.array([float(n) for n in numbers]).reshape(5, 2) + [8.0, 0.0]
        np.testing.assert_allclose(TEMPLATE, expected, atol=1e-6)

    def test_similarity_transform_recovers_a_known_transform(self):
        angle, scale, shift = 0.4, 3.7, np.array([120.0, -35.0])
        rotation = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        expected = np.column_stack([rotation, shift])
        np.testing.assert_allclose(similarity_transform(TEMPLATE, TEMPLATE @ rotation.T + shift), expected, atol=1e-9)

    def test_square_crop_pads_and_keeps_the_centre(self):
        image = np.full((100, 100, 3), 200, np.uint8)
        crop = square_crop(image, [-20, 0, 20, 40], 1.0, 40)
        self.assertTrue((crop[:, :20] == 0).all() and (crop[:, 20:] == 200).all())
        image = np.zeros((400, 600, 3), np.uint8)
        image[195:206, 295:306] = 255
        crop = square_crop(image, [250, 180, 350, 220], 1.3, 224)
        rows, columns = np.nonzero(crop[..., 0] > 128)
        self.assertAlmostEqual(rows.mean(), 112, delta=2)
        self.assertAlmostEqual(columns.mean(), 112, delta=2)
        self.assertAlmostEqual(np.ptp(rows), np.ptp(columns), delta=1)  # The shape is not stretched.


class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = build_detector(SETTINGS["detector"])
        cls.image = cv2.cvtColor(cv2.imread(str(WORK / "testdata/astronaut.png")), cv2.COLOR_BGR2RGB)

    def test_finds_the_face_with_landmarks_in_the_expected_order(self):
        face = detect(self.detector, self.image)[0]
        left_eye, right_eye, nose, left_mouth, right_mouth = face["landmarks"]
        self.assertTrue(150 < face["box"][0] < face["box"][2] < 300 and 20 < face["box"][1] < face["box"][3] < 230)
        self.assertGreater(face["score"], 0.99)
        self.assertLess(left_eye[0], right_eye[0])
        self.assertLess(left_mouth[0], right_mouth[0])
        self.assertTrue(max(left_eye[1], right_eye[1]) < nose[1] < min(left_mouth[1], right_mouth[1]))

    def test_aligned_landmarks_land_on_the_template(self):
        face = detect(self.detector, self.image)[0]
        matrix = similarity_transform(face["landmarks"], TEMPLATE)
        moved = face["landmarks"] @ matrix[:, :2].T + matrix[:, 2]
        self.assertLess(np.linalg.norm(moved - TEMPLATE, axis=1).mean(), 5)

    def test_same_result_twice_and_correct_crop_sizes(self):
        first, second = (detect(self.detector, self.image)[0] for _ in range(2))
        np.testing.assert_array_equal(first["box"], second["box"])
        crops = make_crops(self.image, first, SETTINGS["crops"])
        self.assertEqual({k: v.shape for k, v in crops.items()},
                         {"vggface2_224": (224, 224, 3), "lvface_112": (112, 112, 3)})

    def test_largest_face_comes_first(self):
        small = cv2.resize(self.image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        canvas = np.zeros((512, 800, 3), np.uint8)
        canvas[:256, :256], canvas[:, 288:] = small, self.image
        faces = detect(self.detector, canvas)
        self.assertGreaterEqual(len(faces), 2)
        self.assertGreater(faces[0]["box"][0], 288)

    def test_no_face_gives_an_empty_list(self):
        self.assertEqual(detect(self.detector, np.full((300, 300, 3), 127, np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
