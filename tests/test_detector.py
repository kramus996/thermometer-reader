import unittest
from unittest.mock import patch

import cv2
import numpy as np

import detect_temperature as detector


def strip(*, flat=False):
    image = np.full((840, 300, 3), 255, np.uint8)
    blue = tuple(int(x) for x in cv2.cvtColor(
        np.uint8([[[100, 245, 230]]]), cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(image, (20, 20), (280, 820), blue, 7)
    cv2.rectangle(image, (92, 110), (107, 730), (0, 0, 0), -1)
    cv2.rectangle(image, (193, 110), (208, 730), (0, 0, 0), -1)
    if not flat:
        image[125:515, 123:177] = 20
        image[515:720, 123:177] = 185
    return image


class Reader:
    def __init__(self, missing=False, frame_artifact=False):
        self.missing = missing
        self.frame_artifact = frame_artifact

    def readtext(self, image):
        if image.ndim == 2:
            return []
        boxes = []
        for i, (y, number) in enumerate(zip((198, 350, 501, 653), (30, 40, 50, 60))):
            for x, label in ((33, f'{number}°C'), (208, f'{number * 9 / 5 + 32:g}°F')):
                if self.missing and i == 1 and x == 33:
                    continue
                if self.frame_artifact and i == 2 and x == 33:
                    label = f"{number}|"
                boxes.append(([[x, y-10], [x+25, y-10], [x+25, y+10], [x, y+10]], label, .99))
        return boxes


class DetectorTests(unittest.TestCase):
    def test_no_blue(self):
        with patch.dict(detector._EASYOCR_READERS, {}, clear=True):
            self.assertEqual(detector.detect_temperature(np.zeros((64,64,3), np.uint8), error_message=False), -1)

    def test_degenerate_blue_region(self):
        image = np.zeros((64,64,3), np.uint8)
        image[1, 1] = strip()[20,30]
        self.assertEqual(detector.detect_temperature(image, error_message=False), -1)

    def test_invalid_input_dtype(self):
        with self.assertRaisesRegex(ValueError, 'uint8'):
            detector.detect_temperature(strip().astype(np.float32))

    def test_tolerance_has_an_upper_bound(self):
        with self.assertRaises(ValueError):
            detector.detect_temperature(np.zeros((64,64,3), np.uint8), 101)

    def test_missing_left_label_does_not_reassign_cell_grid(self):
        with patch.dict(detector._EASYOCR_READERS, {False: Reader(missing=True)}):
            reading, warnings = detector.detect_temperature(strip())
        self.assertEqual(reading, -1)
        self.assertTrue(warnings)

    def test_no_contrast_is_not_highest_temperature(self):
        with patch.dict(detector._EASYOCR_READERS, {False: Reader()}):
            reading, warnings = detector.detect_temperature(strip(flat=True))
        self.assertEqual(reading, -1)
        self.assertTrue(warnings)

    def test_two_strips_are_not_silently_reduced_to_one(self):
        with patch.dict(detector._EASYOCR_READERS, {False: Reader()}):
            reading, warnings = detector.detect_temperature(np.hstack([strip(), strip()]))
        self.assertEqual(reading, -1)
        self.assertTrue(any("More than one" in w for w in warnings))

    def test_pale_blue_strip_with_thin_black_frame(self):
        img = strip()
        border = np.uint8([[[100, 45, 230]]])
        bgr = tuple(int(x) for x in cv2.cvtColor(border, cv2.COLOR_HSV2BGR)[0,0])
        cv2.rectangle(img, (20, 20), (280, 820), bgr, 8)
        for x in (92, 201):
            img[110:731, x:x+16] = 255
            img[110:731, x:x+6] = 25
        with patch.dict(detector._EASYOCR_READERS, {False: Reader()}):
            self.assertEqual(detector.detect_temperature(img, error_message=False), 50)

    def test_vertical_frame_artifact_does_not_hide_a_label(self):
        with patch.dict(detector._EASYOCR_READERS, {False: Reader(frame_artifact=True)}):
            self.assertEqual(detector.detect_temperature(strip(), error_message=False), 50)

    def test_highest_dark_cell_returns_celsius(self):
        with patch.dict(detector._EASYOCR_READERS, {False: Reader()}):
            reading, warnings = detector.detect_temperature(strip())
        self.assertEqual(reading, 50)
        self.assertEqual(warnings, [])


if __name__ == '__main__':
    unittest.main()
