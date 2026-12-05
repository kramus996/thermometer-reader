"""Temperature-strip detection compiled from ``final.ipynb``.

Public API
----------
detect_temperature(image, tolerance2=35, error_message=True, gpu=False)
"""

import argparse
import re
import sys

import cv2
import numpy as np


_EASYOCR_READERS = {}


def detect_temperature(image, tolerance2=35, error_message=True, gpu=False):
    """Detect the highest activated temperature on a temperature strip.

    Parameters
    ----------
    image : numpy.ndarray
        Input image in OpenCV BGR format.
    tolerance2 : float, default=35
        Percentage of the observed best-to-worst black/grey score range used
        to decide which sampled points have been activated.
    error_message : bool, default=True
        When true, return ``(temperature, messages)``. When false, return only
        ``temperature``.
    gpu : bool, default=False
        When true, EasyOCR uses GPU acceleration. When false, it uses the CPU.

    Returns
    -------
    float or tuple[float, list[str]]
        The detected temperature. A failed detection returns -1. If ``error_message`` is true, the error/warning list is returned as
        the second tuple item.
    """
    global _EASYOCR_READERS

    unequal_number_warning = (
        "警告：左右读数不一致，尝试更清晰的拍摄，尝试不要将手电光直接对准测纸。"
    )
    number_matching_warning = (
        "警告：无法读取方框对应温度，尝试更标准的角度拍摄，尝试放大对准测纸"
    )
    frame_detection_error = (
        "错误：无法识别测纸黑色方框，尝试更标准的角度拍摄，尝试不要将手电光直接对准测纸"
    )
    ambiguous_activation_warning = "警告：各测温格亮度相同，无法判断哪些已变色。 / No contrast between cells."
    messages = []

    def finish(temperature):
        if error_message:
            return temperature, messages
        return temperature

    if not isinstance(error_message, (bool, np.bool_)):
        raise TypeError("error_message must be True or False.")
    if not isinstance(gpu, (bool, np.bool_)):
        raise TypeError("gpu must be True or False.")
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty NumPy image array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image.")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8.")
    if isinstance(tolerance2, (bool, np.bool_)) or not isinstance(
        tolerance2, (int, float, np.integer, np.floating)
    ):
        raise TypeError("tolerance2 must be a number.")
    if not np.isfinite(tolerance2) or not 0 <= tolerance2 <= 100:
        raise ValueError("tolerance2 must be a finite percentage between 0 and 100.")

    def find_blue_strip(binary_mask):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_mask, connectivity=8
        )
        if count <= 1:
            return None, False
        ranked = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
        largest = ranked[0]
        first = stats[largest]
        if len(ranked) > 1:
            second = stats[ranked[1]]
            # Reject a second similarly sized blue label. The single-strip
            # API must never select a pictured label arbitrarily.
            if (
                second[cv2.CC_STAT_AREA] >= .65 * first[cv2.CC_STAT_AREA]
                and .7 <= second[cv2.CC_STAT_WIDTH] / first[cv2.CC_STAT_WIDTH] <= 1.4
                and .7 <= second[cv2.CC_STAT_HEIGHT] / first[cv2.CC_STAT_HEIGHT] <= 1.4
            ):
                return None, True
        mask = np.zeros_like(binary_mask)
        mask[labels == largest] = 255
        return cv2.findNonZero(mask), False

    def order_points(points):
        points = np.asarray(points, dtype=np.float32)
        # Sort cyclically first; independent min/max sums can reuse a
        # corner when two vertices tie, e.g. for a diamond-shaped crop.
        centered = points - points.mean(axis=0)
        cyclic = points[np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))]
        first = np.lexsort((cyclic[:, 0], cyclic[:, 1], cyclic.sum(axis=1)))[0]
        return np.roll(cyclic, -first, axis=0)

    def perspective_crop(source_image, corners):
        source = order_points(corners)
        top_left, top_right, bottom_right, bottom_left = source
        crop_width = int(max(
            np.linalg.norm(top_right - top_left),
            np.linalg.norm(bottom_right - bottom_left),
        ))
        crop_height = int(max(
            np.linalg.norm(bottom_left - top_left),
            np.linalg.norm(bottom_right - top_right),
        ))
        if crop_width < 2 or crop_height < 2:
            raise ValueError("The detected blue region has invalid dimensions.")
        destination = np.array([
            [0, 0],
            [crop_width - 1, 0],
            [crop_width - 1, crop_height - 1],
            [0, crop_height - 1],
        ], dtype=np.float32)
        crop_transform = cv2.getPerspectiveTransform(source, destination)
        return cv2.warpPerspective(
            source_image, crop_transform, (crop_width, crop_height)
        )

    def increase_contrast_color(source_image):
        lab_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab_image)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced_lightness = clahe.apply(lightness)
        enhanced_lab = cv2.merge((enhanced_lightness, channel_a, channel_b))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    def rotate_image_90(source_image, angle):
        if angle == 0:
            return source_image.copy()
        if angle == 90:
            return cv2.rotate(source_image, cv2.ROTATE_90_CLOCKWISE)
        if angle == 180:
            return cv2.rotate(source_image, cv2.ROTATE_180)
        if angle == 270:
            return cv2.rotate(source_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        raise ValueError("angle must be 0, 90, 180, or 270.")

    def get_easyocr_score(source_image, reader):
        grey_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
        grey_image = cv2.resize(
            grey_image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
        )
        results = reader.readtext(grey_image)
        confidences = [
            confidence
            for _, text, confidence in results
            if text.strip()
        ]
        if not confidences:
            return 0.0
        return float(np.mean(confidences))

    def correct_orientation_with_ocr(source_image, reader):
        best_score = -1.0
        best_angle = 0
        best_image = source_image.copy()
        for angle in (0, 90, 180, 270):
            rotated = rotate_image_90(source_image, angle)
            orientation_score = get_easyocr_score(rotated, reader)
            if orientation_score > best_score:
                best_score = orientation_score
                best_angle = angle
                best_image = rotated
        return best_image, best_angle

    def compute_rectification_homography(corners):
        source = np.asarray(corners, dtype=np.float32)
        top_left, top_right, bottom_right, bottom_left = source
        rectified_width = int(round(max(
            np.linalg.norm(top_right - top_left),
            np.linalg.norm(bottom_right - bottom_left),
        )))
        rectified_height = int(round(max(
            np.linalg.norm(bottom_left - top_left),
            np.linalg.norm(bottom_right - top_right),
        )))
        if rectified_width < 2 or rectified_height < 2 or not cv2.isContourConvex(source):
            raise ValueError("The detected black frame is degenerate.")
        destination = np.array([
            [0, 0],
            [rectified_width - 1, 0],
            [rectified_width - 1, rectified_height - 1],
            [0, rectified_height - 1],
        ], dtype=np.float32)
        homography = cv2.getPerspectiveTransform(source, destination)
        return homography, np.linalg.inv(homography), rectified_width, rectified_height

    def detect_numbers(source_image, reader, homography):
        detected_numbers = []
        for bounding_box, text, confidence in reader.readtext(source_image):
            match = re.fullmatch(
                r"([+-]?\d+(?:\.\d+)?)\s*°?\s*([CFcf])?",
                # OCR can append the adjacent vertical frame as a pipe.
                text.strip().strip("|").strip().replace("−", "-"),
            )
            if match is None:
                continue
            original_box = np.asarray(bounding_box, dtype=np.float32)
            x_min, y_min = original_box.min(axis=0)
            x_max, y_max = original_box.max(axis=0)
            original_position = np.array(
                [(x_min + x_max) / 2.0, (y_min + y_max) / 2.0],
                dtype=np.float32,
            )
            rectified_box = cv2.perspectiveTransform(
                original_box.reshape(-1, 1, 2), homography
            ).reshape(-1, 2)
            rectified_position = cv2.perspectiveTransform(
                original_position.reshape(1, 1, 2), homography
            )[0, 0]
            rectified_x_min, rectified_y_min = rectified_box.min(axis=0)
            rectified_x_max, rectified_y_max = rectified_box.max(axis=0)
            detected_numbers.append({
                "number": float(match.group(1)),
                "unit": (match.group(2) or "").upper(),
                "confidence": float(confidence),
                "x": float(original_position[0]),
                "y": float(original_position[1]),
                "rectified_x": float(rectified_position[0]),
                "rectified_y": float(rectified_position[1]),
                "rectified_x_min": float(rectified_x_min),
                "rectified_x_max": float(rectified_x_max),
                "rectified_y_min": float(rectified_y_min),
                "rectified_y_max": float(rectified_y_max),
            })
        return detected_numbers

    def split_line_into_points(
        source_image,
        top_left,
        top_right,
        bottom_left,
        bottom_right,
        line_width,
        homography,
        inverse_homography,
        number_of_points,
    ):
        if number_of_points <= 0:
            return []
        middle_top = (top_left + top_right) / 2
        middle_bottom = (bottom_left + bottom_right) / 2
        first_point = np.asarray(
            middle_top + [0, line_width / 2], dtype=np.float32
        )
        last_point = np.asarray(
            middle_bottom - [0, line_width / 2], dtype=np.float32
        )
        original_endpoints = np.array(
            [[first_point], [last_point]], dtype=np.float32
        )
        rectified_endpoints = cv2.perspectiveTransform(
            original_endpoints, homography
        )
        first_rectified = rectified_endpoints[0, 0]
        last_rectified = rectified_endpoints[1, 0]
        fractions = (np.arange(number_of_points) + 0.5) / number_of_points
        rectified_points = np.array([
            first_rectified + fraction * (last_rectified - first_rectified)
            for fraction in fractions
        ], dtype=np.float32)
        original_points = cv2.perspectiveTransform(
            rectified_points.reshape(-1, 1, 2), inverse_homography
        ).reshape(-1, 2)
        original_points = np.round(original_points).astype(int)
        lab_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2LAB)
        image_height, image_width = lab_image.shape[:2]
        sampled_points = []
        for rank, ((x, y), (rectified_x, rectified_y)) in enumerate(
            zip(original_points, rectified_points), start=1
        ):
            if not (0 <= x < image_width and 0 <= y < image_height):
                continue
            patch = lab_image[
                max(0, y - 1):min(image_height, y + 2),
                max(0, x - 1):min(image_width, x + 2),
            ]
            if patch.size == 0:
                continue
            lightness, channel_a, channel_b = patch.mean(axis=(0, 1))
            sampled_points.append({
                "rank": rank,
                "x": int(x),
                "y": int(y),
                "rectified_x": float(rectified_x),
                "rectified_y": float(rectified_y),
                "LAB": (
                    float(lightness), float(channel_a), float(channel_b)
                ),
            })
        return sampled_points

    def rank_by_black_grey(sampled_points):
        return sorted(
            (
                {**point, "black_grey_score": point["LAB"][0]}
                for point in sampled_points
            ),
            key=lambda point: point["black_grey_score"],
        )

    def get_similar_black_grey(sampled_points, score_range_percentage):
        ranked_points = rank_by_black_grey(sampled_points)
        if not ranked_points:
            return []
        best_score = ranked_points[0]["black_grey_score"]
        worst_score = ranked_points[-1]["black_grey_score"]
        score_allowance = (
            float(score_range_percentage) / 100.0
        ) * (worst_score - best_score)
        return [
            point for point in ranked_points
            if point["black_grey_score"] <= best_score + score_allowance
        ]

    def match_left_number(sampled_points, detected_numbers):
        matched = []
        for point in sampled_points:
            left_candidates = [
                number for number in detected_numbers
                if number["rectified_x_max"] < point["rectified_x"]
            ]
            if not left_candidates:
                matched.append({**point, "left_number": None})
                continue
            best_number = min(
                left_candidates,
                key=lambda number: abs(
                    number["rectified_y"] - point["rectified_y"]
                ),
            )
            matched.append({
                **point,
                "left_number": best_number["number"],
                "vertical_distance_rectified": abs(
                    best_number["rectified_y"] - point["rectified_y"]
                ),
                "ocr_confidence": best_number["confidence"],
            })
        return matched

    # Locate and crop the blue temperature strip.
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue_lower_bound = np.array([90, 40, 90])
    blue_upper_bound = np.array([110, 255, 255])
    blue_mask = cv2.inRange(hsv_image, blue_lower_bound, blue_upper_bound)
    blue_points, multiple_strips = find_blue_strip(blue_mask)
    if multiple_strips:
        messages.append("More than one blue strip detected. Crop to one strip and try again.")
        return finish(-1)
    if blue_points is None:
        messages.append(frame_detection_error)
        return finish(-1)

    blue_rectangle = cv2.minAreaRect(blue_points)
    blue_corners = cv2.boxPoints(blue_rectangle).astype(np.float32)
    try:
        cropped = perspective_crop(image, blue_corners)
    except ValueError:
        messages.append(frame_detection_error)
        return finish(-1)
    enhanced = increase_contrast_color(cropped)

    gpu_enabled = bool(gpu)
    if gpu_enabled not in _EASYOCR_READERS:
        import easyocr

        _EASYOCR_READERS[gpu_enabled] = easyocr.Reader(
            ["en"], gpu=gpu_enabled
        )
    reader = _EASYOCR_READERS[gpu_enabled]

    corrected, selected_angle = correct_orientation_with_ocr(enhanced, reader)
    corrected = cv2.resize(corrected, (260, 800))
    corrected_for_color = rotate_image_90(cropped, selected_angle)
    corrected_for_color = cv2.resize(corrected_for_color, (260, 800))

    # Find the two long black contours forming the frame.
    grey_image = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 30))
    image_height, image_width = corrected.shape[:2]
    selected_pair = None
    # A high threshold can connect the black frame to activated dark-grey
    # cells. Look for a matched pair of narrow, aligned sides before trying
    # more permissive thresholds for faded or poorly lit borders.
    for threshold in (55, 70, 90, 110, 135):
        black_mask = cv2.inRange(grey_image, 0, threshold)
        vertical_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, vertical_kernel)
        contours, _ = cv2.findContours(
            vertical_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if (
                height >= 0.4 * image_height and 3 <= width <= 35
                and x > 40 and y > 40
                and x + width < image_width - 40 and y + height < image_height - 40
            ):
                candidates.append((x, y, width, height, contour))
        pairs = []
        for lx, ly, lw, lh, left in candidates:
            for rx, ry, rw, rh, right in candidates:
                if not lx + lw < image_width / 2 < rx:
                    continue
                if abs(ly - ry) > .12 * min(lh, rh) or abs(ly + lh - ry - rh) > .12 * min(lh, rh):
                    continue
                pairs.append((min(lh, rh), left, right, min(lw, rw)))
        if pairs:
            selected_pair = max(pairs, key=lambda pair: pair[0])
            break
    if selected_pair is None:
        messages.append(frame_detection_error)
        return finish(-1)
    _, left_contour, right_contour, line_width = selected_pair

    left_points = left_contour.reshape(-1, 2)
    left_sums = left_points[:, 0] + left_points[:, 1]
    left_differences = left_points[:, 1] - left_points[:, 0]
    top_left = left_points[np.argmin(left_sums)]
    bottom_left = left_points[np.argmax(left_differences)]

    right_points = right_contour.reshape(-1, 2)
    right_sums = right_points[:, 0] + right_points[:, 1]
    right_differences = right_points[:, 1] - right_points[:, 0]
    top_right = right_points[np.argmin(right_differences)]
    bottom_right = right_points[np.argmax(right_sums)]

    frame_corners = np.array(
        [top_left, top_right, bottom_right, bottom_left], dtype=np.float32
    )
    try:
        homography, inverse_homography, rectified_width, rectified_height = (
            compute_rectification_homography(frame_corners)
        )
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        messages.append(frame_detection_error)
        return finish(-1)

    detected_numbers = detect_numbers(corrected, reader, homography)
    center = (rectified_width - 1) / 2
    left_numbers = [
        number for number in detected_numbers
        if number["rectified_x_max"] < center
        and number["unit"] != "F"
        and 0 <= number["rectified_y"] < rectified_height
    ]
    right_numbers = [
        number for number in detected_numbers
        if number["rectified_x_min"] > center
        and 0 <= number["rectified_y"] < rectified_height
    ]
    if len(left_numbers) != len(right_numbers):
        messages.append(unequal_number_warning)
        return finish(-1)

    number_of_points = len(left_numbers)
    point_data = split_line_into_points(
        corrected_for_color,
        top_left,
        top_right,
        bottom_left,
        bottom_right,
        line_width,
        homography,
        inverse_homography,
        number_of_points,
    )
    if not point_data or len(point_data) != number_of_points:
        if number_matching_warning not in messages:
            messages.append(number_matching_warning)
        return finish(-1)

    # Match every point first so duplicate/missing readings can be detected.
    all_matched_points = match_left_number(point_data, left_numbers)
    readings = [point["left_number"] for point in all_matched_points]
    valid_readings = [reading for reading in readings if reading is not None]
    if (
        len(valid_readings) != len(point_data)
        or len(set(valid_readings)) != len(point_data)
        or any(
            point.get("vertical_distance_rectified", float("inf"))
            > rectified_height / (2 * number_of_points)
            for point in all_matched_points
        )
    ):
        messages.append(number_matching_warning)
        return finish(-1)

    lightness = [point["LAB"][0] for point in point_data]
    if max(lightness) == min(lightness):
        messages.append(ambiguous_activation_warning)
        return finish(-1)

    similar_points = get_similar_black_grey(point_data, tolerance2)
    similar_ranks = {point["rank"] for point in similar_points}
    temperature_candidates = [
        float(point["left_number"])
        for point in all_matched_points
        if point["rank"] in similar_ranks and point["left_number"] is not None
    ]
    if not temperature_candidates:
        if number_matching_warning not in messages:
            messages.append(number_matching_warning)
        return finish(-1)

    return finish(max(temperature_candidates))


__all__ = ["detect_temperature"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read Celsius from thermometer paper.")
    parser.add_argument("image", help="Path to a photo of the entire strip")
    parser.add_argument("--tolerance", type=float, default=35,
                        help="Activation threshold as a percentage (default: 35)")
    args = parser.parse_args(argv)
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"cannot open image: {args.image}")
    try:
        temperature, messages = detect_temperature(image, tolerance2=args.tolerance)
    except (ValueError, TypeError, RuntimeError, OSError, ImportError, cv2.error) as exc:
        print(f"Could not read the strip: {exc}", file=sys.stderr)
        return 1
    for message in messages:
        print(message, file=sys.stderr)
    if temperature == -1 and messages:
        return 1
    print(f"{temperature:g} °C")
    return 0


if __name__ == "__main__":
    sys.exit(main())
