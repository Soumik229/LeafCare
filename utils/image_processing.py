
import cv2
import numpy as np


def preprocess_image(image):
    image = cv2.resize(image, (256, 256))
    image = cv2.GaussianBlur(image, (3, 3), 0)
    return image


def check_image_quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur_score = cv2.Laplacian(
        gray, cv2.CV_64F
    ).var()

    brightness = np.mean(gray)

    warnings = []

    if blur_score < 60:
        warnings.append("Image may be blurry.")

    if brightness < 50:
        warnings.append("Image is too dark.")

    elif brightness > 220:
        warnings.append("Image is too bright.")

    return warnings


def segment_leaf(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower = np.array([5, 30, 20])
    upper = np.array([100, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    leaf_mask = np.zeros_like(mask)

    if contours:
        largest = max(
            contours, key=cv2.contourArea
        )

        cv2.drawContours(
            leaf_mask, [largest], -1, 255, -1
        )

    return leaf_mask


def detect_infection(image, leaf_mask):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Brown regions
    brown_mask = cv2.inRange(
        hsv,
        np.array([0, 40, 20]),
        np.array([25, 255, 200])
    )

    # Yellow regions
    yellow_mask = cv2.inRange(
        hsv,
        np.array([20, 70, 70]),
        np.array([35, 255, 255])
    )

    infection_mask = cv2.bitwise_or(
        brown_mask, yellow_mask
    )

    infection_mask = cv2.bitwise_and(
        infection_mask, leaf_mask
    )

    kernel = np.ones((3, 3), np.uint8)

    infection_mask = cv2.morphologyEx(
        infection_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    return infection_mask


def calculate_severity(leaf_mask, infection_mask):
    total_pixels = cv2.countNonZero(leaf_mask)

    infected_pixels = cv2.countNonZero(
        infection_mask
    )

    if total_pixels == 0:
        raise ValueError("No leaf detected.")

    severity = (
        infected_pixels / total_pixels
    ) * 100

    return round(severity, 2)


def get_severity_level(severity):
    if severity == 0:
        return "No visible affected area"
    elif severity <= 10:
        return "Mild"
    elif severity <= 30:
        return "Moderate"
    elif severity <= 60:
        return "Severe"
    else:
        return "Critical"


def highlight_infection(image, infection_mask):
    result = image.copy()

    red_overlay = np.zeros_like(image)
    red_overlay[:] = (0, 0, 255)

    blended = cv2.addWeighted(
        image, 0.5, red_overlay, 0.5, 0
    )

    result[infection_mask > 0] = (
        blended[infection_mask > 0]
    )

    return result
