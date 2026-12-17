
import cv2
import numpy as np

from skimage.feature import (
    graycomatrix,
    graycoprops
)

from utils.image_processing import (
    preprocess_image,
    segment_leaf,
    detect_infection,
    calculate_severity
)


def extract_features(image):
    image = preprocess_image(image)

    leaf_mask = segment_leaf(image)

    if cv2.countNonZero(leaf_mask) == 0:
        raise ValueError("No leaf detected.")

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    features = []

    # Color features
    for channel in range(3):
        pixels = hsv[:, :, channel][leaf_mask > 0]

        features.append(np.mean(pixels))
        features.append(np.std(pixels))

        histogram = cv2.calcHist(
            [hsv],
            [channel],
            leaf_mask,
            [16],
            [0, 180 if channel == 0 else 256]
        )

        histogram = cv2.normalize(
            histogram,
            None,
            alpha=1,
            norm_type=cv2.NORM_L1
        ).flatten()

        features.extend(histogram)

    # Texture features
    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    gray[leaf_mask == 0] = 0

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi / 2],
        levels=256,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM"
    ]

    for prop in properties:
        value = graycoprops(glcm, prop)
        features.append(np.mean(value))

    # Disease severity feature
    infection_mask = detect_infection(
        image, leaf_mask
    )

    severity = calculate_severity(
        leaf_mask, infection_mask
    )

    features.append(severity)

    return np.array(features, dtype=np.float32)
