import cv2
import numpy as np
import pandas as pd

def extract_sift_descriptors(image_path, sift):
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if gray is None:
        raise ValueError(f"Could not read image: {image_path}")

    empty_vector = np.empty((0, 128), dtype=np.float32)

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is None:
        descriptors = empty_vector

    if keypoints is None:
        keypoints = []

    return {
        "keypoints": keypoints,
        "descriptors": descriptors
    }


