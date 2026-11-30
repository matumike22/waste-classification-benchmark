import cv2
import numpy as np
from sklearn.cluster import KMeans


def extract_sift_descriptors(image_path, sift):
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if gray is None:
        raise ValueError(f"Could not read image: {image_path}")

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)

    return {
        "keypoints": keypoints if keypoints is not None else [],
        "descriptors": descriptors,
    }


def create_kMeans_clusters(
    descriptor_pool, cluster_count=50, random_state=42, n_init=10
):
    kmeans = KMeans(
        n_clusters=cluster_count,
        random_state=random_state,
        n_init=n_init,
    )
    kmeans.fit(descriptor_pool)
    return kmeans


def encode_image(image_path, kmeans, *, sift=None):
    if sift is None:
        sift = cv2.SIFT_create()

    descriptors = extract_sift_descriptors(image_path, sift)["descriptors"]

    if len(descriptors) == 0:
        return np.zeros(kmeans.n_clusters, dtype=np.float32)

    word_ids = kmeans.predict(descriptors)
    counts = np.bincount(word_ids, minlength=kmeans.n_clusters)
    return np.sqrt(counts / counts.sum())


def build_features(rows, dataset_dir, kmeans):
    sift = cv2.SIFT_create()
    histograms = []

    for relative_path in rows["image_path"]:
        image_path = dataset_dir / relative_path
        sift_histogram = encode_image(image_path, kmeans, sift=sift)
        colour_histogram = extract_colour_histogram(image_path)
        histograms.append(np.concatenate([sift_histogram, colour_histogram]))

    return np.vstack(histograms), rows["label"].to_numpy()



def extract_colour_histogram(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    counts = cv2.calcHist(
        [hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]
    ).ravel()

    return np.sqrt(counts / counts.sum())