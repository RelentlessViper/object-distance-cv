import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

import os

def generate_markers(
    dict_name: str = "DICT_4X4_250",
    start_id: int = 0,
    n: int = 10,
    marker_size: int = 200,
    border_size: int = 50,
) -> np.ndarray:
    """
    Simple function to generate `n` markers with specified size.
    """
    dictionary = cv.aruco.getPredefinedDictionary(
        getattr(cv.aruco, dict_name)
    )

    canvas = np.full(
        (n, marker_size + 2 * border_size, marker_size + 2 * border_size),
        255,
        dtype=np.uint8,
    )

    for i in range(start_id, start_id + n):
        marker_img = cv.aruco.generateImageMarker(
            dictionary,
            i,
            marker_size,
        )
        canvas[i, border_size: border_size + marker_size, border_size: border_size + marker_size] = marker_img

    return canvas

def save_markers(markers: np.ndarray, out_dir: str = "aruco_markers") -> None:
    os.makedirs(out_dir, exist_ok=True)
    for i, marker in enumerate(markers):
        filename = os.path.join(out_dir, f"marker_{i}.png")
        cv.imwrite(filename, marker)

if __name__ == "__main__":
    markers = generate_markers(n=20)
    save_markers(markers)