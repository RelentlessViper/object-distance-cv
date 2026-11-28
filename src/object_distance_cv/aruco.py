import cv2 as cv
import numpy as np
import draccus
from dataclasses import dataclass

import os

@dataclass
class Config:
    dict_name: str = "DICT_4X4_250"
    start_id: int = 0
    n: int = 10
    marker_size: int = 200
    border_size: int = 50

    output_dir: str = "assets\\aruco_markers"

def generate_markers(
    dict_name: str = "DICT_4X4_250",
    start_id: int = 0,
    n: int = 10,
    marker_size: int = 200,
    border_size: int = 50,
) -> np.ndarray:
    """
    Function to generate `n` markers with specified size.

    Parameters
    ----------
    `dict_name`: str
        ArUco dictionary name. Available dictionaries can be found [here](https://www.arucogrid.com/guides/choosing-an-aruco-dictionary/).
    `start_id`: int
        Starting ID of a ArUco marker from a chosen dictionary.
    `n`: int
        The amount of markers to generate.
    `marker_size`: int
        The size of ArUco marker in pixels.
    `border_size`: int
        The size of white border in pixels.
    
    Returns
    ----------
    canvas: np.ndarray
        The NumPy array containing images of generated ArUco markers.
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

def save_markers(markers: np.ndarray, out_dir: str = "assets\\aruco_markers") -> None:
    """
    Simple function to save generated ArUco markers as PNG images.

    Parameters
    ----------
    `markers`: np.ndarray
        The NumPy array containing images of generated ArUco markers.
    `out_dir`: str
        The path to the directory where generated ArUco markers will be saved.

    Returns
    ----------
    None
    """
    os.makedirs(out_dir, exist_ok=True)
    for i, marker in enumerate(markers):
        filename = os.path.join(out_dir, f"marker_{i}.png")
        cv.imwrite(filename, marker)

@draccus.wrap()
def main(config: Config) -> None:
    markers = generate_markers(
        dict_name=config.dict_name,
        start_id=config.start_id,
        n=config.n,
        marker_size=config.marker_size,
        border_size=config.border_size,
    )

    save_markers(markers, config.output_dir)

if __name__ == "__main__":
    markers = generate_markers(n=20)
    save_markers(markers)