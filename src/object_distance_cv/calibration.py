import cv2 as cv
import numpy as np
import draccus
from dataclasses import dataclass
from pathlib import Path

import os

@dataclass
class Config:
    chessboard_square_size: float = 0.0195
    pattern_width: int = 9
    pattern_height: int = 6
    img_dir: str = "assets\\calibration_images"
    out_dir: str = "assets\\camera_params"

def create_object_points_template(
    square_size: float,
    pattern_size: tuple[int, int],
) -> np.ndarray:
    """
    Create a template of 3D object points for a chessboard pattern.

    Parameters
    ----------
    `square_size`: float
        The real-world size of a single chessboard square in the same units used for calibration.
    `pattern_size`: tuple[int, int]
        The number of inner corners along the width and height of the chessboard.

    Returns
    ----------
    object_points_template: np.ndarray
        The NumPy array containing 3D object points for the chessboard pattern.
    """
    cols, rows = pattern_size

    object_points_template = np.zeros(
        (rows * cols, 3),
        dtype=np.float32,
    )

    object_points_template[:, :2] = np.mgrid[
        0:cols,
        0:rows,
    ].T.reshape(-1, 2)

    object_points_template *= square_size

    return object_points_template

def get_calibration_image_paths(
    img_dir: str,
) -> list[str]:
    """
    Get paths to original calibration images.

    Parameters
    ----------
    `img_dir`: str
        The path to the directory containing calibration images.

    Returns
    ----------
    calibration_images: list[str]
        The list of paths to original calibration images.
    """
    img_path = Path(img_dir)

    calibration_images = [
        str(image_path)
        for image_path in img_path.glob("calibration_*.png")
        if not image_path.stem.startswith("calibration_marked_")
    ]

    return calibration_images

def detect_chessboard_corners(
    gray: np.ndarray,
    pattern_size: tuple[int, int],
) -> np.ndarray:
    """
    Detect and refine chessboard corners in a grayscale image.

    Parameters
    ----------
    `gray`: np.ndarray
        The grayscale image containing a chessboard calibration pattern.
    `pattern_size`: tuple[int, int]
        The number of inner corners along the width and height of the chessboard.

    Returns
    ----------
    corners: np.ndarray
        The refined chessboard corner coordinates.
    """
    criteria = (
        cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    found, corners = cv.findChessboardCorners(
        gray,
        pattern_size,
        cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE,
    )

    if not found:
        raise ValueError("Error: Chessboard not found.")

    corners = cv.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        criteria,
    )

    return corners

def collect_calibration_points(
    calibration_images: list[str],
    object_points_template: np.ndarray,
    pattern_size: tuple[int, int],
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int]]:
    """
    Collect object and image points from calibration images.

    Parameters
    ----------
    `calibration_images`: list[str]
        The list of paths to calibration images.
    `object_points_template`: np.ndarray
        The NumPy array containing 3D object points for the chessboard pattern.
    `pattern_size`: tuple[int, int]
        The number of inner corners along the width and height of the chessboard.

    Returns
    ----------
    object_points: list[np.ndarray]
        The list of NumPy arrays containing 3D object points for each calibration image.
    image_points: list[np.ndarray]
        The list of NumPy arrays containing detected 2D image points for each calibration image.
    image_size: tuple[int, int]
        The width and height of calibration images in pixels.
    """
    object_points = []
    image_points = []

    image_size = None

    for image_path in calibration_images:
        image = cv.imread(image_path)

        if image is None:
            print(f"Error: Could not read: {image_path}.")
            continue

        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        current_size = gray.shape[::-1]

        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise ValueError("Error: All calibration images must have the same size.")

        corners = detect_chessboard_corners(
            gray,
            pattern_size,
        )

        object_points.append(object_points_template.copy())
        image_points.append(corners)

    if not object_points:
        raise ValueError("Error: No valid calibration images were found.")

    return object_points, image_points, image_size

def calibrate_camera(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
) -> tuple[float, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Calibrate a camera using chessboard object and image points.

    Parameters
    ----------
    `object_points`: list[np.ndarray]
        The list of NumPy arrays containing 3D object points for each calibration image.
    `image_points`: list[np.ndarray]
        The list of NumPy arrays containing detected 2D image points for each calibration image.
    `image_size`: tuple[int, int]
        The width and height of calibration images in pixels.

    Returns
    ----------
    rms: float
        The RMS reprojection error in pixels.
    camera_matrix: np.ndarray
        The 3x3 camera intrinsic matrix.
    dist_coeffs: np.ndarray
        The camera distortion coefficients.
    rvecs: list[np.ndarray]
        The list of rotation vectors for each calibration image.
    tvecs: list[np.ndarray]
        The list of translation vectors for each calibration image.
    """
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )

    return rms, camera_matrix, dist_coeffs, rvecs, tvecs

def save_camera_params(
    out_dir: str,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rms: float,
    image_size: tuple[int, int],
) -> None:
    """
    Save calibrated camera parameters to an NPZ file.

    Parameters
    ----------
    `out_dir`: str
        The path to the directory where camera parameters will be saved.
    `camera_matrix`: np.ndarray
        The 3x3 camera intrinsic matrix.
    `dist_coeffs`: np.ndarray
        The camera distortion coefficients.
    `rms`: float
        The RMS reprojection error in pixels.
    `image_size`: tuple[int, int]
        The width and height of calibration images in pixels.

    Returns
    ----------
    None
    """
    os.makedirs(out_dir, exist_ok=True)

    filename = os.path.join(out_dir, "camera_params.npz")

    np.savez(
        filename,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rms=rms,
        width=image_size[0],
        height=image_size[1],
    )

    print(f"Saved camera params: {filename}")

@draccus.wrap()
def main(config: Config) -> None:
    pattern_size = (config.pattern_width, config.pattern_height)

    object_points_template = create_object_points_template(
        square_size=config.chessboard_square_size,
        pattern_size=pattern_size,
    )

    calibration_images = get_calibration_image_paths(
        img_dir=config.img_dir,
    )

    object_points, image_points, image_size = collect_calibration_points(
        calibration_images=calibration_images,
        object_points_template=object_points_template,
        pattern_size=pattern_size,
    )

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera(
        object_points=object_points,
        image_points=image_points,
        image_size=image_size,
    )

    print(f"RMS reprojection error: {rms:.5f} px.")
    print(f"Camera matrix\n{camera_matrix}")
    print(f"Distortion coefficients:\n{dist_coeffs}")

    save_camera_params(
        out_dir=config.out_dir,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rms=rms,
        image_size=image_size,
    )

if __name__ == "__main__":
    main()