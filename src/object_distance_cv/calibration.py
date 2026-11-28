import cv2 as cv
import numpy as np
from pathlib import Path
import os

CHESSBOARD_SQUARE_SIZE = 0.0195 # On my tablet the size of a single square in the chessboard image is 19.5 mm
PATTERN_SIZE = (9, 6)
IMG_DIR = Path("assets\\calibration_images")

cols, rows = PATTERN_SIZE

# We first define a template of our object points using the real CHESSBOARD_SQUARE_SIZE
# I measured it using a simple ruler, so there might be a small error in the measurments
object_points_template = np.zeros(
    (rows * cols, 3),
    dtype=np.float32,
)
object_points_template[:, :2] = np.mgrid[
    0: cols,
    0: rows,
].T.reshape(-1, 2)
object_points_template *= CHESSBOARD_SQUARE_SIZE

object_points = []
image_points = []

criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

calibration_images = [
    str(p) for p in IMG_DIR.glob("calibration_*.png")
    if not p.stem.startswith("calibration_marked_")
]

image_size = None
for image_path in calibration_images:
    image = cv.imread(image_path)

    if image is None:
        print(f"Error: Could not read: {image_path}.")
        continue

    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    cur_size = gray.shape[::-1]

    if image_size is None:
        image_size = cur_size
    elif cur_size != image_size:
        raise ValueError("Error: All calibration images must have the same size.")

    found, corners = cv.findChessboardCorners(
        gray,
        PATTERN_SIZE,
        cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        print(f"Error: Chessboard not found: {image_path}.")

    corners = cv.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        criteria,
    )

    object_points.append(object_points_template.copy())
    image_points.append(corners)

rms, camera_matrix, dist_coeffs, rvecs, tvecs = (
    cv.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
)
print(f"RMS reprojection error: {rms:.5f} px.")
print(f"Camera matrix\n{camera_matrix}")
print(f"Distortion coefficients:\n{dist_coeffs}")

out_dir = "assets\\camera_params"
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