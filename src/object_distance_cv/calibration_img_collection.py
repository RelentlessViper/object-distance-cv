import cv2 as cv
import numpy as np
import draccus
from dataclasses import dataclass

import os

@dataclass
class Config:
    camera_index: int = 0
    width: int = 1920
    height: int = 720

    # We are using a usual 9x6 chessboard calibration pattern https://docs.opencv.org/3.4.20/pattern.png
    pattern_width: int = 9
    pattern_height: int = 6
    out_dir: str = "assets\\calibration_images"

def set_resolution(
    cap: cv.VideoCapture,
    width: int,
    height: int,
) -> None:
    """
    Set the resolution of a camera capture.

    Parameters
    ----------
    `cap`: cv.VideoCapture
        The OpenCV video capture object.
    `width`: int
        The desired frame width in pixels.
    `height`: int
        The desired frame height in pixels.

    Returns
    ----------
    None
    """
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

def find_chessboard_corners(
    gray_frame: np.ndarray,
    pattern_size: tuple[int, int],
) -> tuple[bool, np.ndarray | None]:
    """
    Detect and refine chessboard corners in a grayscale frame.

    Parameters
    ----------
    `gray_frame`: np.ndarray
        The grayscale image containing a chessboard calibration pattern.
    `pattern_size`: tuple[int, int]
        The number of inner corners along the width and height of the chessboard.

    Returns
    ----------
    found: bool
        Whether chessboard corners were detected in the frame.
    corners: np.ndarray | None
        The refined corner coordinates, or `None` if no corners were found.
    """
    found, corners = cv.findChessboardCorners(
        gray_frame,
        pattern_size,
        cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE,
    )

    if not found:
        return False, None

    criteria = (
        cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    corners = cv.cornerSubPix(
        gray_frame,
        corners,
        (11, 11),
        (-1, -1),
        criteria,
    )

    return True, corners

def draw_chessboard_corners(
    frame: np.ndarray,
    corners: np.ndarray,
    pattern_size: tuple[int, int],
) -> np.ndarray:
    """
    Draw detected chessboard corners on a copy of the frame.

    Parameters
    ----------
    `frame`: np.ndarray
        The original color image containing a chessboard calibration pattern.
    `corners`: np.ndarray
        The detected and refined chessboard corner coordinates.
    `pattern_size`: tuple[int, int]
        The number of inner corners along the width and height of the chessboard.

    Returns
    ----------
    display: np.ndarray
        The copy of the input frame with drawn chessboard corners.
    """
    display = frame.copy()

    cv.drawChessboardCorners(
        display,
        pattern_size,
        corners,
        True,
    )

    return display

def save_calibration_image(
    frame: np.ndarray,
    display: np.ndarray,
    out_dir: str,
    image_count: int,
) -> None:
    """
    Save the original and marked calibration images.

    Parameters
    ----------
    `frame`: np.ndarray
        The original color image captured from the camera.
    `display`: np.ndarray
        The image with drawn chessboard corners.
    `out_dir`: str
        The path to the directory where calibration images will be saved.
    `image_count`: int
        The current index used in the saved image filenames.

    Returns
    ----------
    None
    """
    filename = os.path.join(out_dir, f"calibration_{image_count}.png")
    cv.imwrite(filename, frame)
    print(f"Saved original: {filename}")

    filename = os.path.join(out_dir, f"calibration_marked_{image_count}.png")
    cv.imwrite(filename, display)
    print(f"Saved marked: {filename}")

def draw_instructions(
    display: np.ndarray,
    image_count: int,
) -> None:
    """
    Draw user instructions on the display frame.

    Parameters
    ----------
    `display`: np.ndarray
        The image displayed in the OpenCV window.
    `image_count`: int
        The number of calibration images saved so far.

    Returns
    ----------
    None
    """
    height = display.shape[0]

    cv.putText(
        display,
        f"Number of saved images: {image_count}",
        (10, height - 40),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv.putText(
        display,
        "Press 'S' to save, 'Q' to quit",
        (10, height - 15),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv.LINE_AA,
    )

def run_calibration_capture(
    camera_index: int,
    width: int,
    height: int,
    pattern_size: tuple[int, int],
    out_dir: str,
) -> None:
    """
    Capture and save chessboard calibration images from a camera.

    Parameters
    ----------
    `camera_index`: int
        The index of the camera to use.
    `width`: int
        The desired camera frame width in pixels.
    `height`: int
        The desired camera frame height in pixels.
    `pattern_size`: tuple[int, int]
        The number of inner corners along the width and height of the chessboard.
    `out_dir`: str
        The path to the directory where calibration images will be saved.

    Returns
    ----------
    None
    """
    os.makedirs(out_dir, exist_ok=True)

    cap = cv.VideoCapture(camera_index)
    set_resolution(cap, width, height)

    image_count = 0

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Error: Could not capture a frame.")
            continue

        # cornerSubPix requires image in the grayscale
        gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        found, corners = find_chessboard_corners(
            gray_frame,
            pattern_size,
        )

        display = frame.copy()

        if found:
            display = draw_chessboard_corners(
                frame,
                corners,
                pattern_size,
            )

        draw_instructions(display, image_count)

        cv.imshow("Camera Calibration", display)

        key = cv.waitKey(1) & 0xFF

        if key == ord("s") and found:
            save_calibration_image(
                frame,
                display,
                out_dir,
                image_count,
            )

            image_count += 1
        elif key == ord("q"):
            break

    cap.release()
    cv.destroyAllWindows()

@draccus.wrap()
def main(config: Config) -> None:
    pattern_size = (config.pattern_width, config.pattern_height)

    run_calibration_capture(
        camera_index=config.camera_index,
        width=config.width,
        height=config.height,
        pattern_size=pattern_size,
        out_dir=config.out_dir,
    )

if __name__ == "__main__":
    main()