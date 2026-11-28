import cv2 as cv
import numpy as np
import time
import draccus
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    camera_index: int = 0
    width: int = 1920
    height: int = 720
    dict_name: str = "DICT_4X4_250"
    aruco_marker_square_size: float = 0.095
    camera_params_path: str = "assets\\camera_params\\camera_params.npz"
    recording_path: str = "assets\\recordings"
    recording_fps: float = 30.0
    update_interval: float = 0.5

def draw_overlay(
    frame: np.ndarray,
    fps: float,
) -> np.ndarray:
    """
    Draw frame information and user instructions on the frame.

    Parameters
    ----------
    `frame`: np.ndarray
        The image displayed in the OpenCV window.
    `fps`: float
        The frames per second displayed on the frame.

    Returns
    ----------
    frame: np.ndarray
        The input frame with drawn overlay information.
    """
    height, width = frame.shape[:2]
    text = f"{width}x{height} | FPS: {fps:.1f}"

    # Draw a black outline first so text is readable on bright backgrounds
    cv.putText(
        frame,
        text,
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
        cv.LINE_AA,
    )

    # Draw bright green text on top
    cv.putText(
        frame,
        text,
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv.LINE_AA,
    )

    # Hint for the user
    cv.putText(
        frame,
        "R: Start/Stop Recording | Q: Quit",
        (10, height - 15),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv.LINE_AA,
    )

    return frame

def draw_aruco_bbox(
    frame: np.ndarray,
    corners: list[np.ndarray],
    marker_ids: np.ndarray,
) -> np.ndarray:
    """
    Draw bounding boxes and IDs around detected ArUco markers.

    Parameters
    ----------
    `frame`: np.ndarray
        The image containing detected ArUco markers.
    `corners`: list[np.ndarray]
        The list of NumPy arrays containing corner coordinates of detected ArUco markers.
    `marker_ids`: np.ndarray
        The NumPy array containing IDs of detected ArUco markers.

    Returns
    ----------
    frame: np.ndarray
        The input frame with drawn ArUco marker bounding boxes and IDs.
    """
    for corner, marker_id in zip(corners, marker_ids):
        cv.polylines(
            frame,
            [corner.astype(np.int32)],
            True,
            (0, 255, 0),
            4,
            cv.LINE_AA,
        )

        corner = corner.reshape(4, 2).astype(int)
        t_right, t_left, b_right, b_left = corner

        cv.putText(
            frame,
            f"ID: {marker_id}",
            t_right,
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 255),
            2,
            cv.LINE_AA,
        )

    return frame

def draw_marker_pos(
    frame: np.ndarray,
    corner: np.ndarray,
    x: float,
    y: float,
    distance: float,
) -> np.ndarray:
    """
    Draw the estimated marker position inside its bounding box.

    Parameters
    ----------
    `frame`: np.ndarray
        The image containing a detected ArUco marker.
    `corner`: np.ndarray
        The NumPy array containing corner coordinates of the detected ArUco marker.
    `x`: float
        The estimated X coordinate of the ArUco marker in meters.
    `y`: float
        The estimated Y coordinate of the ArUco marker in meters.
    `distance`: float
        The estimated distance to the ArUco marker in meters.

    Returns
    ----------
    frame: np.ndarray
        The input frame with drawn marker position information.
    """
    points = corner.reshape(4, 2).astype(int)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)

    lines = [
        f"D: {distance:.4f} m",
        f"X: {x:+.4f} m",
        f"Y: {y:+.4f} m",
    ]

    font = cv.FONT_HERSHEY_SIMPLEX
    font_scale = 0.38
    thickness = 1
    padding = 3

    while font_scale >= 0.15:
        sizes = [
            cv.getTextSize(line, font, font_scale, thickness)
            for line in lines
        ]

        text_width = max(size[0][0] for size in sizes)
        line_height = max(size[0][1] + size[1] + 2 for size in sizes)

        panel_width = text_width + 2 * padding
        panel_height = len(lines) * line_height + 2 * padding

        available_width = x_max - x_min - 6
        available_height = y_max - y_min - 6

        if panel_width <= available_width and panel_height <= available_height:
            break

        font_scale *= 0.85

    if font_scale < 0.15:
        return frame

    panel_x = x_min + 3
    panel_y = y_max - panel_height - 3

    cv.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (0, 0, 0),
        -1,
    )

    for i, line in enumerate(lines):
        text_height = sizes[i][0][1]
        text_y = panel_y + padding + (i + 1) * line_height

        cv.putText(
            frame,
            line,
            (panel_x + padding, text_y - (line_height - text_height) + 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv.LINE_AA,
        )

    return frame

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

def load_camera_params(
    camera_params_path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load calibrated camera parameters from an NPZ file.

    Parameters
    ----------
    `camera_params_path`: str
        The path to the NPZ file containing calibrated camera parameters.

    Returns
    ----------
    camera_matrix: np.ndarray
        The 3x3 camera intrinsic matrix.
    dist_coeffs: np.ndarray
        The camera distortion coefficients.
    """
    calibration = np.load(camera_params_path)

    camera_matrix = calibration["camera_matrix"]
    dist_coeffs = calibration["dist_coeffs"]

    return camera_matrix, dist_coeffs

def create_marker_object_points(
    aruco_marker_square_size: float,
) -> np.ndarray:
    """
    Create 3D object points for a square ArUco marker.

    Parameters
    ----------
    `aruco_marker_square_size`: float
        The real-world side length of the ArUco marker in meters.

    Returns
    ----------
    object_points: np.ndarray
        The NumPy array containing 3D object points for the ArUco marker.
    """
    half_len = aruco_marker_square_size / 2

    object_points = np.array(
        [
            [-half_len, half_len, 0],
            [half_len, half_len, 0],
            [half_len, -half_len, 0],
            [-half_len, -half_len, 0],
        ],
        dtype=np.float32,
    )

    return object_points

def create_aruco_detector(
    dict_name: str,
) -> cv.aruco.ArucoDetector:
    """
    Create an ArUco detector for a chosen dictionary.

    Parameters
    ----------
    `dict_name`: str
        ArUco dictionary name. Available dictionaries can be found [here](https://www.arucogrid.com/guides/choosing-an-aruco-dictionary/).

    Returns
    ----------
    aruco_detector: cv.aruco.ArucoDetector
        The OpenCV ArUco detector object.
    """
    dictionary = cv.aruco.getPredefinedDictionary(
        getattr(cv.aruco, dict_name)
    )

    aruco_detector = cv.aruco.ArucoDetector(
        dictionary,
        cv.aruco.DetectorParameters(),
    )

    return aruco_detector

def estimate_marker_pose(
    corner: np.ndarray,
    marker_object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Esstimate the pose of a detected ArUco marker.

    Parameters
    ----------
    `corner`: np.ndarray
        The NumPy array containing corner coordinates of the detected ArUco marker.
    `marker_object_points`: np.ndarray
        The NumPy array containing 3D object points for the ArUco marker.
    `camera_matrix`: np.ndarray
        The 3x3 camera intrinsic matrix.
    `dist_coeffs`: np.ndarray
        The camera distortion coefficients.

    Returns
    ----------
    rvec: np.ndarray | None
        The rotation vector of the ArUco marker, or `None` if pose estimation failed.
    tvec: np.ndarray | None
        The translation vector of the ArUco marker, or `None` if pose estimation failed.
    """
    image_points = corner.reshape(4, 2)  # 4 corners are needed

    success, rvec, tvec = cv.solvePnP(
        marker_object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv.SOLVEPNP_IPPE_SQUARE,
    )

    if not success:
        return None

    return rvec, tvec

def read_frame(
    cap: cv.VideoCapture,
    display_fps: float,
    aruco_detector: cv.aruco.ArucoDetector,
    marker_object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    aruco_marker_len: float,
) -> tuple[bool, np.ndarray | None]:
    """
    Simple function to read a frame, detect ArUco markers, and display their poses.

    Parameters
    ----------
    `cap`: cv.VideoCapture
        The OpenCV video capture object.
    `display_fps`: float
        The frames per second displayed on the frame.
    `aruco_detector`: cv.aruco.ArucoDetector
        The OpenCV ArUco detector object.
    `marker_object_points`: np.ndarray
        The NumPy array containing 3D object points for the ArUco marker.
    `camera_matrix`: np.ndarray
        The 3x3 camera intrinsic matrix.
    `dist_coeffs`: np.ndarray
        The camera distortion coefficients.
    `aruco_marker_len`: float
        The real-world side length of the ArUco marker in meters.

    Returns
    ----------
    ret: bool
        Whether a frame was successfully captured.
    frame: np.ndarray | None
        The captured and processed frame, or `None` if no frame was captured.
    """
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        exit()

    ret, frame = cap.read()

    if ret:
        # Detect and process ArUco markers
        corners, marker_ids, rejected = aruco_detector.detectMarkers(frame)

        if corners and marker_ids is not None:
            frame = draw_aruco_bbox(
                frame,
                corners,
                marker_ids,
            )

            for corner, marker_id in zip(corners, marker_ids):
                pose = estimate_marker_pose(
                    corner=corner,
                    marker_object_points=marker_object_points,
                    camera_matrix=camera_matrix,
                    dist_coeffs=dist_coeffs,
                )

                if pose is None:
                    continue

                rvec, tvec = pose

                x, y, z = tvec.flatten()
                distance = np.linalg.norm(tvec)

                cv.drawFrameAxes(
                    frame,
                    camera_matrix,
                    dist_coeffs,
                    rvec,
                    tvec,
                    aruco_marker_len / 2,
                )

                draw_marker_pos(
                    frame,
                    corner,
                    x,
                    y,
                    distance,
                )

        frame = draw_overlay(
            frame,
            display_fps,
        )

    else:
        print("Error: Could not capture a frame.")

    return ret, frame

def read_video(
    cap: cv.VideoCapture,
    aruco_detector: cv.aruco.ArucoDetector,
    marker_object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    aruco_marker_len: float,
    update_interval: float = 0.5,
    recording_path: str = "assets\\recordings",
    recording_fps: float = 30.0,
) -> None:
    """
    Read frames continuously and detect ArUco markers.

    Parameters
    ----------
    `cap`: cv.VideoCapture
        The OpenCV video capture object.
    `aruco_detector`: cv.aruco.ArucoDetector
        The OpenCV ArUco detector object.
    `marker_object_points`: np.ndarray
        The NumPy array containing 3D object points for the ArUco marker.
    `camera_matrix`: np.ndarray
        The 3x3 camera intrinsic matrix.
    `dist_coeffs`: np.ndarray
        The camera distortion coefficients.
    `aruco_marker_len`: float
        The real-world side length of the ArUco marker in meters.
    `update_interval`: float
        The time interval in seconds used to update the displayed FPS.

    Returns
    ----------
    None
    """
    # Here we add an update_interval to make FPS more readable. Otherwise, it is almost impossible
    # to tell the FPS that our camera has
    frame_count = 0
    prev_time = time.perf_counter()
    display_fps = 0.0

    writer = None
    recording_path = Path(recording_path)
    recording_path.mkdir(parents=True, exist_ok=True)

    try:
        while True:
            ret, frame = read_frame(
                cap,
                display_fps,
                aruco_detector,
                marker_object_points,
                camera_matrix,
                dist_coeffs,
                aruco_marker_len,
            )

            if not ret or frame is None:
                print("Error: Could not capture a frame.")
                continue

            frame_count += 1
            elapsed_time = time.perf_counter() - prev_time
            if elapsed_time >= update_interval:
                display_fps = frame_count / elapsed_time
                frame_count = 0
                prev_time = time.perf_counter()

            # Useful recording indicator
            if writer is not None:
                height, width = frame.shape[:2]

                cv.circle(
                    frame,
                    (width - 65, 30),
                    8,
                    (0, 0, 255),
                    -1,
                )

                cv.putText(
                    frame,
                    "REC",
                    (width - 50, 37),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv.LINE_AA,
                )

                writer.write(frame)

            cv.imshow("Captured frame:", frame)

            key = cv.waitKey(1) & 0xFF
            if key == ord("r"):
                if writer is None:

                    # Generate a unique filename
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    output_path = recording_path / (
                        f"aruco_demo_{timestamp}.mp4"
                    )

                    height, width = frame.shape[:2]

                    fourcc = cv.VideoWriter_fourcc(*"mp4v")

                    writer = cv.VideoWriter(
                        str(output_path),
                        fourcc,
                        recording_fps,
                        (width, height),
                    )

                    if not writer.isOpened():
                        writer.release()
                        writer = None

                        print("Error: Could not initialize video recording.")

                    else:
                        print(f"Recording started: {output_path}")

                else:
                    # Stop recording and save the video
                    writer.release()
                    writer = None

                    print("Recording stopped. Video saved.")

            elif key == ord("q"):
                break
    finally:
        if writer is not None:
            writer.release()
            print(f"Recording stopped. Video saved.")

@draccus.wrap()
def main(config: Config) -> None:
    camera_matrix, dist_coeffs = load_camera_params(
        camera_params_path=config.camera_params_path,
    )

    marker_object_points = create_marker_object_points(
        aruco_marker_square_size=config.aruco_marker_square_size,
    )

    aruco_detector = create_aruco_detector(
        dict_name=config.dict_name,
    )

    cap = cv.VideoCapture(config.camera_index)
    set_resolution(
        cap,
        config.width,
        config.height,
    )

    read_video(
        cap,
        aruco_detector,
        marker_object_points,
        camera_matrix,
        dist_coeffs,
        config.aruco_marker_square_size,
        config.update_interval,
        config.recording_path,
        config.recording_fps,
    )

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()