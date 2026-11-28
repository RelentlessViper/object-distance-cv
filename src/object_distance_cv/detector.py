import cv2 as cv
import numpy as np
import time

import os 

DICT_NAME = "DICT_4X4_250"

def draw_overlay(frame: np.ndarray, fps: float) -> np.ndarray:
    height, width = frame.shape[:2]
    text = f"{width}x{height} | FPS: {fps:.1f}"

    # Draw a black outline first so text is readable on bright backgrounds
    cv.putText(
        frame, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv.LINE_AA
    )
    # Draw bright green text on top
    cv.putText(
        frame, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv.LINE_AA
    )
    # Hint for the user
    cv.putText(frame, "Press 'Q' to quit", (10, height - 15), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv.LINE_AA)
    return frame

def draw_aruco_bbox(frame: np.ndarray, corners: np.ndarray, marker_ids: np.ndarray) -> np.ndarray:
    for corner, marker_id in zip(corners, marker_ids):
        cv.polylines(
            frame, [corner.astype(np.int32)], True, (0, 255, 0), 4, cv.LINE_AA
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
    distance: float
) -> np.ndarray:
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
        -1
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
            cv.LINE_AA
        )

    return frame

# Just a simple resolution setting function
def set_resolution(cap: cv.VideoCapture, width: int, height: int) -> None:
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

def read_frame(
    cap: cv.VideoCapture,
    display_fps: float,
    aruco_detector: cv.aruco.ArucoDetector,
    marker_object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    aruco_marker_len: float,
    destroy_window: bool = False
) -> tuple[bool, np.ndarray | None]:
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        exit()

    ret, frame = cap.read()

    if ret:

        # Detect and process aruco markers
        corners, marker_ids, rejected = aruco_detector.detectMarkers(frame)
        if corners and marker_ids is not None:
            frame = draw_aruco_bbox(frame, corners, marker_ids)

            for corner, marker_id in zip(corners, marker_ids):
                image_points = corner.reshape(4, 2) # 4 corners are needed

                success, rvec, tvec = cv.solvePnP(
                    marker_object_points,
                    image_points,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv.SOLVEPNP_IPPE_SQUARE,
                )

                if not success:
                    continue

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

                draw_marker_pos(frame, corner, x, y, distance)

        frame = draw_overlay(frame, display_fps)
        cv.imshow("Captured frame:", frame)

        if destroy_window:
            cv.destroyAllWindows()

    else:
        print("Error: Could not capture a frame.")

    return ret, frame

def read_video(
    cap: cv.VideoCapture,
    aruco_detector:
    cv.aruco.ArucoDetector,
    marker_object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    aruco_marker_len: float,
    update_interval: float = 0.5
) -> None:
    # Here we add an update_interval to make FPS more readable. Otherwise, it is almost impossible
    # to tell the FPS that our camera has
    frame_count = 0
    prev_time = time.perf_counter()
    display_fps = 0.0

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

        if not ret and not frame:
            print("Error: Could not capture a frame.")
            continue

        frame_count += 1
        elapsed_time = time.perf_counter() - prev_time

        # We update FPS only once every update_interval seconds
        if elapsed_time >= update_interval:
            display_fps = frame_count / elapsed_time
            frame_count = 0
            prev_time = time.perf_counter()

        if cv.waitKey(1) & 0xFF == ord('q'):
            break


# For now, we don't have any cmd arguments
#if __name__ == "__main__":
ARUCO_MARKER_SQUARE_SIZE = 0.095 # On my tablet the size of a single square in the 4x4 ArUco marker image is 95 mm
half_len = ARUCO_MARKER_SQUARE_SIZE / 2

calibration = np.load("assets\\camera_params\\camera_params.npz")
camera_matrix = calibration["camera_matrix"]
dist_coeffs = calibration["dist_coeffs"]

object_points = np.array(
    [
        [-half_len, half_len, 0],
        [half_len, half_len, 0],
        [half_len, -half_len, 0],
        [-half_len, -half_len, 0],
    ],
    dtype=np.float32,
)

cap = cv.VideoCapture(0)
set_resolution(cap, 1920, 720)
dictionary = cv.aruco.getPredefinedDictionary(
    getattr(cv.aruco, DICT_NAME)
)
aruco_detector = cv.aruco.ArucoDetector(
    dictionary,
    cv.aruco.DetectorParameters(),
)
read_video(
    cap,
    aruco_detector,
    object_points,
    camera_matrix,
    dist_coeffs,
    ARUCO_MARKER_SQUARE_SIZE,
)
cap.release()
cv.destroyAllWindows()