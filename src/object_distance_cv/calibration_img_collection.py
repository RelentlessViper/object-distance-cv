import cv2 as cv
import numpy as np

import os

# Just a simple resolution setting function
def set_resolution(cap: cv.VideoCapture, width: int, height: int) -> None:
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

PATTERN_SIZE = (9, 6) # We are using a usual 9x6 chessboard calibration pattern https://docs.opencv.org/3.4.20/pattern.png

out_dir = "assets\\calibration_images"
os.makedirs(out_dir, exist_ok=True)

cap = cv.VideoCapture(0)
set_resolution(cap, 1920, 720)

image_count = 0
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

while True:
    ret, frame = cap.read()

    if not ret and not frame:
        print("Error: Could not capture a frame.")
        continue

    # cornerSubPix requires image in gray
    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    found, corners = cv.findChessboardCorners(
        gray_frame,
        PATTERN_SIZE,
        cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE,
    )

    display = frame.copy()
    if found:
        corners = cv.cornerSubPix(
            gray_frame,
            corners,
            (11, 11),
            (-1, -1),
            criteria,
        )
        cv.drawChessboardCorners(
            display,
            PATTERN_SIZE,
            corners,
            found,
        )

    height, width = frame.shape[:2]

    # Put a simple instructions for a user
    cv.putText(
        display,
        f"Number of saved images: {image_count}",
        (10, height - 40),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    cv.putText(
        display,
        "Press 'Q' to quit",
        (10, height - 15),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv.LINE_AA
    )

    cv.imshow("Camera Calibration", display)

    key = cv.waitKey(1) & 0xFF
    if key == ord('s') and found:
        filename = os.path.join(out_dir, f"calibration_{image_count}.png")
        cv.imwrite(filename, frame)
        print(f"Saved original: {filename}")
        filename = os.path.join(out_dir, f"calibration_marked_{image_count}.png")
        cv.imwrite(filename, display)
        print(f"Saved marked: {filename}")
        image_count += 1
    elif key == ord('q'):
        break

cap.release()
cv.destroyAllWindows()