import cv2 as cv
import numpy as np
import time

def draw_overlay(frame: np.ndarray, fps: float) -> np.ndarray:
    height, width = frame.shape[:2]
    text = f"{width}x{height} | FPS: {fps:.1f}"

    # Draw a black outline first so text is readable on bright backgrounds
    cv.putText(
        frame, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv.LINE_AA
    )
    # Draw bright green text on top
    cv.putText(
        frame, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv.LINE_AA
    )
    # Hint for the user
    cv.putText(frame, "Press 'Q' to quit", (10, height - 15), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv.LINE_AA)
    return frame

# Just a simple resolution setting function
def set_resolution(cap: cv.VideoCapture, width: int, height: int) -> None:
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

def read_frame(
    cap: cv.VideoCapture,
    display_fps: float,
    destroy_window: bool = False
) -> tuple[bool, np.ndarray | None]:
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        exit()

    ret, frame = cap.read()

    if ret:
        frame = draw_overlay(frame, display_fps)
        cv.imshow("Captured frame:", frame)

        if destroy_window:
            cv.destroyAllWindows()

    else:
        print("Error: Could not capture a frame.")

    return ret, frame

def read_video(cap: cv.VideoCapture, update_interval: float = 0.5) -> None:
    # Here we add an update_interval to make FPS more readable. Otherwise, it is almost impossible
    # to tell the FPS that our camera has
    frame_count = 0
    prev_time = time.perf_counter()
    display_fps = 0.0

    while True:
        ret, frame = read_frame(cap, display_fps)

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
if __name__ == "__main__":
    cap = cv.VideoCapture(0)
    set_resolution(cap, 1920, 720)
    read_video(cap)
    cap.release()
    cv.destroyAllWindows()