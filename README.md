# ArUco Markers Distance Calculation

<p align="center">
<img src="assets/recordings/aruco_demo_20261128_174637.gif" alt="Demo" width="600">
</p>

This repository contains code for:
1. ArUco marker image generation;
2. Camera calibration using a 9x6 [chessboard pattern](https://docs.opencv.org/3.4.20/pattern.png);
3. Real-time ArUco marker detection and distance measurement.

## Installation

Clone the repository:

```bash
git clone https://github.com/RelentlessViper/object-distance-cv.git
cd object-distance-cv
```

Create a virtual environment using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Activate the virtual environment:

```bash
source .venv/Scripts/activate
```

## Usage

### ArUco Markers Generation

You can download sample ArUco markers from `assets/aruco_markers/` or generate them using `aruco.py`:

```bash
uv run src/object_distance_cv/aruco.py --dict_name="DICT_4X4_250" --n=30 # Example parameters
```

### Camera Calibration

Next, we need to calibrate our camera. For this, you need to use the 9x6 [chessboard pattern](https://docs.opencv.org/3.4.20/pattern.png). You can either print it on paper or display it on a tablet/phone.

To capture images for calibration, use `calibration_img_collection.py`:

```bash
uv run src/object_distance_cv/calibration_img_collection.py --width=980 --height=720
```

It is recommended to take at least 20 images in which the chessboard is successfully detected by OpenCV.

The next step is to calculate the camera's intrinsic matrix and distortion coefficients:

**Intrinsic camera matrix:**

$$
K =
\begin{bmatrix}
f_x & 0   & c_x \\
0   & f_y & c_y \\
0   & 0   & 1
\end{bmatrix}
$$

where $f_x$ and $f_y$ are focal lengths in pixels, and $(c_x, c_y)$ is the principal point.

**Distortion coefficients:**

$$
\mathbf{d} =
\begin{bmatrix}
k_1 & k_2 & p_1 & p_2 & k_3
\end{bmatrix}^{T}
$$

where $k_1$, $k_2$, and $k_3$ model radial lens distortion, while $p_1$ and $p_2$ model tangential lens distortion.

To do this, use `calibration.py`:

```bash
uv run src/object_distance_cv/calibration.py --chessboard_square_size=0.02 # You have to measure your own chessboard square size (in meters)
```

As a result, you will obtain `assets/camera_params/camera_params.npz`, which will contain:
1. The camera's intrinsic matrix;
2. Distortion coefficients;
3. Average reprojection error in pixels;
4. Image size in pixels.

### ArUco Marker Detection

After obtaining the camera parameters, you can run `detector.py` to see how well your camera detects ArUco markers and calculates the distance to them:

```bash
uv run src/object_distance_cv/detector.py --aruco_marker_square_size=0.1 # You have to measure your own ArUco marker square size (in meters)
```

Optionally, you can press `R` to start or stop recording a video. The recorded videos are saved in `assets/recordings/` by default.

## Metrics

To evaluate how accurately the algorithm calculates distance, I performed several measurements using a ruler and compared them with the values calculated by `detector.py`. The ruler measurements are treated as ground-truth values, while the camera measurements are the estimated values. All the values are computed over 15 different measurements.

| Metric | Value |
|---|---:|
| MAE | 0.560 |
| RMSE | 0.706 |
| STD | 0.691 |
| Bias | +0.147 |

All measurements are stored in `assets/measurements.csv` in centimeters.
