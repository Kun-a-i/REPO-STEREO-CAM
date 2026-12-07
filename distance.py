
import cv2
import numpy as np
import time
import setup
# ==========================================
# 1. LOAD CALIBRATION
# ==========================================
stereo_params =setup.stereo_param
data = np.load(stereo_params)

K1 = data["K1"]
D1 = data["D1"]
K2 = data["K2"]
D2 = data["D2"]

R1 = data["R1"]
R2 = data["R2"]

P1 = data["P1"]
P2 = data["P2"]
Q = data["Q"]

WIDTH, HEIGHT = map(int, data["image_size"])

# ==========================================
# 2. CAMERA CONFIGURATION
# ==========================================
LEFT_CAMERA = setup.left_camera
RIGHT_CAMERA = setup.right_cam

left_cam = cv2.VideoCapture(LEFT_CAMERA)
right_cam = cv2.VideoCapture(RIGHT_CAMERA)

for cam in (left_cam, right_cam):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not left_cam.isOpened() or not right_cam.isOpened():
    raise RuntimeError("Cannot open cameras")

# ==========================================
# 3. RECTIFICATION MAPS
# ==========================================

map1x, map1y = cv2.initUndistortRectifyMap(
    K1, D1, R1, P1,
    (WIDTH, HEIGHT), cv2.CV_32FC1
)

map2x, map2y = cv2.initUndistortRectifyMap(
    K2, D2, R2, P2,
    (WIDTH, HEIGHT), cv2.CV_32FC1
)

# ==========================================
# 4. STEREO MATCHER
# ==========================================

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=5,
    P1=8 * 5 * 5,
    P2=32 * 5 * 5,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2
)

# ==========================================
# 5. MEASUREMENT FUNCTION
# ==========================================

def measure_object(points_3d, disparity, roi):

    x, y, w, h = roi

    object_points = points_3d[y:y+h, x:x+w]
    object_disp = disparity[y:y+h, x:x+w]

    valid = (
        (object_disp > 1.0) &
        np.isfinite(object_points).all(axis=2) &
        (object_points[:, :, 2] > 150) &
        (object_points[:, :, 2] < 10000)
    )

    points = object_points[valid]

    if len(points) < 50:
        return None

    # Robust measurements
    x5, x95 = np.percentile(
        points[:, 0], [5, 95]
    )

    y5, y95 = np.percentile(
        points[:, 1], [5, 95]
    )

    distance = np.median(points[:, 2])

    width = x95 - x5
    height = y95 - y5

    return distance, width, height


# ==========================================
# 6. MAIN VARIABLES
# ==========================================

roi = None

fps = 0
alpha = 0.1

# ==========================================
# 7. MAIN LOOP
# ==========================================

while True:

    start = time.perf_counter()

    # Capture cameras
    left_cam.grab()
    right_cam.grab()

    ret_l, left = left_cam.retrieve()
    ret_r, right = right_cam.retrieve()

    if not ret_l or not ret_r:
        break

    # Rectification
    rect_l = cv2.remap(
        left, map1x, map1y,
        cv2.INTER_LINEAR
    )

    rect_r = cv2.remap(
        right, map2x, map2y,
        cv2.INTER_LINEAR
    )

    # Grayscale
    gray_l = cv2.cvtColor(
        rect_l, cv2.COLOR_BGR2GRAY
    )

    gray_r = cv2.cvtColor(
        rect_r, cv2.COLOR_BGR2GRAY
    )

    # Disparity
    disparity = stereo.compute(
        gray_l, gray_r
    ).astype(np.float32) / 16.0

    # 3D reconstruction
    points_3d = cv2.reprojectImageTo3D(
        disparity, Q
    )

    # ======================================
    # MANUAL ROI MEASUREMENT
    # ======================================

    if roi is not None:

        x, y, w, h = roi

        measurement = measure_object(
            points_3d,
            disparity,
            roi
        )

        cv2.rectangle(
            rect_l,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        if measurement is not None:

            distance, width, height = measurement

            cv2.putText(
                rect_l,
                f"Distance: {distance/1000:.2f} m",
                (x, max(y-55, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            cv2.putText(
                rect_l,
                f"Width: {width/1000:.2f} m",
                (x, max(y-30, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2
            )

            cv2.putText(
                rect_l,
                f"Height: {height/1000:.2f} m",
                (x, max(y-5, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 0), 2
            )

        else:
            cv2.putText(
                rect_l,
                "Insufficient depth data",
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2
            )

    # ======================================
    # FPS
    # ======================================

    elapsed = time.perf_counter() - start

    current_fps = 1.0 / max(elapsed, 1e-6)

    fps = (
        alpha * current_fps +
        (1-alpha) * fps
    )

    cv2.putText(
        rect_l,
        f"FPS: {fps:.1f}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (255, 0, 0), 2
    )

    # ======================================
    # DISPARITY DISPLAY
    # ======================================

    disp_vis = np.clip(
        disparity * 255 / 128,
        0, 255
    ).astype(np.uint8)

    disp_color = cv2.applyColorMap(
        disp_vis,
        cv2.COLORMAP_JET
    )

    cv2.imshow("Stereo Measurement", rect_l)
    cv2.imshow("Right Camera", rect_r)
    cv2.imshow("Disparity Map", disp_color)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    # Select ROI
    elif key == ord('s'):

        roi = cv2.selectROI(
            "Stereo Measurement",
            rect_l,
            False,
            False
        )

        if roi[2] == 0 or roi[3] == 0:
            roi = None

    # Clear ROI
    elif key == ord('c'):
        roi = None


# ==========================================
# 8. CLEANUP
# ==========================================

left_cam.release()
right_cam.release()

cv2.destroyAllWindows()
