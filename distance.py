
import cv2
import numpy as np
import setup

stereo_params =setup.stereo_param
# Load calibration
data = np.load(stereo_params)

K1 = data["K1"]
D1 = data["D1"]
K2 = data["K2"]
D2 = data["D2"]

R1 = data["R1"]
R2 = data["R2"]
P1 = data["P1"]
P2 = data["P2"]

width, height = data["image_size"]

# Create rectification maps
map1x, map1y = cv2.initUndistortRectifyMap(
    K1, D1, R1, P1,
    (width, height), cv2.CV_32FC1
)

map2x, map2y = cv2.initUndistortRectifyMap(
    K2, D2, R2, P2,
    (width, height), cv2.CV_32FC1
)

# Initialize stereo matcher
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2
)

# Open cameras
left_cam = cv2.VideoCapture("/dev/video6")
right_cam = cv2.VideoCapture("/dev/video4")

left_cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
left_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

right_cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
right_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

# Stereo parameters
focal_length = P1[0, 0]

baseline = abs(P2[0, 3] / P2[0, 0])

print("Focal length:", focal_length)
print("Baseline:", baseline, "mm")

while True:

    left_cam.grab()
    right_cam.grab()

    ret_l, left = left_cam.retrieve()
    ret_r, right = right_cam.retrieve()

    if not ret_l or not ret_r:
        break

    # Rectify images
    rect_l = cv2.remap(
        left, map1x, map1y, cv2.INTER_LINEAR
    )

    rect_r = cv2.remap(
        right, map2x, map2y, cv2.INTER_LINEAR
    )

    # Convert to grayscale
    gray_l = cv2.cvtColor(
        rect_l, cv2.COLOR_BGR2GRAY
    )

    gray_r = cv2.cvtColor(
        rect_r, cv2.COLOR_BGR2GRAY
    )

    # Calculate disparity
    disparity = stereo.compute(
        gray_l, gray_r
    ).astype(np.float32) / 16.0

    # Select center region
    h, w = disparity.shape

    cx = w // 2
    cy = h // 2

    roi = disparity[
        cy-5:cy+6,
        cx-5:cx+6
    ]

    # Remove invalid disparity values
    valid = roi[roi > 0]

    if len(valid) > 0:

        d = np.median(valid)

        # Calculate distance in mm
        distance = (
            focal_length * baseline / d
        )

        print(
            f"Distance: {distance:.2f} mm "
            f"({distance/1000:.2f} m)"
        )

        cv2.putText(
            rect_l,
            f"Distance: {distance/1000:.2f} m",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

    else:
        cv2.putText(
            rect_l,
            "No valid depth",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # Display disparity map
    disp_display = cv2.normalize(
        disparity, None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    cv2.imshow("Left Camera", rect_l)
    cv2.imshow("Right Camera", rect_r)
    cv2.imshow("Disparity", disp_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
