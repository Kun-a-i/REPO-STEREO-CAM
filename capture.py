
import cv2
import numpy as np
import os
import time
import setup

# Camera configuration
LEFT_CAMERA = setup.left_camera
RIGHT_CAMERA = setup.right_cam

WIDTH = 1280
HEIGHT = 720

# Motion detection configuration
MOTION_THRESHOLD = 25
MIN_MOTION_AREA = 500
STABLE_TIME = 3.0
CAPTURE_INTERVAL = 5.0

# Output directories
os.makedirs("calibration/left", exist_ok=True)
os.makedirs("calibration/right", exist_ok=True)

left_cam = cv2.VideoCapture(LEFT_CAMERA)
right_cam = cv2.VideoCapture(RIGHT_CAMERA)

for cam in (left_cam, right_cam):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# Background subtractor
bg_left = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40,
    detectShadows=False
)

bg_right = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40,
    detectShadows=False
)

stable_start = None
last_capture = 0

count = len(os.listdir("calibration/left"))

def detect_motion(frame, subtractor):

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    mask = subtractor.apply(gray)

    # Remove small noise
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_DILATE, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    moving = any(
        cv2.contourArea(c) > MIN_MOTION_AREA
        for c in contours
    )

    return moving, mask


while True:

    left_cam.grab()
    right_cam.grab()

    ret_l, left = left_cam.retrieve()
    ret_r, right = right_cam.retrieve()

    if not ret_l or not ret_r:
        print("Camera error")
        break

    motion_l, mask_l = detect_motion(
        left, bg_left
    )

    motion_r, mask_r = detect_motion(
        right, bg_right
    )

    moving = motion_l or motion_r

    current_time = time.time()

    if moving:

        stable_start = None
        status = "MOVEMENT DETECTED"

    else:

        if stable_start is None:
            stable_start = current_time

        stable_duration = (
            current_time - stable_start
        )

        if stable_duration >= STABLE_TIME:

            if current_time - last_capture >= CAPTURE_INTERVAL:

                filename = f"{count:03d}.jpg"

                cv2.imwrite(
                    f"calibration/left/{filename}",
                    left
                )

                cv2.imwrite(
                    f"calibration/right/{filename}",
                    right
                )

                print("Captured:", filename)

                count += 1
                last_capture = current_time

        status = "STABLE: {:.1f}s".format(
            current_time - stable_start
        )

    # Display status
    color = (0, 0, 255) if moving else (0, 255, 0)

    cv2.putText(
        left,
        status,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.putText(
        left,
        f"Captured: {count}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.imshow("Left Camera", left)
    cv2.imshow("Right Camera", right)
    cv2.imshow("Left Motion Mask", mask_l)
    cv2.imshow("Right Motion Mask", mask_r)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.release()

cv2.destroyAllWindows()
