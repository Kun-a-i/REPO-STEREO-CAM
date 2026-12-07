
import cv2
import numpy as np
import glob
import setup

left_img_dir = setup.left_cam_img
right_img_dir = setup.right_cam_img

# Checkerboard configuration
CHECKERBOARD = setup.checkerboard
SQUARE_SIZE = setup.square_size  # mm

# Prepare 3D checkerboard coordinates
objp = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE

objpoints = []
imgpoints_l = []
imgpoints_r = []

left_images = sorted(
    glob.glob(left_img_dir)
)

right_images = sorted(
    glob.glob(right_img_dir)
)

assert len(left_images) == len(right_images)

image_size = None

for left_file, right_file in zip(
    left_images, right_images
):

    left = cv2.imread(left_file)
    right = cv2.imread(right_file)

    gray_l = cv2.cvtColor(
        left, cv2.COLOR_BGR2GRAY
    )

    gray_r = cv2.cvtColor(
        right, cv2.COLOR_BGR2GRAY
    )

    image_size = gray_l.shape[::-1]

    ret_l, corners_l = cv2.findChessboardCorners(
        gray_l, CHECKERBOARD, None
    )

    ret_r, corners_r = cv2.findChessboardCorners(
        gray_r, CHECKERBOARD, None
    )

    if ret_l and ret_r:

        criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        corners_l = cv2.cornerSubPix(
            gray_l, corners_l, (11, 11),
            (-1, -1), criteria
        )

        corners_r = cv2.cornerSubPix(
            gray_r, corners_r, (11, 11),
            (-1, -1), criteria
        )

        objpoints.append(objp)
        imgpoints_l.append(corners_l)
        imgpoints_r.append(corners_r)

        print("Detected:", left_file)

print("Valid image pairs:", len(objpoints))

if len(objpoints) < 10:
    raise RuntimeError("Not enough valid calibration pairs")

# Individual camera calibration
ret_l, K1, D1, _, _ = cv2.calibrateCamera(
    objpoints, imgpoints_l, image_size, None, None
)

ret_r, K2, D2, _, _ = cv2.calibrateCamera(
    objpoints, imgpoints_r, image_size, None, None
)

print("Left RMS:", ret_l)
print("Right RMS:", ret_r)

# Stereo calibration
flags = cv2.CALIB_FIX_INTRINSIC

ret, K1, D1, K2, D2, R, T, E, F = (
    cv2.stereoCalibrate(
        objpoints,
        imgpoints_l,
        imgpoints_r,
        K1, D1,
        K2, D2,
        image_size,
        criteria=(
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            100,
            1e-5
        ),
        flags=flags
    )
)

print("Stereo RMS:", ret)
print("Rotation:\n", R)
print("Translation (mm):\n", T)
print("Baseline (mm):", np.linalg.norm(T))

# Stereo rectification
R1, R2, P1, P2, Q, roi1, roi2 = (
    cv2.stereoRectify(
        K1, D1,
        K2, D2,
        image_size,
        R, T,
        alpha=0
    )
)

# Save calibration
np.savez(
    "stereo_params.npz",
    K1=K1, D1=D1,
    K2=K2, D2=D2,
    R=R, T=T,
    R1=R1, R2=R2,
    P1=P1, P2=P2,
    Q=Q,
    image_size=image_size
)

print("Calibration saved!")
print("Expected baseline: approximately 100 mm")
