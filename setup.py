#set which img sample for calibration default at 'calibration/'
left_cam_img = "calibration/left/*.jpg"
right_cam_img = "calibration/right/*.jpg"

#Set camera directory
left_camera = "/dev/video4"
right_cam = "/dev/video6"

#Set which calibration parameter to load
stereo_param = "stereo_params.npz"

#checkerboard size
checkerboard = (9, 6)
square_size = 25.0 #mm