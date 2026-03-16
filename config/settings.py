"""
Configuration settings for YOLO Tracking System
"""

# ==================== LOGGING CONFIGURATION ====================
ENABLE_INFERENCE_LOG = True
ENABLE_ACTIONS_LOG = True

# ==================== DETECTION CONFIGURATION ====================
DETECTION_ENABLE = False  # When False: process pose on even frames only, odd frames skip
DISPLAY_DETECTION_SCREEN = True  # Set to False to completely disable OpenCV display

OBJ_TARGET_CLASSES = {
    56: 'chair', 
    39: 'bottle',
    67: 'cellphone',
    58: 'potted plant',
    24: 'Backpack'
}
OBJ_CLASS_INDICES = set(OBJ_TARGET_CLASSES.keys()) if DETECTION_ENABLE else set()

POSE_TARGET_CLASSES = {
    0: 'person'
}
POSE_CLASS_INDICES = set(POSE_TARGET_CLASSES.keys())

SHOULDER_INDICES = [5, 6]
HIP_INDICES = [11, 12]

MODEL_PATH_OBJ = "weights/yolo26n.onnx"
MODEL_PATH_POSE = "weights/yolo26n-pose.onnx"
CONFIDENCE_THRESH = 0.2
KEYPOINT_CONF_THRESH = 0.3
IOU_THRESHOLD = 0.30

OBJ_INPUT_SIZE = 512
POSE_INPUT_SIZE = 512

# ==================== ROBOT CONTROL CONFIGURATION ====================
TARGET_COLOR = "yellow"
ROBOT_MAX_SPEED_MS = 0.555
ROBOT_MAX_SPEED_KMH = 2.0
ROBOT_MAX_ANGULAR_RAD = 0.8
ROBOT_MAX_ANGULAR_DEG = 45.8
TARGET_ROWS = 4
SCREEN_ROWS = 6

Kp_linear = 0.25
Kp_angular = 0.4
LINEAR_DEAD_ZONE = 0.2
ANGULAR_DEAD_ZONE = 0.05
STOP_ROWS = 5.2
MIN_ROWS = 2.0

# ==================== TRACK PERSISTENCE ====================
TRACK_GRACE_SECONDS = 2.0
TRACK_IOU_THRESHOLD = 0.2

# ==================== COLOR LOCK CONFIGURATION ====================
COLOR_LOCK_FRAMES = 5
COLOR_LOCK_THRESHOLD = 4
COLOR_LOCK_GRACE_FRAMES = 3

# Available colors for argument parsing
AVAILABLE_COLORS = ['red', 'green', 'blue', 'yellow', 'violet', 'orange', 'black', 'white']