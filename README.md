# YOLO Tracking System for Robot Control

A real-time multi-object tracking system using YOLO models (object detection and pose estimation) with persistent ID tracking and color-based target locking for robot control.

## Features

- **Dual Model Support**: YOLO object detection + YOLO pose estimation
- **Persistent Tracking**: BoTSORT algorithm with Kalman filtering
- **Color-based Target Locking**: Lock onto persons wearing specific colors
- **Robot Control Interface**: Automatic velocity calculation for robot following
- **Flexible Processing**: Can run with or without object detection
- **Comprehensive Logging**: Inference and action logging for analysis

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd yolo_tracking_system

2. **Create Virtual environment**

python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

3. **Install dependencies**
pip install -r requirements.txt
 
4. **Download model weights**
Place the following ONNX models in the weights/ directory:
yolo26n-pose.onnx (Pose estimation)
yolo26n.onnx (Object detection - optional)


5. **Usage**
# Track yellow color (default)
python main.py

# Track specific color
python main.py --color red
python main.py --color blue
python main.py --color green

# Show help
python main.py --help
Available colors: red, green, blue, yellow, violet, orange, black, white

Key Controls (when display enabled)
q - Quit

s - Save screenshot

p - Print status

Configuration
Edit config/settings.py to modify:

Detection settings (enable/disable object detection)

Model paths and input sizes

Confidence thresholds

Tracking parameters

Robot control parameters

Color lock settings

6. **Project Structure**
yolo_tracking_system/
├── main.py              # Entry point with argument parsing
├── config/              # Configuration files
├── models/              # Model loading and inference
├── tracking/            # Tracking algorithms
├── detection/           # Color and torso detection
├── control/             # Robot control logic
├── pipeline/            # Main processing pipeline
├── visualization/       # Drawing functions
├── utils/               # Helper functions
├── weights/             # Model weights
└── logs/                # Log files

7. **Logging**
logs/inference.log: Records inference events per frame

logs/actions.log: Records tracking and control actions