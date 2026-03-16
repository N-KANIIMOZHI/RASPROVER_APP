"""
Model loading functions for YOLO ONNX models
"""

import onnxruntime as ort
from config.settings import (
    MODEL_PATH_OBJ, MODEL_PATH_POSE, 
    DETECTION_ENABLE, OBJ_INPUT_SIZE, POSE_INPUT_SIZE
)

def load_models():
    """
    Load YOLO ONNX models
    
    Returns:
        dict: Dictionary containing model sessions and metadata
    """
    models = {}
    
    try:
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        
        providers = ['CPUExecutionProvider']
        
        print("Loading Pose model...")
        pose_session = ort.InferenceSession(MODEL_PATH_POSE, sess_options, providers=providers)
        models['pose'] = {
            'session': pose_session,
            'input_name': pose_session.get_inputs()[0].name,
            'input_size': POSE_INPUT_SIZE
        }
        
        if DETECTION_ENABLE:
            print("Loading Object Detection model...")
            obj_session = ort.InferenceSession(MODEL_PATH_OBJ, sess_options, providers=providers)
            models['obj'] = {
                'session': obj_session,
                'input_name': obj_session.get_inputs()[0].name,
                'input_size': OBJ_INPUT_SIZE
            }
            print(f"Object Detection: ENABLED")
        else:
            print(f"Object Detection: DISABLED")
            models['obj'] = None
        
        print(f"Models loaded! Using {providers[0]}")
        return models
        
    except Exception as e:
        print(f"Error loading models: {e}")
        return None