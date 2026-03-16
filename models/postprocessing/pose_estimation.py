"""
Postprocessing for pose estimation model output
"""

import numpy as np
from config.settings import (
    CONFIDENCE_THRESH, POSE_CLASS_INDICES, 
    KEYPOINT_CONF_THRESH, IOU_THRESHOLD
)
from utils.helpers import apply_nms

def postprocess_pose_output(outputs, scale, padding, original_shape):
    """
    Postprocess pose estimation model output
    
    Args:
        outputs: Model output
        scale: Scale factor from preprocessing
        padding: Padding values (x_offset, y_offset)
        original_shape: Original image shape (h, w)
    
    Returns:
        list: Detections with bbox, confidence, keypoints
    """
    detections = []
    
    if not outputs:
        return detections
    
    output = outputs[0] if isinstance(outputs, list) else outputs
    
    if len(output.shape) == 3 and output.shape[2] == 57:
        output = output[0]
        h, w = original_shape
        
        for pred in output:
            x1, y1, x2, y2, confidence, class_id = pred[:6]
            class_id = int(class_id)
            
            if confidence > CONFIDENCE_THRESH and class_id in POSE_CLASS_INDICES:
                keypoints = []
                for i in range(17):
                    kp_idx = 6 + (i * 3)
                    if kp_idx + 2 < len(pred):
                        keypoints.append({
                            'x': pred[kp_idx],
                            'y': pred[kp_idx + 1],
                            'conf': pred[kp_idx + 2]
                        })
                
                x1 = (x1 - padding[0]) / scale
                y1 = (y1 - padding[1]) / scale
                x2 = (x2 - padding[0]) / scale
                y2 = (y2 - padding[1]) / scale
                
                x1 = max(0, min(w, x1))
                y1 = max(0, min(h, y1))
                x2 = max(0, min(w, x2))
                y2 = max(0, min(h, y2))
                
                if x2 > x1 and y2 > y1:
                    scaled_keypoints = []
                    for kp in keypoints:
                        if kp['conf'] > KEYPOINT_CONF_THRESH:
                            kp_x = (kp['x'] - padding[0]) / scale
                            kp_y = (kp['y'] - padding[1]) / scale
                            kp_x = max(0, min(w, kp_x))
                            kp_y = max(0, min(h, kp_y))
                            scaled_keypoints.append({
                                'x': kp_x,
                                'y': kp_y,
                                'conf': kp['conf']
                            })
                        else:
                            scaled_keypoints.append(None)
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(confidence),
                        'class_id': class_id,
                        'class_name': 'person',
                        'keypoints': scaled_keypoints,
                        'type': 'pose'
                    })
    
    return apply_nms(detections, IOU_THRESHOLD) if detections else detections