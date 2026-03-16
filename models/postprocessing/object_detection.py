"""
Postprocessing for object detection model output
"""

import numpy as np
from config.settings import CONFIDENCE_THRESH, OBJ_CLASS_INDICES, OBJ_TARGET_CLASSES, IOU_THRESHOLD
from utils.helpers import apply_nms

def postprocess_obj_output(outputs, scale, padding, original_shape):
    """
    Postprocess object detection model output
    
    Args:
        outputs: Model output
        scale: Scale factor from preprocessing
        padding: Padding values (x_offset, y_offset)
        original_shape: Original image shape (h, w)
    
    Returns:
        list: Detections with bbox, confidence, class_id, class_name
    """
    detections = []
    
    if not outputs:
        return detections
    
    output = outputs[0] if isinstance(outputs, list) else outputs
    
    if len(output.shape) == 3:
        output = output[0]
    
    h, w = original_shape
    
    for pred in output:
        x1, y1, x2, y2, confidence, class_id = pred[:6]
        class_id = int(class_id)
        
        if confidence > CONFIDENCE_THRESH and class_id in OBJ_CLASS_INDICES:
            x1 = (x1 - padding[0]) / scale
            y1 = (y1 - padding[1]) / scale
            x2 = (x2 - padding[0]) / scale
            y2 = (y2 - padding[1]) / scale
            
            x1 = max(0, min(w, x1))
            y1 = max(0, min(h, y1))
            x2 = max(0, min(w, x2))
            y2 = max(0, min(h, y2))
            
            if x2 > x1 and y2 > y1:
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(confidence),
                    'class_id': class_id,
                    'class_name': OBJ_TARGET_CLASSES[class_id],
                    'type': 'object'
                })
    
    return apply_nms(detections, IOU_THRESHOLD) if detections else detections