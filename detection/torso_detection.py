"""
Torso detection from pose keypoints
"""

import numpy as np
from config.settings import SHOULDER_INDICES, HIP_INDICES, KEYPOINT_CONF_THRESH

def calculate_torso_box(keypoints, img_shape):
    """
    Calculate torso bounding box from pose keypoints
    
    Args:
        keypoints: List of keypoints with x, y, conf
        img_shape: Image shape (h, w)
    
    Returns:
        list: Torso bounding box [x1, y1, x2, y2] or None
    """
    if not keypoints or len(keypoints) < 17:
        return None
    
    shoulders = []
    hips = []
    
    for idx in SHOULDER_INDICES:
        if idx < len(keypoints) and keypoints[idx] and keypoints[idx]['conf'] > KEYPOINT_CONF_THRESH:
            shoulders.append((keypoints[idx]['x'], keypoints[idx]['y']))
    
    for idx in HIP_INDICES:
        if idx < len(keypoints) and keypoints[idx] and keypoints[idx]['conf'] > KEYPOINT_CONF_THRESH:
            hips.append((keypoints[idx]['x'], keypoints[idx]['y']))
    
    if len(shoulders) == 0 or len(hips) == 0:
        return None
    
    all_x = [p[0] for p in shoulders + hips]
    all_y = [p[1] for p in shoulders + hips]
    
    left_x = int(min(all_x))
    right_x = int(max(all_x))
    top_y = int(min(all_y))
    bottom_y = int(max(all_y))
    
    width = right_x - left_x
    height = bottom_y - top_y
    pad_x = int(width * 0.1)
    pad_y = int(height * 0.1)
    
    left_x = max(0, left_x - pad_x)
    right_x = min(img_shape[1], right_x + pad_x)
    top_y = max(0, top_y - pad_y)
    bottom_y = min(img_shape[0], bottom_y + pad_y)
    
    return [left_x, top_y, right_x, bottom_y]