"""
Matching algorithms for object tracking
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

# Check if scipy is available
try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Scipy not available. Using greedy matching for tracking.")

def calculate_iou(bbox1, bbox2):
    """
    Calculate Intersection over Union between two bounding boxes
    
    Args:
        bbox1, bbox2: Bounding boxes in [x1, y1, x2, y2] format
    
    Returns:
        float: IoU value
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0
        
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def linear_sum_assignment_wrapper(cost_matrix):
    """Wrapper for scipy's linear_sum_assignment"""
    return linear_sum_assignment(cost_matrix)

def greedy_matching(iou_matrix, iou_threshold):
    """
    Greedy matching algorithm as fallback when scipy is not available
    
    Args:
        iou_matrix: IoU matrix between tracks and detections
        iou_threshold: Minimum IoU for a match
    
    Returns:
        tuple: (matches, unmatched_tracks, unmatched_detections)
    """
    matches = []
    unmatched_tracks = set(range(iou_matrix.shape[0]))
    unmatched_detections = set(range(iou_matrix.shape[1]))
    
    indices = np.dstack(np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape))[0]
    
    for t_idx, d_idx in indices:
        if t_idx in unmatched_tracks and d_idx in unmatched_detections:
            if iou_matrix[t_idx, d_idx] >= iou_threshold:
                matches.append((t_idx, d_idx))
                unmatched_tracks.remove(t_idx)
                unmatched_detections.remove(d_idx)
    
    return matches, unmatched_tracks, unmatched_detections