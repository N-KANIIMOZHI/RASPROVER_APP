"""
Helper utility functions
"""

import numpy as np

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

def apply_nms(detections, iou_threshold=0.45):
    """
    Apply Non-Maximum Suppression to detections
    
    Args:
        detections: List of detection dictionaries with 'bbox' and 'confidence'
        iou_threshold: IoU threshold for suppression
    
    Returns:
        list: Filtered detections
    """
    if len(detections) <= 1:
        return detections
    
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    keep = []
    
    while detections:
        current = detections.pop(0)
        keep.append(current)
        detections = [d for d in detections 
                     if calculate_iou(current['bbox'], d['bbox']) < iou_threshold]
    
    return keep