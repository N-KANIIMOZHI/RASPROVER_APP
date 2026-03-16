"""
Drawing and visualization functions
"""

import cv2
import numpy as np
from config.settings import SCREEN_ROWS, TARGET_ROWS
from config.colors import COLORS

def draw_tracked_detections(image, tracks, target_color, controller_cmd=None):
    """
    Draw tracked detections on image
    
    Args:
        image: Input image
        tracks: List of tracks
        target_color: Target color being tracked
        controller_cmd: Controller command dictionary
    
    Returns:
        tuple: (image, matched_count, locked_count, obj_count, pose_count)
    """
    h, w = image.shape[:2]
    matched_count = 0
    locked_count = 0
    obj_count = 0
    pose_count = 0
    row_height = h / SCREEN_ROWS
    
    # Draw row divisions
    for i in range(1, SCREEN_ROWS):
        y = int(i * row_height)
        cv2.line(image, (0, y), (w, y), (100, 100, 100), 1)
        cv2.putText(image, f"Row {i-SCREEN_ROWS//2}", (5, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)
    
    # Draw center line
    cv2.line(image, (w//2, 0), (w//2, h), (0, 255, 0), 2)
    
    # Draw target zone
    target_top = int(TARGET_ROWS * row_height - 2 * row_height)
    target_bottom = int(TARGET_ROWS * row_height)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, target_top), (w, target_bottom), (0, 255, 0), -1)
    cv2.addWeighted(overlay, 0.1, image, 0.9, 0, image)
    cv2.rectangle(image, (0, target_top), (w, target_bottom), (0, 255, 0), 1)
    
    # Draw tracks
    for track in tracks:
        bbox = track.bbox
        track_id = track.track_id
        class_name = track.class_name
        confidence = track.confidence
        
        # Count by class
        if class_name == 'person':
            pose_count += 1
        else:
            obj_count += 1
        
        # Determine color
        if class_name == 'person':
            if track.color_lock_active:
                color = COLORS['torso_locked']
                locked_count += 1
                matched_count += 1
            elif track.torso_color_matched:
                color = COLORS['person']
                matched_count += 1
            else:
                color = track.track_color
        else:
            color = COLORS.get(class_name, (255, 255, 255))
        
        # Draw bounding box
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        
        # Draw label
        label = f"ID:{track_id} {class_name}: {confidence:.2f}"
        if class_name == 'person':
            if track.color_lock_active:
                label += f" 🔒{target_color}"
            elif track.torso_color_matched:
                label += f" ✓{target_color}"
        
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        
        cv2.rectangle(image, 
                     (bbox[0], bbox[1] - label_size[1] - 10),
                     (bbox[0] + label_size[0], bbox[1]),
                     color, -1)
        
        cv2.putText(image, label, (bbox[0], bbox[1] - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Draw torso if available
        if track.torso_bbox is not None and class_name == 'person':
            torso = track.torso_bbox
            
            if track.color_lock_active:
                torso_color = COLORS['torso_locked']
            elif track.torso_color_matched:
                torso_color = COLORS['torso_matched']
            else:
                torso_color = COLORS['torso']
            
            cv2.rectangle(image, (torso[0], torso[1]), (torso[2], torso[3]), 
                         torso_color, 2)
            
            torso_label = f"torso-{track_id}"
            if track.color_lock_active:
                torso_label += f" 🔒"
            elif track.torso_color_matched:
                torso_label += f" ✓"
            
            cv2.putText(image, torso_label, (torso[0], torso[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, torso_color, 2)
    
    # Draw controller info
    if controller_cmd:
        info_y = 150
        info_x = 10
        
        overlay = image.copy()
        cv2.rectangle(overlay, (5, info_y-20), (350, info_y+100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)
        
        cv2.putText(image, f"Linear: {controller_cmd['linear_speed_kmh']:.2f} km/hr", 
                   (info_x, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f"Angular: {controller_cmd['angular_speed_degs']:.1f} deg/s", 
                   (info_x, info_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f"Action: {controller_cmd['action']}", 
                   (info_x, info_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f"Rows: {controller_cmd['rows_occupied']:.2f}/6", 
                   (info_x, info_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return image, matched_count, locked_count, obj_count, pose_count