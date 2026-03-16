"""
Image preprocessing functions for model input
"""

import cv2
import numpy as np

def preprocess_image(image, target_size):
    """
    Preprocess image for model inference
    
    Args:
        image: Input image (BGR)
        target_size: Target size for model input
    
    Returns:
        tuple: (input_tensor, scale, padding, original_shape)
    """
    h, w = image.shape[:2]
    
    scale = min(target_size / h, target_size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    input_tensor = canvas.astype(np.float32) / 255.0
    input_tensor = np.transpose(input_tensor, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, axis=0)
    
    return input_tensor, scale, (x_offset, y_offset), (h, w)