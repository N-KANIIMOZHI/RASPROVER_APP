"""
Frame processing handler
"""

import cv2
import numpy as np
from models.preprocessing import preprocess_image
from models.postprocessing.object_detection import postprocess_obj_output
from models.postprocessing.pose_estimation import postprocess_pose_output
from detection.torso_detection import calculate_torso_box
from config.settings import (
    DETECTION_ENABLE, POSE_INPUT_SIZE, OBJ_INPUT_SIZE,
    ENABLE_INFERENCE_LOG
)

class FrameHandler:
    """Handles processing of individual frames"""
    
    def __init__(self, models, target_color, inference_logger=None):
        self.models = models
        self.target_color = target_color
        self.inference_logger = inference_logger
        
    def process_frame(self, frame, frame_count, current_time, obj_tracker, pose_tracker):
        """
        Process a single frame
        
        Returns:
            tuple: (obj_tracks, pose_tracks, control_cmd)
        """
        # Determine frame type
        is_even_frame = (frame_count % 2 == 0)
        
        if DETECTION_ENABLE:
            process_this_frame = True
            use_pose = is_even_frame
        else:
            process_this_frame = is_even_frame
            use_pose = True
        
        obj_tracks = []
        pose_tracks = pose_tracker.tracks
        
        if process_this_frame:
            if use_pose:
                pose_tracks = self._process_pose_frame(
                    frame, current_time, pose_tracker
                )
                if DETECTION_ENABLE and obj_tracker:
                    obj_tracks = obj_tracker.tracks
            else:
                obj_tracks = self._process_obj_frame(
                    frame, current_time, obj_tracker
                )
                pose_tracks = pose_tracker.tracks
        else:
            # Skip frame
            if ENABLE_INFERENCE_LOG and self.inference_logger:
                self.inference_logger.info(f"Frame {frame_count:4d} (SKIP  ): No inference")
        
        # Select target
        control_cmd = self._select_target(pose_tracks, frame)
        
        return obj_tracks, pose_tracks, control_cmd
    
    def _process_pose_frame(self, frame, current_time, pose_tracker):
        """Process pose estimation frame"""
        # Preprocess
        input_tensor, scale, padding, original_shape = preprocess_image(frame, POSE_INPUT_SIZE)
        
        # Run inference
        model = self.models['pose']
        outputs = model['session'].run(None, {model['input_name']: input_tensor})
        
        # Postprocess
        pose_detections = postprocess_pose_output(outputs, scale, padding, original_shape)
        
        # Update tracker
        pose_tracks = pose_tracker.update(
            pose_detections, current_time,
            is_pose_frame=True, frame=frame,
            target_color=self.target_color
        )
        
        # Log inference
        if ENABLE_INFERENCE_LOG and self.inference_logger:
            self.inference_logger.info(f"POSE: Detections: {len(pose_detections)}")
        
        return pose_tracks
    
    def _process_obj_frame(self, frame, current_time, obj_tracker):
        """Process object detection frame"""
        # Preprocess
        input_tensor, scale, padding, original_shape = preprocess_image(frame, OBJ_INPUT_SIZE)
        
        # Run inference
        model = self.models['obj']
        outputs = model['session'].run(None, {model['input_name']: input_tensor})
        
        # Postprocess
        obj_detections = postprocess_obj_output(outputs, scale, padding, original_shape)
        
        # Update tracker
        obj_tracks = obj_tracker.update(obj_detections, current_time, is_pose_frame=False)
        
        # Log inference
        if ENABLE_INFERENCE_LOG and self.inference_logger:
            self.inference_logger.info(f"OBJECT: Detections: {len(obj_detections)}")
        
        return obj_tracks
    
    def _select_target(self, pose_tracks, frame):
        """Select best target based on color lock priority"""
        people_tracks = [t for t in pose_tracks if t.class_name == 'person']
        people_tracks.sort(key=lambda t: t.get_follow_priority(), reverse=True)
        
        if people_tracks:
            best_target = people_tracks[0]
            if best_target.should_follow():
                from control.robot_controller import RobotController
                controller = RobotController()
                control_cmd = controller.get_control_command(
                    best_target.bbox, frame.shape[1], frame.shape[0]
                )
                control_cmd['best_target'] = best_target
                
                # Print status
                lock_status = "🔒" if best_target.color_lock_active else "✓" if best_target.torso_color_matched else " "
                print(f"\r[ID:{best_target.track_id:3d}{lock_status}] "
                      f"Linear: {control_cmd['linear_speed_kmh']:5.2f} km/hr | "
                      f"Angular: {control_cmd['angular_speed_degs']:6.1f} deg/s | "
                      f"Rows: {control_cmd['rows_occupied']:4.2f}/6 | "
                      f"{control_cmd['action']:15}", end="")
                
                return control_cmd
        
        return None