"""
Main processing pipeline
"""

import cv2
import time
from collections import defaultdict
from pipeline.frame_handler import FrameHandler
from models.loader import load_models
from control.robot_controller import RobotController
from tracking.tracker import BoTSORT
from visualization.drawer import draw_tracked_detections
from config.settings import (
    DETECTION_ENABLE, DISPLAY_DETECTION_SCREEN,
    TRACK_GRACE_SECONDS, TRACK_IOU_THRESHOLD,
    ENABLE_ACTIONS_LOG, ENABLE_INFERENCE_LOG
)

class Pipeline:
    """Main processing pipeline"""
    
    def __init__(self, target_color, inference_logger, actions_logger):
        self.target_color = target_color
        self.inference_logger = inference_logger
        self.actions_logger = actions_logger
        
        # Load models
        self.models = load_models()
        if not self.models:
            raise RuntimeError("Failed to load models")
        
        # Initialize components
        self.controller = RobotController()
        self.frame_handler = FrameHandler(
            models=self.models,
            target_color=target_color,
            inference_logger=inference_logger if ENABLE_INFERENCE_LOG else None
        )
        
        # Initialize trackers
        self.obj_tracker = None
        if DETECTION_ENABLE:
            self.obj_tracker = BoTSORT(
                grace_seconds=TRACK_GRACE_SECONDS, 
                iou_threshold=TRACK_IOU_THRESHOLD
            )
            if ENABLE_ACTIONS_LOG:
                self.obj_tracker.set_logger(actions_logger)
        
        self.pose_tracker = BoTSORT(
            grace_seconds=TRACK_GRACE_SECONDS, 
            iou_threshold=TRACK_IOU_THRESHOLD
        )
        if ENABLE_ACTIONS_LOG:
            self.pose_tracker.set_logger(actions_logger)
        
        # Initialize video capture
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Statistics
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.fps = 0
        self.frame_count = 0
        self.obj_counts = defaultdict(int) if DETECTION_ENABLE else None
        self.pose_counts = {'humans': 0, 'torso': 0, 'matched': 0, 'locked': 0}
        self.last_report_time = time.time()
        self.report_number = 1
        
        # Tracking data
        self.tracking_data = [None, 0.0, 0.0]
        
        # Print configuration
        self._print_config()
    
    def _print_config(self):
        """Print configuration on startup"""
        print(f"\n=== CONFIGURATION ===")
        print(f"Object Detection: {'ENABLED' if DETECTION_ENABLE else 'DISABLED'}")
        print(f"Display Screen: {'ENABLED' if DISPLAY_DETECTION_SCREEN else 'DISABLED'}")
        print(f"Target Color: {self.target_color.upper()}")
        print()
        
        if ENABLE_ACTIONS_LOG and self.actions_logger:
            self.actions_logger.info("=" * 60)
            self.actions_logger.info(f"SESSION STARTED - Target Color: {self.target_color}, Detection: {DETECTION_ENABLE}")
            self.actions_logger.info("=" * 60)
        
        mode_text = "Pose + Detection" if DETECTION_ENABLE else "Pose Only"
        print(f"\n=== Starting {mode_text} with Persistent IDs ===")
        if DISPLAY_DETECTION_SCREEN:
            print("Press 'q' to quit, 's' to save screenshot, 'p' to print status\n")
        else:
            print("Running in headless mode. Press Ctrl+C to stop.\n")
    
    def run(self):
        """Main processing loop"""
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                self.frame_count += 1
                current_time = time.time()
                
                # Process frame
                obj_tracks, pose_tracks, control_cmd = self.frame_handler.process_frame(
                    frame=frame,
                    frame_count=self.frame_count,
                    current_time=current_time,
                    obj_tracker=self.obj_tracker,
                    pose_tracker=self.pose_tracker
                )
                
                # Update statistics
                self._update_statistics(control_cmd)
                
                # Display if enabled
                if DISPLAY_DETECTION_SCREEN:
                    self._display_frame(frame, obj_tracks, pose_tracks, control_cmd)
                
                # Update FPS
                self.fps_counter += 1
                if time.time() - self.fps_start_time >= 1.0:
                    self.fps = self.fps_counter
                    self.fps_counter = 0
                    self.fps_start_time = time.time()
                
                # Periodic reporting
                if current_time - self.last_report_time >= 30.0:
                    self._print_report(obj_tracks, pose_tracks)
                    self.last_report_time = current_time
                    self.report_number += 1
                    
                    # Reset counts
                    if self.obj_counts:
                        self.obj_counts.clear()
                    self.pose_counts = {'humans': 0, 'torso': 0, 'matched': 0, 'locked': 0}
        
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
    
    def _update_statistics(self, control_cmd):
        """Update statistics"""
        if control_cmd and control_cmd.get('best_target'):
            best_target = control_cmd['best_target']
            if best_target.color_lock_active:
                self.pose_counts['locked'] += 1
            if best_target.torso_color_matched:
                self.pose_counts['matched'] += 1
    
    def _display_frame(self, frame, obj_tracks, pose_tracks, control_cmd):
        """Display frame with visualizations"""
        all_tracks = (obj_tracks if obj_tracks else []) + pose_tracks
        frame, matched, locked, obj_count, pose_count = draw_tracked_detections(
            frame, all_tracks, self.target_color, control_cmd
        )
        
        # Add info text
        detection_status = "ON" if DETECTION_ENABLE else "OFF"
        cv2.putText(frame, f"FPS: {self.fps} | Detection: {detection_status}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Tracks: O:{obj_count} P:{pose_count} | Matched:{matched} Locked:{locked}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if self.tracking_data[0] is not None:
            track_display = f"ID:{self.tracking_data[0]} L:{self.tracking_data[1]:.2f}km/h A:{self.tracking_data[2]:.1f}deg/s"
            cv2.putText(frame, track_display, (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.putText(frame, f"Frame: {self.frame_count}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow(f'YOLO Tracking - Detection: {detection_status}', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            raise KeyboardInterrupt
        elif key == ord('s'):
            self._save_screenshot(frame)
        elif key == ord('p'):
            self._print_status()
    
    def _save_screenshot(self, frame):
        """Save screenshot"""
        timestamp = int(time.time())
        filename = f"tracked_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"\nScreenshot saved: {filename}")
        if ENABLE_ACTIONS_LOG and self.actions_logger:
            self.actions_logger.info(f"SCREENSHOT: {filename}")
    
    def _print_status(self):
        """Print current status"""
        print(f"\n\n=== Status ===")
        print(f"Tracking Data: ID={self.tracking_data[0]}, "
              f"Linear={self.tracking_data[1]:.2f}, Angular={self.tracking_data[2]:.1f}")
        print(f"Active IDs: {sorted(self.pose_tracker.tracked_ids)}")
        if self.obj_counts:
            print(f"Object Counts: {dict(self.obj_counts)}")
        print("=" * 30)
    
    def _print_report(self, obj_tracks, pose_tracks):
        """Print 30-second report"""
        processed_frames = self.frame_count if DETECTION_ENABLE else (self.frame_count // 2)
        print(f"\n\n=== 30-Second Report #{self.report_number} ===")
        print(f"Frames: {self.frame_count} | Processed: {processed_frames} | Display FPS: {self.fps:.1f}")
        print(f"Active Tracks - Objects: {len(obj_tracks) if obj_tracks else 0}, Pose: {len(pose_tracks)}")
        print(f"Active IDs: {sorted(self.pose_tracker.tracked_ids) if self.pose_tracker.tracked_ids else 'None'}")
        
        if DETECTION_ENABLE and self.obj_counts:
            print(f"Objects - Chair: {self.obj_counts.get('chair', 0)}, "
                  f"Bottle: {self.obj_counts.get('bottle', 0)}, "
                  f"Cellphone: {self.obj_counts.get('cellphone', 0)}")
        
        print(f"Pose - Humans: {self.pose_counts['humans']}, Torso: {self.pose_counts['torso']}")
        print(f"Color Matched: {self.pose_counts['matched']}, Locked: {self.pose_counts['locked']}")
        print("=" * 50)
        
        if ENABLE_ACTIONS_LOG and self.actions_logger:
            self.actions_logger.info(f"=== 30-Second Report #{self.report_number} ===")
            self.actions_logger.info(f"Frames: {self.frame_count} | Processed: {processed_frames} | Display FPS: {self.fps:.1f}")
            self.actions_logger.info(f"Active Tracks - Objects: {len(obj_tracks) if obj_tracks else 0}, Pose: {len(pose_tracks)}")
            self.actions_logger.info(f"Active IDs: {sorted(self.pose_tracker.tracked_ids) if self.pose_tracker.tracked_ids else 'None'}")
    
    def cleanup(self):
        """Cleanup resources"""
        processed_frames = self.frame_count if DETECTION_ENABLE else (self.frame_count // 2)
        print(f"\n\n=== Final Statistics ===")
        print(f"Total frames: {self.frame_count}")
        print(f"Processed frames: {processed_frames}")
        print(f"Detection was: {'ENABLED' if DETECTION_ENABLE else 'DISABLED'}")
        
        if ENABLE_ACTIONS_LOG and self.actions_logger:
            self.actions_logger.info("=" * 60)
            self.actions_logger.info(f"SESSION ENDED - Total frames: {self.frame_count}, Processed: {processed_frames}")
            self.actions_logger.info("=" * 60)
        
        self.cap.release()
        if DISPLAY_DETECTION_SCREEN:
            cv2.destroyAllWindows()