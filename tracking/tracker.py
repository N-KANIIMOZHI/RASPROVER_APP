"""
BoTSORT tracker implementation with persistent IDs
"""

import time
import numpy as np
from collections import deque
from tracking.kalman_filter import KalmanFilter
from tracking.matching import (
    calculate_iou, SCIPY_AVAILABLE, 
    linear_sum_assignment_wrapper, greedy_matching
)
from config.settings import (
    TRACK_GRACE_SECONDS, TRACK_IOU_THRESHOLD,
    COLOR_LOCK_FRAMES, COLOR_LOCK_THRESHOLD, 
    COLOR_LOCK_GRACE_FRAMES, ENABLE_ACTIONS_LOG
)
from detection.torso_detection import calculate_torso_box
from detection.color_detection import check_torso_color

class Track:
    """Individual track class with state and history"""
    
    def __init__(self, track_id, bbox, confidence, class_id, class_name, frame_time):
        self.track_id = track_id
        self.bbox = bbox
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name
        self.history = deque(maxlen=50)
        self.history.append(bbox)
        
        self.last_seen = frame_time
        self.first_seen = frame_time
        self.hit_count = 1
        self.miss_count = 0
        
        self.kalman = KalmanFilter()
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        self.kalman.init(center)
        
        self.torso_bbox = None
        self.torso_points = None
        self.torso_color_matched = False
        
        self.color_lock_active = False
        self.color_lock_frame_count = 0
        self.color_match_history = deque(maxlen=COLOR_LOCK_FRAMES)
        self.color_match_history.append(False)
        
        self.track_color = self._generate_color(track_id)
        
    def _generate_color(self, track_id):
        """Generate a unique color for this track"""
        np.random.seed(track_id)
        return tuple(np.random.randint(0, 255, 3).tolist())
    
    def update_color_history(self, is_matched, actions_logger=None):
        """Update color matching history and check for lock"""
        self.color_match_history.append(is_matched)
        
        if not self.color_lock_active:
            match_count = sum(self.color_match_history)
            if match_count >= COLOR_LOCK_THRESHOLD:
                self.color_lock_active = True
                self.color_lock_frame_count = 0
                if ENABLE_ACTIONS_LOG and actions_logger:
                    actions_logger.info(f"LOCK: Track {self.track_id} LOCKED ({match_count}/{COLOR_LOCK_FRAMES})")
        
        if self.color_lock_active:
            self.color_lock_frame_count += 1
    
    def should_follow(self):
        """Check if this track should be followed"""
        if self.color_lock_active:
            return True
        else:
            return self.torso_color_matched
    
    def get_follow_priority(self):
        """Get priority for target selection"""
        if self.color_lock_active:
            return 100 + (COLOR_LOCK_GRACE_FRAMES - self.color_lock_frame_count)
        elif self.torso_color_matched:
            return 50
        else:
            return 0
    
    def update(self, bbox, confidence, frame_time, torso_bbox=None, 
               torso_points=None, torso_matched=False, actions_logger=None):
        """Update track with new detection"""
        self.bbox = bbox
        self.confidence = confidence
        self.last_seen = frame_time
        self.hit_count += 1
        self.miss_count = 0
        self.history.append(bbox)
        
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        self.kalman.update(center)
        
        if torso_bbox is not None:
            self.torso_bbox = torso_bbox
        if torso_points is not None:
            self.torso_points = torso_points
        
        self.torso_color_matched = torso_matched
        self.update_color_history(torso_matched, actions_logger)
        
    def predict(self):
        """Predict next position"""
        return self.kalman.predict()
    
    def miss(self, frame_time):
        """Increment miss count"""
        self.miss_count += 1
        
    def is_expired(self, current_time, grace_seconds):
        """Check if track has expired"""
        return (current_time - self.last_seen) > grace_seconds


class BoTSORT:
    """BoTSORT tracker implementation"""
    
    def __init__(self, grace_seconds=TRACK_GRACE_SECONDS, iou_threshold=TRACK_IOU_THRESHOLD):
        self.tracks = []
        self.next_id = 1
        self.grace_seconds = grace_seconds
        self.iou_threshold = iou_threshold
        self.frame_time = time.time()
        self.tracked_ids = set()
        self.actions_logger = None
        
    def set_logger(self, logger):
        """Set actions logger"""
        self.actions_logger = logger
        
    def update(self, detections, frame_time, is_pose_frame=False, frame=None, target_color=None):
        """
        Update tracks with new detections
        
        Args:
            detections: List of detections
            frame_time: Current timestamp
            is_pose_frame: Whether this is a pose frame
            frame: Original frame (for color detection)
            target_color: Target color to track
        
        Returns:
            list: Updated tracks
        """
        self.frame_time = frame_time
        
        if len(detections) == 0:
            for track in self.tracks:
                track.predict()
                track.miss(frame_time)
            self._remove_expired_tracks()
            return self.tracks
        
        for track in self.tracks:
            track.predict()
        
        iou_matrix = self._compute_iou_matrix(self.tracks, detections)
        
        if SCIPY_AVAILABLE and len(self.tracks) > 0 and len(detections) > 0:
            track_indices, detection_indices = linear_sum_assignment_wrapper(-iou_matrix)
            matches = []
            unmatched_tracks = set(range(len(self.tracks)))
            unmatched_detections = set(range(len(detections)))
            
            for t_idx, d_idx in zip(track_indices, detection_indices):
                if iou_matrix[t_idx, d_idx] >= self.iou_threshold:
                    matches.append((t_idx, d_idx))
                    unmatched_tracks.discard(t_idx)
                    unmatched_detections.discard(d_idx)
        else:
            matches, unmatched_tracks, unmatched_detections = greedy_matching(iou_matrix, self.iou_threshold)
        
        for t_idx, d_idx in matches:
            det = detections[d_idx]
            track = self.tracks[t_idx]
            
            if is_pose_frame and frame is not None and target_color is not None:
                torso_bbox = None
                torso_matched = False
                
                if 'keypoints' in det:
                    torso_bbox = calculate_torso_box(det['keypoints'], 
                                                     (det['bbox'][3], det['bbox'][2]))
                    if torso_bbox is not None:
                        torso_matched, _ = check_torso_color(frame, torso_bbox, target_color)
                
                track.update(
                    det['bbox'], 
                    det['confidence'], 
                    frame_time,
                    torso_bbox,
                    det.get('keypoints'),
                    torso_matched,
                    self.actions_logger
                )
            else:
                track.update(det['bbox'], det['confidence'], frame_time)
            
            self.tracked_ids.add(track.track_id)
        
        for d_idx in unmatched_detections:
            det = detections[d_idx]
            new_track = Track(
                self.next_id,
                det['bbox'],
                det['confidence'],
                det['class_id'] if 'class_id' in det else 0,
                det['class_name'],
                frame_time
            )
            
            if is_pose_frame and frame is not None and target_color is not None:
                if 'keypoints' in det:
                    new_track.torso_bbox = calculate_torso_box(det['keypoints'], 
                                                              (det['bbox'][3], det['bbox'][2]))
                    if new_track.torso_bbox is not None:
                        is_match, _ = check_torso_color(frame, new_track.torso_bbox, target_color)
                        new_track.torso_color_matched = is_match
                        new_track.update_color_history(is_match, self.actions_logger)
                    new_track.torso_points = det['keypoints']
            
            self.tracks.append(new_track)
            self.tracked_ids.add(self.next_id)
            self.next_id += 1
        
        for t_idx in unmatched_tracks:
            self.tracks[t_idx].miss(frame_time)
        
        self._remove_expired_tracks()
        return self.tracks
    
    def _compute_iou_matrix(self, tracks, detections):
        """Compute IoU matrix between tracks and detections"""
        iou_matrix = np.zeros((len(tracks), len(detections)))
        for t_idx, track in enumerate(tracks):
            for d_idx, det in enumerate(detections):
                iou = calculate_iou(track.bbox, det['bbox'])
                iou_matrix[t_idx, d_idx] = iou
        return iou_matrix
    
    def _remove_expired_tracks(self):
        """Remove expired tracks"""
        self.tracks = [t for t in self.tracks if not t.is_expired(self.frame_time, self.grace_seconds)]
        self.tracked_ids = set(t.track_id for t in self.tracks)