"""
Kalman Filter implementation for object tracking
"""

import numpy as np

class KalmanFilter:
    """Simple Kalman filter for tracking object center positions"""
    
    def __init__(self):
        self.dt = 1.0
        self.A = np.array([[1, 0, self.dt, 0],
                           [0, 1, 0, self.dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
        self.Q = np.eye(4) * 0.05
        self.R = np.eye(2) * 0.5
        self.P = np.eye(4) * 10
        self.x = None
        
    def init(self, measurement):
        """Initialize filter with first measurement"""
        self.x = np.array([measurement[0], measurement[1], 0, 0]).reshape(4, 1)
        return self.x
        
    def predict(self):
        """Predict next state"""
        if self.x is None:
            return None
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x[:2].flatten()
        
    def update(self, measurement):
        """Update filter with new measurement"""
        if self.x is None:
            return self.init(measurement)
        z = np.array(measurement).reshape(2, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2].flatten()