import cv2
import numpy as np
from ultralytics import YOLO

class PitchCalibrator:
    """Handles pitch keypoint detection and Homography calculation."""
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        # Standard FIFA pitch dimensions (meters)
        self.PITCH_WIDTH = 105
        self.PITCH_HEIGHT = 68
        
        # Mapping for SoccerNet-style 29 keypoints (Target coordinates in meters)
        # This is a simplified version of the mapping. In a real scenario, 
        # you'd map each of the 29 indices to its precise (x, y) in meters.
        self.standard_points_meters = self._get_standard_points()

    def _get_standard_points(self):
        """Returns the 2D coordinates (in meters) for the 29 standard pitch keypoints."""
        # Note: (0,0) is top-left of the pitch.
        # This mapping is based on the SoccerNet calibration standard.
        w, h = self.PITCH_WIDTH, self.PITCH_HEIGHT
        pts = {}
        # Corners
        pts[0] = (0, 0)      # Top-left
        pts[1] = (w, 0)      # Top-right
        pts[2] = (w, h)      # Bottom-right
        pts[3] = (0, h)      # Bottom-left
        
        # Penalty areas (simplified)
        pts[4] = (16.5, 13.85)
        pts[5] = (16.5, h - 13.85)
        pts[6] = (w - 16.5, 13.85)
        pts[7] = (w - 16.5, h - 13.85)
        
        # Midfield
        pts[20] = (w / 2, 0) # Middle top
        pts[21] = (w / 2, h) # Middle bottom
        pts[22] = (w / 2, h / 2) # Center spot
        
        # ... Add more points as needed for the 29-point model ...
        return pts

    def get_homography(self, frame):
        """Detects keypoints and calculates the Homography matrix H."""
        results = self.model(frame, conf=0.5, verbose=False)
        if not results or len(results[0].keypoints) == 0:
            return None

        # Get detected keypoints in pixels
        kpts_pixel = results[0].keypoints.xy.cpu().numpy()[0] # Shape: (29, 2)
        conf = results[0].keypoints.conf.cpu().numpy()[0]    # Shape: (29,)

        src_pts = [] # Video pixels
        dst_pts = [] # Real world meters

        for i, (px, py) in enumerate(kpts_pixel):
            if conf[i] > 0.5 and i in self.standard_points_meters:
                src_pts.append([px, py])
                dst_pts.append(self.standard_points_meters[i])

        if len(src_pts) >= 4:
            src_pts = np.array(src_pts).reshape(-1, 1, 2)
            dst_pts = np.array(dst_pts).reshape(-1, 1, 2)
            H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            return H
        return None

    def transform_point(self, point, H):
        """Transforms a point from video pixels to pitch meters."""
        if H is None: return None
        pt = np.array([point[0], point[1], 1.0]).reshape(3, 1)
        res = np.dot(H, pt)
        return (res[0][0] / res[2][0], res[1][0] / res[2][0])
