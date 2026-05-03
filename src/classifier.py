import cv2
import numpy as np
from sklearn.cluster import KMeans

class TeamClassifier:
    """Classifies players into two teams and identifies referees using 3-cluster KMeans."""
    def __init__(self):
        self.n_clusters = 3
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.cluster_map = {} # Mapping: cluster_idx -> "team1", "team2", "referee"
        self.initialized = False

    def is_green(self, color):
        """Filters out grass color to improve jersey detection."""
        b, g, r = color
        return g > r and g > b and g > 100

    def extract_jersey_color(self, frame, box):
        try:
            x1, y1, x2, y2 = box
            h, w = y2 - y1, x2 - x1
            
            # Crop upper body area
            y_start = max(0, int(y1 + h * 0.2))
            y_end = min(frame.shape[0], int(y1 + h * 0.5))
            x_start = max(0, int(x1 + w * 0.2))
            x_end = min(frame.shape[1], int(x2 - w * 0.2))
            
            jersey_region = frame[y_start:y_end, x_start:x_end]
            if jersey_region.size == 0: return None
            
            pixels = jersey_region.reshape(-1, 3)
            non_green_pixels = np.array([p for p in pixels if not self.is_green(p)])
            
            if len(non_green_pixels) < 10:
                return cv2.mean(jersey_region)[:3]
            
            return np.mean(non_green_pixels, axis=0)
        except:
            return None

    def fit(self, frame, player_boxes):
        colors = []
        for box in player_boxes:
            color = self.extract_jersey_color(frame, box)
            if color is not None: colors.append(color)
        
        if len(colors) >= 5:
            labels = self.kmeans.fit_predict(colors)
            counts = np.bincount(labels, minlength=self.n_clusters)
            sorted_indices = np.argsort(counts) # [fewest, ..., most]
            
            self.cluster_map = {
                sorted_indices[0]: "referee",
                sorted_indices[1]: "team1",
                sorted_indices[2]: "team2"
            }
            self.initialized = True
            return True
        return False

    def predict(self, frame, box):
        if not self.initialized: return -1
        color = self.extract_jersey_color(frame, box)
        if color is None: return -1
        
        cluster_idx = self.kmeans.predict([color])[0]
        role = self.cluster_map.get(cluster_idx)
        
        mapping = {"team1": 0, "team2": 1, "referee": 2}
        return mapping.get(role, -1)
