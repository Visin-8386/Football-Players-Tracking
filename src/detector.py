import cv2
import numpy as np
from ultralytics import YOLO

class FootballDetector:
    def __init__(self, model_path, conf_threshold=0.25):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.class_names = {0: "football", 1: "player"}

    def detect_and_track(self, frame, tracker='botsort.yaml'):
        results = self.model.track(
            frame,
            conf=self.conf_threshold,
            persist=True,
            tracker=tracker,
            verbose=False
        )
        return results[0].boxes if len(results) > 0 else []

    def get_player_and_ball_boxes(self, boxes):
        ball_boxes = []
        player_boxes = []
        
        for box in boxes:
            cls_id = int(box.cls[0].cpu().numpy())
            if cls_id == 0:
                ball_boxes.append(box)
            elif cls_id == 1:
                player_boxes.append(box)
                
        return player_boxes, ball_boxes
