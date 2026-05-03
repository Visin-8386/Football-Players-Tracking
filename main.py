import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from src.detector import FootballDetector
from src.classifier import TeamClassifier
from src.visualizer import Visualizer
from src.calibrator import PitchCalibrator

def process_video(video_path, model_path, pitch_model_path, output_path):
    # Initialize components
    detector = FootballDetector(model_path)
    classifier = TeamClassifier()
    visualizer = Visualizer()
    calibrator = PitchCalibrator(pitch_model_path)
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Video writer setup
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_w = width + visualizer.field_width
    out_h = max(height, visualizer.field_height)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))
    
    print(f"Processing {video_path}...")
    
    for _ in tqdm(range(total_frames)):
        success, frame = cap.read()
        if not success: break
        
        # 1. Detection & Tracking
        boxes = detector.detect_and_track(frame)
        player_boxes, ball_boxes = detector.get_player_and_ball_boxes(boxes)
        
        # 2. Pitch Calibration (Homography)
        H = calibrator.get_homography(frame)
        
        # 3. Classifier Initialization (if needed)
        if not classifier.initialized and len(player_boxes) >= 5:
            p_coords = [b.xyxy[0].cpu().numpy().astype(int) for b in player_boxes]
            classifier.fit(frame, p_coords)
            
        # 4. Prepare data for Visualizer
        players_info = []
        for b in player_boxes:
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
            track_id = int(b.id[0]) if hasattr(b, 'id') and b.id is not None else None
            team = classifier.predict(frame, (x1, y1, x2, y2))
            # Use feet position (bottom center of box) for better accuracy
            feet_pos = ((x1+x2)/2, y2) 
            players_info.append({'pos': feet_pos, 'team': team, 'id': track_id})
            
        ball_pos = None
        if ball_boxes:
            bx1, by1, bx2, by2 = ball_boxes[0].xyxy[0].cpu().numpy().astype(int)
            ball_pos = ((bx1+bx2)/2, (by1+by2)/2)
            
        # 5. Visualization
        annotated_frame = visualizer.draw_boxes(frame, boxes, classifier)
        tactical_view = visualizer.draw_tactical_view(players_info, ball_pos, (width, height), H=H)
        
        # Combine
        combined = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        combined[:height, :width] = annotated_frame
        y_off = (out_h - visualizer.field_height) // 2
        combined[y_off:y_off+visualizer.field_height, width:] = tactical_view
        
        writer.write(combined)
        
    cap.release()
    writer.release()
    print(f"Finished! Saved to {output_path}")

if __name__ == "__main__":
    # Example usage
    DATA_DIR = Path("data")
    MODEL = DATA_DIR / "models" / "best.pt"
    PITCH_MODEL = DATA_DIR / "models" / "pitch_keypoints.pt"
    VIDEO = DATA_DIR / "samples" / "08fd33_4.mp4"
    OUTPUT = DATA_DIR / "samples" / "output_tactical_pro.mp4"
    
    if MODEL.exists() and VIDEO.exists() and PITCH_MODEL.exists():
        process_video(VIDEO, MODEL, PITCH_MODEL, OUTPUT)
    else:
        print("Required models or video not found in 'data/' directory.")
