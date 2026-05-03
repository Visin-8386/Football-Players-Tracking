"""
Track football players with OPTIMIZED BALL DETECTION
Uses lower confidence threshold for ball detection
"""
import cv2
import numpy as np
import time
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

# === Paths ===
MODEL_PATH = Path(r"D:\Football-Players-Tracking-main\best.pt")
VIDEO_PATH = Path(r"D:\Football-Players-Tracking-main\video.mp4\video.mp4")
OUTPUT_PATH = Path(r"D:\Football-Players-Tracking-main\tracked_with_ball.mp4")

# === Config ===
PLAYER_CONF = 0.25      # Confidence cho cầu thủ (bình thường)
BALL_CONF = 0.10        # Confidence cho bóng (THẤP HƠN để detect dễ hơn)
TRACKER = 'botsort.yaml'

# === Classes & Colors ===
CLASS_NAMES = {0: "football", 1: "player"}
CLASS_COLORS = {
    "football": (0, 255, 255),    # Cyan - bóng (nổi bật)
    "player": (0, 0, 255)          # Red - cầu thủ
}

def filter_detections(boxes, class_names):
    """Filter detections với confidence khác nhau cho ball vs player"""
    filtered_boxes = []
    
    for box in boxes:
        cls_id = int(box.cls[0].cpu().numpy())
        cls_name = class_names.get(cls_id, "unknown")
        conf = float(box.conf[0].cpu().numpy())
        
        # Apply different thresholds
        if cls_name == "football":
            if conf >= BALL_CONF:  # Lower threshold for ball
                filtered_boxes.append(box)
        else:  # player
            if conf >= PLAYER_CONF:
                filtered_boxes.append(box)
    
    return filtered_boxes

def draw_detections(frame, boxes, class_names, colors):
    """Draw bounding boxes with enhanced ball visualization"""
    annotated = frame.copy()
    
    if boxes is None or len(boxes) == 0:
        return annotated
    
    # Draw players first, then ball on top
    ball_boxes = []
    player_boxes = []
    
    for box in boxes:
        cls_id = int(box.cls[0].cpu().numpy())
        cls_name = class_names.get(cls_id, "unknown")
        
        if cls_name == "football":
            ball_boxes.append(box)
        else:
            player_boxes.append(box)
    
    # Draw players
    for box in player_boxes:
        try:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            color = colors["player"]
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            if hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id[0].cpu().numpy())
                label = f"ID:{track_id} Player {conf:.2f}"
            else:
                label = f"Player {conf:.2f}"
            
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1-h-10), (x1+w, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        except:
            continue
    
    # Draw ball with ENHANCED visibility
    for box in ball_boxes:
        try:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            color = colors["football"]
            
            # Thicker box for ball
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Draw crosshair on ball center
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.line(annotated, (cx-10, cy), (cx+10, cy), color, 2)
            cv2.line(annotated, (cx, cy-10), (cx, cy+10), color, 2)
            cv2.circle(annotated, (cx, cy), 5, color, -1)
            
            # Larger label for ball
            if hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id[0].cpu().numpy())
                label = f"BALL ID:{track_id} {conf:.2f}"
            else:
                label = f"BALL {conf:.2f}"
            
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1-h-12), (x1+w, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        except:
            continue
    
    # Draw ball count
    ball_count = len(ball_boxes)
    player_count = len(player_boxes)
    stats_text = f"Players: {player_count} | Balls: {ball_count}"
    cv2.putText(annotated, stats_text, (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    return annotated, ball_count

def main():
    # Validate paths
    if not MODEL_PATH.exists():
        print(f"❌ Model not found: {MODEL_PATH}")
        return
    
    if not VIDEO_PATH.exists():
        print(f"❌ Video not found: {VIDEO_PATH}")
        return
    
    print(f"✅ Model: {MODEL_PATH}")
    print(f"✅ Video: {VIDEO_PATH}")
    print(f"📁 Output: {OUTPUT_PATH}")
    print(f"\n⚙️  Config:")
    print(f"   Player confidence: {PLAYER_CONF}")
    print(f"   Ball confidence: {BALL_CONF} (THẤP HƠN để detect dễ hơn)")
    
    # Load model
    print(f"\n🤖 Loading model...")
    model = YOLO(str(MODEL_PATH))
    print(f"✅ Model loaded!")
    
    # Open video
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 Video Info:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Frames: {total_frames}")
    print(f"   Duration: {total_frames/fps:.1f}s")
    
    # Setup writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, fps, (width, height))
    
    # Process video
    print(f"\n🎯 Tracking with OPTIMIZED BALL DETECTION...")
    frame_count = 0
    ball_detected_count = 0
    start_time = time.time()
    
    with tqdm(total=total_frames, desc="Processing", unit="frame") as pbar:
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            try:
                # Run detection with LOW confidence first
                results = model.track(
                    frame,
                    conf=BALL_CONF,  # Use LOWEST confidence to catch ball
                    persist=True,
                    tracker=TRACKER,
                    verbose=False
                )
                
                # Get all boxes
                all_boxes = results[0].boxes if len(results) > 0 else []
                
                # Filter with class-specific thresholds
                boxes = filter_detections(all_boxes, CLASS_NAMES)
                
                # Annotate
                annotated, ball_count = draw_detections(frame, boxes, CLASS_NAMES, CLASS_COLORS)
                
                if ball_count > 0:
                    ball_detected_count += 1
                
                writer.write(annotated)
                
            except Exception as e:
                print(f"\nWarning: Error on frame {frame_count} - {e}")
                writer.write(frame)
            
            frame_count += 1
            
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed if elapsed > 0 else 0
                ball_pct = (ball_detected_count / frame_count * 100) if frame_count > 0 else 0
                pbar.set_postfix({
                    'FPS': f'{current_fps:.1f}',
                    'Ball%': f'{ball_pct:.1f}%'
                })
            
            pbar.update(1)
    
    # Cleanup
    cap.release()
    writer.release()
    
    # Final stats
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    ball_detection_rate = (ball_detected_count / frame_count * 100) if frame_count > 0 else 0
    
    print(f"\n✅ Complete!")
    print(f"   Frames processed: {frame_count}/{total_frames}")
    print(f"   Time elapsed: {elapsed:.1f}s")
    print(f"   Average FPS: {avg_fps:.1f}")
    print(f"   🏀 Ball detected in: {ball_detected_count}/{frame_count} frames ({ball_detection_rate:.1f}%)")
    print(f"   Output: {OUTPUT_PATH}")
    
    if ball_detection_rate < 10:
        print(f"\n⚠️  WARNING: Ball detection rate rất thấp!")
        print(f"   Nguyên nhân có thể:")
        print(f"   1. Bóng quá nhỏ → Cân nhắc train lại với IMG_SIZE=640")
        print(f"   2. Dataset thiếu ảnh bóng → Cần thêm data")
        print(f"   3. Model chưa học tốt → Train thêm epochs")
        print(f"   4. Bóng bị che khuất nhiều trong video")
    elif ball_detection_rate < 30:
        print(f"\n💡 Ball detection có thể cải thiện bằng:")
        print(f"   • Giảm BALL_CONF xuống 0.05")
        print(f"   • Train lại model với IMG_SIZE=640 thay vì 416")
        print(f"   • Tăng epochs khi training")

if __name__ == "__main__":
    main()
