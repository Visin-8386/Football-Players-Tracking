"""
Track football players with Tactical View (Mini-map)
Shows bird's eye view with team positions and ball
"""
import cv2
import numpy as np
import time
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
from sklearn.cluster import KMeans

# === Paths ===
MODEL_PATH = Path(r"D:\Football-Players-Tracking-main\best.pt")
VIDEO_PATH = Path(r"D:\Football-Players-Tracking-main\08fd33_4.mp4")
OUTPUT_PATH = Path(r"D:\Football-Players-Tracking-main\tracked_tactical_view.mp4")

# === Config ===
CONF_THRESHOLD = 0.25
TRACKER = 'botsort.yaml'

# === Colors ===
TEAM1_COLOR = (255, 0, 0)      # Blue - Đội 1
TEAM2_COLOR = (0, 0, 255)      # Red - Đội 2
BALL_COLOR = (0, 255, 255)     # Cyan - Bóng
UNKNOWN_COLOR = (128, 128, 128) # Gray - Chưa phân loại

# === Tactical View Config ===
FIELD_WIDTH = 400   # Width của mini-map
FIELD_HEIGHT = 600  # Height của mini-map
PLAYER_RADIUS = 8   # Kích thước chấm cầu thủ
BALL_RADIUS = 6     # Kích thước chấm bóng

class TeamClassifier:
    """Phân loại cầu thủ vào 2 đội và tách trọng tài dựa trên màu áo"""
    def __init__(self):
        self.n_clusters = 3  # Team 1, Team 2, và Referee
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.team_colors = []
        self.cluster_map = {} # Mapping từ cluster index sang "team1", "team2", "referee"
        self.initialized = False
    
    def is_green(self, color):
        """Kiểm tra màu có phải là màu cỏ không (để lọc nhiễu)"""
        b, g, r = color
        # Trong BGR, màu cỏ có G cao hơn hẳn R và B
        return g > r and g > b and g > 100

    def extract_jersey_color(self, frame, box):
        """Trích xuất màu áo từ vùng upper body, lọc bỏ màu xanh cỏ"""
        try:
            x1, y1, x2, y2 = box
            h = y2 - y1
            w = x2 - x1
            
            # Lấy vùng upper body (30-60% chiều cao)
            y_start = max(0, int(y1 + h * 0.2))
            y_end = min(frame.shape[0], int(y1 + h * 0.5))
            x_start = max(0, int(x1 + w * 0.2))
            x_end = min(frame.shape[1], int(x2 - w * 0.2))
            
            jersey_region = frame[y_start:y_end, x_start:x_end]
            
            if jersey_region.size == 0:
                return None
            
            # Chuyển sang ảnh phẳng để lọc màu cỏ
            pixels = jersey_region.reshape(-1, 3)
            # Lọc bỏ các pixel quá giống màu xanh cỏ
            non_green_pixels = np.array([p for p in pixels if not self.is_green(p)])
            
            if len(non_green_pixels) < 10: # Nếu quá ít pixel không phải cỏ, lấy trung bình cả vùng
                return cv2.mean(jersey_region)[:3]
            
            return np.mean(non_green_pixels, axis=0)
            
        except:
            return None
    
    def fit(self, frame, player_boxes):
        """Học màu áo từ các detections đầu tiên"""
        colors = []
        for box in player_boxes:
            color = self.extract_jersey_color(frame, box)
            if color is not None:
                colors.append(color)
        
        if len(colors) >= 5: # Cần ít nhất 5 người để phân loại
            labels = self.kmeans.fit_predict(colors)
            self.team_colors = self.kmeans.cluster_centers_
            
            # Đếm số lượng trong mỗi cụm để tìm trọng tài
            counts = np.bincount(labels, minlength=self.n_clusters)
            # Cụm ít người nhất (thường là 1-2 người) là trọng tài
            sorted_indices = np.argsort(counts) # index từ ít đến nhiều
            
            self.cluster_map = {
                sorted_indices[0]: "referee",
                sorted_indices[1]: "team1",
                sorted_indices[2]: "team2"
            }
            
            self.initialized = True
            print(f"✅ Đã phân loại thành công:")
            print(f"   - Referee cluster index: {sorted_indices[0]} ({counts[sorted_indices[0]]} người)")
            print(f"   - Team 1 cluster index: {sorted_indices[1]} ({counts[sorted_indices[1]]} người)")
            print(f"   - Team 2 cluster index: {sorted_indices[2]} ({counts[sorted_indices[2]]} người)")
            return True
        return False
    
    def predict(self, frame, box):
        """Dự đoán loại đối tượng: 0 (Team 1), 1 (Team 2), 2 (Referee), -1 (Unknown)"""
        if not self.initialized:
            return -1
        
        color = self.extract_jersey_color(frame, box)
        if color is None:
            return -1
        
        cluster_idx = self.kmeans.predict([color])[0]
        role = self.cluster_map.get(cluster_idx)
        
        if role == "team1": return 0
        if role == "team2": return 1
        if role == "referee": return 2
        return -1

class TacticalView:
    """Vẽ bản đồ chiến thuật"""
    def __init__(self, width=FIELD_WIDTH, height=FIELD_HEIGHT):
        self.width = width
        self.height = height
        self.field = self.create_field()
    
    def create_field(self):
        """Tạo sân bóng mini"""
        field = np.ones((self.height, self.width, 3), dtype=np.uint8) * 34  # Màu xanh lá đậm
        
        # Viền sân
        cv2.rectangle(field, (20, 20), (self.width-20, self.height-20), (255, 255, 255), 2)
        
        # Vạch giữa sân
        cv2.line(field, (20, self.height//2), (self.width-20, self.height//2), (255, 255, 255), 2)
        
        # Vòng tròn giữa
        cv2.circle(field, (self.width//2, self.height//2), 50, (255, 255, 255), 2)
        cv2.circle(field, (self.width//2, self.height//2), 3, (255, 255, 255), -1)
        
        # Khung thành trên
        goal_w = 80
        cv2.rectangle(field, 
                     ((self.width-goal_w)//2, 20),
                     ((self.width+goal_w)//2, 80),
                     (255, 255, 255), 2)
        
        # Khung thành dưới
        cv2.rectangle(field, 
                     ((self.width-goal_w)//2, self.height-80),
                     ((self.width+goal_w)//2, self.height-20),
                     (255, 255, 255), 2)
        
        return field
    
    def reset(self):
        """Reset về sân trống"""
        return self.field.copy()
    
    def add_player(self, field, x, y, team, track_id=None):
        """Thêm cầu thủ/trọng tài vào bản đồ"""
        # Chọn màu theo đội/vai trò
        if team == 0:
            color = TEAM1_COLOR
        elif team == 1:
            color = TEAM2_COLOR
        elif team == 2:
            color = (255, 255, 255) # White cho trọng tài trên mini-map
        else:
            color = UNKNOWN_COLOR
        
        # Vẽ chấm
        radius = PLAYER_RADIUS if team != 2 else PLAYER_RADIUS - 2
        cv2.circle(field, (int(x), int(y)), radius, color, -1)
        cv2.circle(field, (int(x), int(y)), radius, (0, 0, 0), 1)
        
        # Vẽ ID nếu có
        if track_id is not None and team != 2:
            cv2.putText(field, str(track_id), 
                       (int(x)-6, int(y)+4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    def add_ball(self, field, x, y):
        """Thêm bóng vào bản đồ"""
        cv2.circle(field, (int(x), int(y)), BALL_RADIUS, BALL_COLOR, -1)
        cv2.circle(field, (int(x), int(y)), BALL_RADIUS, (255, 255, 255), 1)

def normalize_position(x, y, frame_width, frame_height, field_width, field_height):
    """Chuyển đổi tọa độ từ frame sang tactical view"""
    # Map từ frame space sang field space
    margin = 20
    field_usable_w = field_width - 2 * margin
    field_usable_h = field_height - 2 * margin
    
    norm_x = (x / frame_width) * field_usable_w + margin
    norm_y = (y / frame_height) * field_usable_h + margin
    
    return norm_x, norm_y

def draw_detections(frame, boxes, class_names, team_classifier):
    """Draw bounding boxes với team colors"""
    annotated = frame.copy()
    
    if boxes is None or len(boxes) == 0:
        return annotated
    
    for box in boxes:
        try:
            # Get coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            
            # Get class
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = class_names.get(cls_id, "unknown")
            conf = float(box.conf[0].cpu().numpy())
            
            # Determine color
            if cls_name == "football":
                color = BALL_COLOR
                label_prefix = "Ball"
            else:  # player
                team = team_classifier.predict(frame, (x1, y1, x2, y2))
                if team == 0:
                    color = TEAM1_COLOR
                    label_prefix = "Team1"
                elif team == 1:
                    color = TEAM2_COLOR
                    label_prefix = "Team2"
                elif team == 2:
                    color = (255, 255, 255) # White cho trọng tài
                    label_prefix = "Referee"
                else:
                    color = UNKNOWN_COLOR
                    label_prefix = "Player"
            
            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            if hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id[0].cpu().numpy())
                label = f"{label_prefix} ID:{track_id} {conf:.2f}"
            else:
                label = f"{label_prefix} {conf:.2f}"
            
            # Draw label
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1-h-10), (x1+w, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        except Exception as e:
            continue
    
    return annotated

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
    
    # Load model
    print(f"\n🤖 Loading model...")
    model = YOLO(str(MODEL_PATH))
    CLASS_NAMES = {0: "football", 1: "player"}
    print(f"✅ Model loaded!")
    
    # Initialize team classifier and tactical view
    team_classifier = TeamClassifier()
    tactical_view = TacticalView()
    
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
    
    # Setup writer - video + tactical view side by side
    output_width = width + FIELD_WIDTH
    output_height = max(height, FIELD_HEIGHT)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, fps, (output_width, output_height))
    
    # Process video
    print(f"\n🎯 Tracking with Tactical View...")
    frame_count = 0
    start_time = time.time()
    teams_initialized = False
    
    with tqdm(total=total_frames, desc="Processing", unit="frame") as pbar:
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            try:
                # Track objects
                results = model.track(
                    frame,
                    conf=CONF_THRESHOLD,
                    persist=True,
                    tracker=TRACKER,
                    verbose=False
                )
                
                boxes = results[0].boxes if len(results) > 0 else []
                
                # Initialize team classifier on first frame with enough players
                if not teams_initialized and len(boxes) >= 4:
                    player_boxes = []
                    for box in boxes:
                        cls_id = int(box.cls[0].cpu().numpy())
                        if cls_id == 1:  # player
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            player_boxes.append((x1, y1, x2, y2))
                    
                    if len(player_boxes) >= 4:
                        teams_initialized = team_classifier.fit(frame, player_boxes)
                
                # Draw detections on video
                annotated_frame = draw_detections(frame, boxes, CLASS_NAMES, team_classifier)
                
                # Create tactical view
                field = tactical_view.reset()
                
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0].cpu().numpy())
                    
                    # Get center position
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    
                    # Normalize to tactical view
                    field_x, field_y = normalize_position(cx, cy, width, height, FIELD_WIDTH, FIELD_HEIGHT)
                    
                    # Get tracking ID
                    track_id = None
                    if hasattr(box, 'id') and box.id is not None:
                        track_id = int(box.id[0].cpu().numpy())
                    
                    # Add to tactical view
                    if cls_id == 0:  # football
                        tactical_view.add_ball(field, field_x, field_y)
                    else:  # player
                        team = team_classifier.predict(frame, (x1, y1, x2, y2))
                        tactical_view.add_player(field, field_x, field_y, team, track_id)
                
                # Add legend
                cv2.putText(field, "Tactical View", (10, 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.circle(field, (20, FIELD_HEIGHT-80), 6, TEAM1_COLOR, -1)
                cv2.putText(field, "Team 1", (30, FIELD_HEIGHT-75), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.circle(field, (20, FIELD_HEIGHT-60), 6, TEAM2_COLOR, -1)
                cv2.putText(field, "Team 2", (30, FIELD_HEIGHT-55), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.circle(field, (20, FIELD_HEIGHT-40), 5, (255, 255, 255), -1)
                cv2.putText(field, "Referee", (30, FIELD_HEIGHT-35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.circle(field, (20, FIELD_HEIGHT-20), 5, BALL_COLOR, -1)
                cv2.putText(field, "Ball", (30, FIELD_HEIGHT-15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Combine video + tactical view
                combined = np.zeros((output_height, output_width, 3), dtype=np.uint8)
                combined[:height, :width] = annotated_frame
                
                # Center tactical view vertically
                field_y_offset = (output_height - FIELD_HEIGHT) // 2
                combined[field_y_offset:field_y_offset+FIELD_HEIGHT, width:width+FIELD_WIDTH] = field
                
                writer.write(combined)
                
            except Exception as e:
                print(f"\nError on frame {frame_count}: {e}")
                # Write original frame on error
                combined = np.zeros((output_height, output_width, 3), dtype=np.uint8)
                combined[:height, :width] = frame
                writer.write(combined)
            
            frame_count += 1
            
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed if elapsed > 0 else 0
                pbar.set_postfix({'FPS': f'{current_fps:.1f}'})
            
            pbar.update(1)
    
    # Cleanup
    cap.release()
    writer.release()
    
    # Final stats
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    
    print(f"\n✅ Complete!")
    print(f"   Frames: {frame_count}/{total_frames}")
    print(f"   Time: {elapsed:.1f}s")
    print(f"   Avg FPS: {avg_fps:.1f}")
    print(f"   Output: {OUTPUT_PATH}")
    print(f"\n🎬 Video gồm:")
    print(f"   • Video gốc với tracking boxes (bên trái)")
    print(f"   • Tactical view - bản đồ chiến thuật (bên phải)")

if __name__ == "__main__":
    main()
