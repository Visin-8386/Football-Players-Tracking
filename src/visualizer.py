import cv2
import numpy as np

# Global constants for colors
TEAM1_COLOR = (255, 0, 0)      # Blue
TEAM2_COLOR = (0, 0, 255)      # Red
BALL_COLOR = (0, 255, 255)     # Cyan
REFEREE_COLOR = (255, 255, 255) # White
UNKNOWN_COLOR = (128, 128, 128) # Gray

class Visualizer:
    def __init__(self, field_width=400, field_height=600):
        self.field_width = field_width
        self.field_height = field_height
        self.field_template = self._create_field_template()

    def _create_field_template(self):
        field = np.ones((self.field_height, self.field_width, 3), dtype=np.uint8) * 34
        margin = 20
        cv2.rectangle(field, (margin, margin), (self.field_width-margin, self.field_height-margin), (255, 255, 255), 2)
        cv2.line(field, (margin, self.field_height//2), (self.field_width-margin, self.field_height//2), (255, 255, 255), 2)
        cv2.circle(field, (self.field_width//2, self.field_height//2), 50, (255, 255, 255), 2)
        return field

    def draw_tactical_view(self, players_info, ball_pos, frame_size):
        field = self.field_template.copy()
        fw, fh = frame_size
        
        # Draw players
        for p in players_info:
            fx, fy = self.normalize_pos(p['pos'], fw, fh)
            color = self.get_color_by_team(p['team'])
            radius = 8 if p['team'] != 2 else 6
            cv2.circle(field, (int(fx), int(fy)), radius, color, -1)
            cv2.circle(field, (int(fx), int(fy)), radius, (0, 0, 0), 1)
            if p['id'] is not None and p['team'] != 2:
                cv2.putText(field, str(p['id']), (int(fx)-6, int(fy)+4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        # Draw ball
        if ball_pos:
            bx, by = self.normalize_pos(ball_pos, fw, fh)
            cv2.circle(field, (int(bx), int(by)), 6, BALL_COLOR, -1)
            cv2.circle(field, (int(bx), int(by)), 6, (255, 255, 255), 1)
            
        return field

    def normalize_pos(self, pos, fw, fh):
        margin = 20
        usable_w = self.field_width - 2 * margin
        usable_h = self.field_height - 2 * margin
        nx = (pos[0] / fw) * usable_w + margin
        ny = (pos[1] / fh) * usable_h + margin
        return nx, ny

    def get_color_by_team(self, team):
        if team == 0: return TEAM1_COLOR
        if team == 1: return TEAM2_COLOR
        if team == 2: return REFEREE_COLOR
        return UNKNOWN_COLOR

    def draw_boxes(self, frame, boxes, classifier):
        annotated = frame.copy()
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0].cpu().numpy())
            
            if cls_id == 0: # Ball
                color = BALL_COLOR
                label = "Ball"
            else: # Player
                team = classifier.predict(frame, (x1, y1, x2, y2))
                color = self.get_color_by_team(team)
                label = f"Team{team+1}" if team < 2 else "Referee" if team == 2 else "Player"
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            if hasattr(box, 'id') and box.id is not None:
                label += f" ID:{int(box.id[0])}"
            
            cv2.putText(annotated, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return annotated
