"""
Analyze dataset to count images with ball detection
"""
from pathlib import Path
from collections import defaultdict

# Paths (adjust for local machine)
DATASET_PATH = Path(r"D:\Football-Players-Tracking-main")

# Try to find dataset
possible_paths = [
    Path(r"D:\Football-Players-Tracking-main"),
    Path("/kaggle/input/football-player-detection-yolov8/football_players_detection/football_players_detection")
]

dataset_root = None
for path in possible_paths:
    if path.exists():
        # Check if it has train/valid structure
        if (path / "train/labels").exists():
            dataset_root = path
            break
        # Maybe it's parent folder
        subpath = path / "football_players_detection/football_players_detection"
        if subpath.exists() and (subpath / "train/labels").exists():
            dataset_root = subpath
            break

if dataset_root is None:
    print("❌ Dataset not found!")
    print("\nPlease provide dataset path:")
    print("Example: /path/to/football_players_detection/football_players_detection")
    exit(1)

print(f"✅ Found dataset: {dataset_root}\n")

# Statistics
stats = {
    'train': {'total': 0, 'with_ball': 0, 'ball_instances': 0, 'player_instances': 0},
    'valid': {'total': 0, 'with_ball': 0, 'ball_instances': 0, 'player_instances': 0},
    'test': {'total': 0, 'with_ball': 0, 'ball_instances': 0, 'player_instances': 0}
}

def analyze_split(split_name):
    """Analyze a data split (train/valid/test)"""
    labels_dir = dataset_root / split_name / "labels"
    
    if not labels_dir.exists():
        print(f"⚠️  {split_name} labels not found")
        return
    
    label_files = list(labels_dir.glob("*.txt"))
    stats[split_name]['total'] = len(label_files)
    
    for label_file in label_files:
        has_ball = False
        
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                
                if class_id == 0:  # football
                    has_ball = True
                    stats[split_name]['ball_instances'] += 1
                elif class_id == 1:  # player
                    stats[split_name]['player_instances'] += 1
        
        if has_ball:
            stats[split_name]['with_ball'] += 1

# Analyze all splits
print("🔍 Analyzing dataset...\n")
for split in ['train', 'valid', 'test']:
    analyze_split(split)

# Print results
print("=" * 80)
print("📊 DATASET ANALYSIS - BALL DETECTION")
print("=" * 80)

total_images = 0
total_with_ball = 0
total_ball_instances = 0
total_player_instances = 0

for split in ['train', 'valid', 'test']:
    s = stats[split]
    if s['total'] == 0:
        continue
    
    total_images += s['total']
    total_with_ball += s['with_ball']
    total_ball_instances += s['ball_instances']
    total_player_instances += s['player_instances']
    
    pct = (s['with_ball'] / s['total'] * 100) if s['total'] > 0 else 0
    avg_balls = (s['ball_instances'] / s['with_ball']) if s['with_ball'] > 0 else 0
    
    print(f"\n{split.upper()}:")
    print(f"  Total images: {s['total']:,}")
    print(f"  Images with ball: {s['with_ball']:,} ({pct:.1f}%)")
    print(f"  Images WITHOUT ball: {s['total'] - s['with_ball']:,} ({100-pct:.1f}%)")
    print(f"  Ball instances: {s['ball_instances']:,} (avg {avg_balls:.2f} per image)")
    print(f"  Player instances: {s['player_instances']:,}")

# Overall statistics
print("\n" + "=" * 80)
print("OVERALL STATISTICS")
print("=" * 80)
overall_pct = (total_with_ball / total_images * 100) if total_images > 0 else 0
print(f"\n📸 Total images: {total_images:,}")
print(f"⚽ Images with ball: {total_with_ball:,} ({overall_pct:.1f}%)")
print(f"❌ Images WITHOUT ball: {total_images - total_with_ball:,} ({100-overall_pct:.1f}%)")
print(f"\n🏀 Ball instances: {total_ball_instances:,}")
print(f"👤 Player instances: {total_player_instances:,}")

# Class imbalance
if total_ball_instances > 0:
    imbalance_ratio = total_player_instances / total_ball_instances
    print(f"\n⚖️  CLASS IMBALANCE:")
    print(f"   Player/Ball ratio: {imbalance_ratio:.1f}:1")
    print(f"   → Players are {imbalance_ratio:.1f}x more common than ball!")

# Analysis & recommendations
print("\n" + "=" * 80)
print("💡 ANALYSIS & RECOMMENDATIONS")
print("=" * 80)

if overall_pct < 50:
    print(f"\n⚠️  WARNING: Only {overall_pct:.1f}% of images have ball!")
    print("   This explains why ball detection is poor.")
    print("\n   Recommendations:")
    print("   1. Use lower confidence threshold for ball (0.05-0.10)")
    print("   2. Train with class weights to balance ball vs player")
    print("   3. Use IMG_SIZE=640 or higher (ball is very small)")
    print("   4. Consider data augmentation focused on ball images")
else:
    print(f"\n✅ Good: {overall_pct:.1f}% of images have ball")

if imbalance_ratio > 10:
    print(f"\n⚠️  SEVERE CLASS IMBALANCE: {imbalance_ratio:.1f}:1")
    print("   Model will be biased towards detecting players")
    print("\n   Solutions:")
    print("   • Use class weights in training")
    print("   • Oversample ball images")
    print("   • Use focal loss for hard examples")

# Expected detection rate
expected_rate = overall_pct * 0.7  # Assume 70% recall
print(f"\n📈 Expected ball detection in video:")
print(f"   ~{expected_rate:.1f}% of frames (with good model)")
print(f"   Current model: likely 30-40% of frames")

print("\n" + "=" * 80)
