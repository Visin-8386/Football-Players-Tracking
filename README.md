# Football Players Tracking

A computer vision project for tracking football players and the ball, including tactical view generation using YOLOv11 and advanced tracking algorithms.

## Features
- **Player & Ball Tracking**: Real-time tracking of players and the football using YOLOv11.
- **Ball Detection**: Specialized scripts for analyzing and detecting the ball.
- **Tactical View**: Generation of a 2D tactical bird's-eye view of the pitch.
- **Optimized for Kaggle**: Includes notebooks optimized for Kaggle environments.

## Project Structure
- `track_with_ball_detection.py`: Main script for player and ball tracking.
- `track_with_tactical_view.py`: Script for generating tactical views.
- `track_video.py`: Basic video tracking utility.
- `analyze_dataset_ball.py`: Script for dataset analysis related to ball detection.
- `track_players_yolov11_*.ipynb`: Jupyter notebooks for training and optimization.

## Getting Started
1. Install dependencies:
   ```bash
   pip install ultralytics opencv-python numpy
   ```
2. Run the tracking script:
   ```bash
   python track_with_ball_detection.py
   ```

## Note on Large Files
Large files such as weights (`best.pt`) and processed videos (`.mp4`) are excluded from the repository to keep it lightweight. Please ensure you have the necessary model weights before running the scripts.
