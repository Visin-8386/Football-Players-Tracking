# Football Players Tracking System

A professional computer vision application for tracking football players, referees, and the ball using YOLOv11. It features automatic team classification, referee detection, and a real-time tactical bird's-eye view.

## 🚀 Features
- **Modular Architecture**: Clean OOP design for easy extension.
- **Player & Ball Tracking**: High-accuracy tracking using YOLOv11 and BoT-SORT.
- **Smart Team Classification**: Uses 3-cluster KMeans with grass-color filtering to distinguish between Team A, Team B, and Referees.
- **Tactical View**: 2D bird's-eye mapping of the game state.
- **Comprehensive Testing**: Unit tests for core logic.

## 📁 Project Structure
```text
Football-Players-Tracking/
├── src/                  # Core source code
│   ├── detector.py       # YOLO detection & tracking
│   ├── classifier.py     # Team & Referee classification
│   ├── visualizer.py     # Drawing & Tactical view logic
│   └── main.py           # Entry point
├── data/                 # Data storage
│   ├── models/           # YOLO weights (.pt)
│   └── samples/          # Input/Output videos
├── configs/              # Configuration files
├── notebooks/            # Research & development notebooks
├── tests/                # Unit tests (pytest)
├── requirements.txt      # Dependencies
└── main.py               # Main application script
```

## 🛠️ Installation
1. Clone the repository and navigate to the folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 Usage
1. Place your model in `data/models/best.pt`.
2. Place your video in `data/samples/`.
3. Run the main processing script:
   ```bash
   python main.py
   ```

## 🧪 Testing
Run the test suite to ensure everything is working correctly:
```bash
pytest tests/
```

## 📝 Roadmap
- [ ] Implement Ball Interpolation for missing frames.
- [ ] Add Homography-based pitch registration.
- [ ] Integrate Team possession statistics.
