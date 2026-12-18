# Autonomous Obstacle Avoidance

A Python computer-vision project that uses a standard RGB camera and monocular depth estimation to identify potentially blocked regions and generate simple navigation decisions.

The current implementation uses OpenCV, PyTorch and MiDaS Small. It divides each predicted depth map into left, centre and right regions, classifies those regions using a configurable threshold, and stabilizes the resulting decision across consecutive frames.

> **Project status:** The camera-based depth analysis and decision-generation pipeline is implemented. The current program displays navigation suggestions; it does not send motor commands to a physical robot.

## Features

- Live camera capture through OpenCV.
- Monocular relative-depth estimation with MiDaS Small.
- Automatic CUDA/CPU device selection, with an option to force either device.
- Left, centre and right image-region analysis.
- 75th-percentile regional depth scores.
- Configurable obstacle threshold.
- Navigation suggestions: `FORWARD`, `TURN LEFT`, `TURN RIGHT`, `STOP`.
- Temporal stabilization requiring consecutive matching decisions.
- Coloured depth-map visualization and terminal status output.
- Camera cleanup when the application exits.

## Processing pipeline

```text
RGB camera
    |
    v
OpenCV frame capture
    |
    v
RGB conversion and MiDaS preprocessing
    |
    v
MiDaS Small depth prediction
    |
    v
Depth-map resizing and normalization
    |
    v
LEFT / CENTER / RIGHT region analysis
    |
    v
Threshold-based obstacle classification
    |
    v
Navigation decision
    |
    v
Temporal decision stabilization
    |
    v
Depth visualization and status output
```

## Repository structure

```text
autonomous-obstacle-avoidance/
├── .github/
│   └── PULL_REQUEST_TEMPLATE.md
├── docs/
│   ├── ARCHITECTURE.md
│   └── LIMITATIONS.md
├── src/
│   └── obstacle_avoidance/
│       ├── __init__.py
│       ├── decision.py
│       └── main.py
├── tests/
│   └── test_decision.py
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer.
- A working webcam or compatible camera.
- PyTorch and Torchvision.
- OpenCV.
- NumPy.
- `timm` for model dependencies.
- An NVIDIA driver and CUDA-enabled PyTorch build for NVIDIA GPU acceleration (optional).

An NVIDIA GPU is not mandatory. The application can run on the CPU, although inference may be slower.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/autonomous-obstacle-avoidance.git
cd autonomous-obstacle-avoidance
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install PyTorch

Install a PyTorch build appropriate for your operating system and hardware.

For NVIDIA GPU acceleration, use the official PyTorch installation selector and choose a CUDA-enabled build supported by your driver:

https://pytorch.org/get-started/locally/

For CPU-only use, select the CPU build in the same selector.

### 4. Install project dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

Start with the default camera:

```bash
python -m obstacle_avoidance.main
```

Choose another camera index:

```bash
python -m obstacle_avoidance.main --camera-index 1
```

Force CPU processing:

```bash
python -m obstacle_avoidance.main --device cpu
```

Request CUDA processing:

```bash
python -m obstacle_avoidance.main --device cuda
```

Change the obstacle threshold:

```bash
python -m obstacle_avoidance.main --threshold 0.70
```

Change the number of consecutive matching decisions required:

```bash
python -m obstacle_avoidance.main --history-size 4
```

Press **Q** in the visualization window to exit.

On the first run, PyTorch Hub may download the MiDaS model and its transform definitions. Internet access is required for this initial download.

## Configuration

| Argument | Default | Description |
|---|---:|---|
| `--camera-index` | `0` | OpenCV camera index |
| `--threshold` | `0.65` | Normalized relative-depth threshold |
| `--history-size` | `3` | Consecutive matching decisions required |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |

The threshold is an experimental parameter. Tune it using representative scenes and record false detections and missed obstacles.

## How obstacle decisions work

1. The predicted depth map is normalized to the range 0–1 for the current frame.
2. The image is divided into three vertical regions.
3. The 75th percentile is calculated for each region.
4. A region is marked blocked when its score is greater than the configured threshold.
5. If the centre is clear, the output is `FORWARD`.
6. If the centre and both side regions are blocked, the output is `STOP`.
7. If only one side is blocked, the suggested direction is the opposite side.
8. Otherwise, the side with the lower regional score is selected.
9. A non-stop decision is accepted only after the configured number of consecutive identical decisions. Until then, the stable output remains `STOP`.

## Tests

Run the unit tests with:

```bash
python -m unittest discover -s tests -v
```

The tests cover the decision rules and temporal stabilization. They do not require a camera or model download.

## Important technical notes

- MiDaS estimates **relative depth**, not calibrated distance in metres.
- Per-frame normalization means a threshold such as `0.65` is not a fixed physical-distance boundary.
- The 75th-percentile statistic and threshold require evaluation in different scenes and lighting conditions.
- A clear centre region does not by itself prove that a complete route is safe.
- The current navigation output is advisory. Physical movement requires a separately designed, tested and safety-validated control interface.

See [Architecture](docs/ARCHITECTURE.md) and [Limitations](docs/LIMITATIONS.md) for more detail.

## Roadmap

- [x] Camera capture and frame preprocessing.
- [x] MiDaS Small depth inference.
- [x] Three-region depth analysis.
- [x] Threshold-based obstacle classification.
- [x] Rule-based navigation suggestions.
- [x] Temporal decision stabilization.
- [ ] Evaluate thresholds across a documented test set.
- [ ] Add quantitative evaluation for false positives and false negatives.
- [ ] Integrate a separately tested robot-control interface.
- [ ] Develop ROS 2 communication and navigation integration.

## Acknowledgements

- [MiDaS](https://github.com/isl-org/MiDaS) for monocular depth-estimation models.
- [PyTorch](https://pytorch.org/) for deep-learning inference.
- [OpenCV](https://opencv.org/) for camera access and image processing.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
