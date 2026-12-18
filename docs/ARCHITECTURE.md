# Architecture

## Scope

The implemented application processes frames from a standard RGB camera and generates navigation suggestions from monocular relative-depth predictions. It does not issue motor commands.

## Components

### Camera input

OpenCV opens the selected camera index and reads frames continuously. Failed frame reads are handled without passing invalid data to the model.

### Preprocessing

Frames are flipped horizontally to match the original interaction setup, converted from OpenCV BGR to RGB, and passed through the MiDaS Small transform.

### Depth inference

The pretrained MiDaS Small model runs in evaluation mode. The selected device is CUDA when available in automatic mode, otherwise CPU. Model and input tensors are placed on the same device.

The output is resized to the input image dimensions using bicubic interpolation.

### Regional analysis

The depth map is normalized per frame and split into three vertical regions:

- Left: first third of the image.
- Centre: middle third.
- Right: final third.

The 75th percentile of each region is used as its representative score.

### Obstacle classification

Each regional score is compared with the configured threshold. Scores above the threshold are classified as blocked.

### Decision generation

The decision rules prioritize the centre region. If the centre is clear, the suggested decision is forward. If the centre and both sides are blocked, the decision is stop. If one side is blocked, the suggested turn is toward the opposite side. When neither side is blocked, the lower side score is selected.

### Temporal stabilization

A bounded history stores recent non-stop decisions. A decision is accepted only when the history contains the configured number of identical decisions. A raw stop immediately clears the history and produces a stable stop.

### Visualization

OpenCV applies a colour map to the normalized depth image, draws region boundaries and displays regional states and the stabilized decision.

## Data flow

```text
Camera frame (BGR)
       |
       v
Horizontal flip and RGB conversion
       |
       v
MiDaS preprocessing
       |
       v
Depth inference (PyTorch)
       |
       v
Resize + per-frame normalization
       |
       v
Three regional percentile scores
       |
       v
Blocked / clear classification
       |
       v
Rule-based decision + history filter
       |
       v
Console status + OpenCV visualization
```
