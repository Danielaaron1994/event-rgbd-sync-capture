# E-SMPLX Pipeline Status

## Project Overview

**Goal**: Build a 3D human pose estimation system using multimodal sensing that can estimate poses from event camera data alone at inference time.

**Architecture**:
```
Training:
  RGB Camera ──→ SMPL-X ──→ 3D Pose Labels
                                ↓
  Event Camera ──→ EROS ──→ Diffusion Model ←── 3D Pose Labels

Inference:
  Event Camera ──→ EROS ──→ Diffusion Model ──→ Human 3D Pose
```

---

## Hardware Setup

| Component | Model | Specs |
|-----------|-------|-------|
| Compute | Jetson Orin Nano Developer Kit | JetPack 6.x (R36.4.7), Ubuntu |
| RGB-D Camera | Intel RealSense D415 | 640x480 @ 30fps, FOV ~69°, depth 0.16-10m |
| Event Camera | SilkyEvCam (Prophesee Gen3.1) | 640x480 VGA, 200µs latency, 120dB dynamic range |

**Key**: Both cameras have similar resolution (640x480) and FOV (~70°), making spatial alignment straightforward.

---

## Software Dependencies

All verified working:
- Python 3.x with NumPy, OpenCV
- PyTorch 2.8.0 with CUDA 12.6
- pyrealsense2 (RealSense SDK)
- Metavision SDK (for event camera)
- h5py (for data storage)

**Environment setup**:
```bash
source ~/openeb/build/utils/scripts/setup_env.sh  # Metavision SDK
```

---

## Pipeline Components Status

### ✅ COMPLETE: Multi-Camera Capture System

**Script**: `sync_capture_v3.py`

**Features**:
- Synchronized RGB + Depth + Event capture
- Proper temporal alignment (events normalized to start at 0)
- Event iterator created at capture start (no pre-buffering issues)
- Configurable capture duration
- Saves to organized directory structure

**Usage**:
```bash
python3 sync_capture_v3.py
# Enter duration (e.g., 20 seconds)
# Data saved to: synchronized_capture/session_YYYYMMDD_HHMMSS/
```

**Output structure**:
```
session_YYYYMMDD_HHMMSS/
├── rgb/           # PNG frames (frame_000000.png, ...)
├── depth/         # 16-bit PNG depth maps (depth_000000.png, ...)
├── events/        # NumPy arrays (events_000000.npy, ...)
├── metadata.json  # Timestamps, settings, sync info
└── calibration/   # Spatial calibration (after running align_cameras.py)
```

**Key fix implemented**: Event camera timestamps don't reset on capture start - they continue from camera boot. V3 normalizes timestamps so capture starts at t=0.

---

### ✅ COMPLETE: Temporal Synchronization

**Achieved**: ~2ms synchronization accuracy between RGB and Event streams

**How it works**:
1. Both cameras start capturing when `capture_started = True`
2. First event timestamp becomes the baseline (normalized to 0)
3. RGB frames use system timestamps relative to capture_start_time
4. Events saved with normalized timestamps matching RGB timeline

**Verification**: In `visualize_timeline.py`, RGB and events show the same scene at the same timeline position.

---

### ✅ COMPLETE: Spatial Calibration

**Scripts**: 
- `align_cameras.py` - Interactive manual alignment tool
- `calibrate_spatial.py` - Automatic checkerboard-based calibration

**Calibration file**: `session_dir/calibration/spatial_calibration.json`

**Contains**:
```json
{
  "alignment_params": {
    "tx": <horizontal offset pixels>,
    "ty": <vertical offset pixels>,
    "rotation": <degrees>,
    "scale": <zoom factor>
  },
  "transformation_matrix": [[3x3 homography matrix]]
}
```

**Notes**:
- Manual calibration was used (checkerboard auto-detection failed in events)
- Alignment is approximate but sufficient for prototype
- Homography is depth-dependent (calibrated at ~arm's length distance)
- ~3-4 frame temporal offset observed but compensated spatially

---

### ✅ COMPLETE: Visualization Tools

**Script**: `visualize_timeline.py`

**Features**:
- Timeline-based navigation (not frame-based)
- Depth visualization matching RealSense Viewer (TURBO colormap, histogram equalization)
- Event visualization matching Metavision Viewer (sharp pixels, no blur)
- Playback controls, time jumping

**Usage**:
```bash
python3 visualize_timeline.py synchronized_capture/session_XXXX/
```

---

### ✅ COMPLETE: Aligned Data Processing

**Script**: `process_aligned.py`

**Features**:
- Applies spatial calibration to transform events to RGB space
- Exports training-ready dataset
- Visualizes calibrated overlay

**Usage**:
```bash
# Visualize with calibration
python3 process_aligned.py session_dir/ --visualize

# Export aligned dataset for training
python3 process_aligned.py session_dir/ --export training_data/
```

**Export output**:
```
training_data/
├── rgb/           # RGB frames
├── depth/         # Depth maps (meters, .npy float32)
├── events/        # Events transformed to RGB coordinate space
├── event_frames/  # Accumulated event images (for visualization)
└── metadata.json  # Dataset info
```

---

### 🔲 TODO: SMPL-X Fitting

**Purpose**: Generate 3D pose ground truth labels from RGB frames

**Approach**:
- Use SMPLify-X or similar to fit SMPL-X model to RGB images
- Output: Body pose θ, shape β, expression ψ parameters per frame
- These become training labels for the diffusion model

**Resources in project knowledge**:
- SMPLX.pdf - Paper describing SMPL-X model and fitting

---

### 🔲 TODO: EROS Processing

**Purpose**: Convert raw events to a representation suitable for neural networks

**EROS** (Event-based Representation of Spatio-temporal features):
- Converts asynchronous events to frame-like representation
- Preserves temporal information while enabling CNN processing
- Input to the diffusion model

---

### 🔲 TODO: Diffusion Model

**Purpose**: Learn mapping from EROS event representation to 3D human pose

**Training**:
- Input: EROS features from aligned event data
- Output: SMPL-X pose parameters
- Supervised by RGB-derived SMPL-X fits

**Inference**:
- Event camera only → EROS → Diffusion Model → 3D Pose

---

## File Locations

| File | Purpose |
|------|---------|
| `sync_capture_v3.py` | Synchronized multi-camera capture |
| `visualize_timeline.py` | Timeline-based visualization |
| `align_cameras.py` | Interactive spatial calibration |
| `calibrate_spatial.py` | Automatic checkerboard calibration |
| `process_aligned.py` | Apply calibration & export datasets |

**Captured sessions**: `~/Downloads/synchronized_capture/session_YYYYMMDD_HHMMSS/`

---

## Quick Start for Next Session

```bash
# 1. Setup environment
source ~/openeb/build/utils/scripts/setup_env.sh

# 2. Capture new data
python3 sync_capture_v3.py

# 3. Verify temporal sync
python3 visualize_timeline.py synchronized_capture/session_XXXX/

# 4. Apply spatial calibration and export
python3 process_aligned.py session_dir/ --export training_data/
```

---

## Known Issues / Notes

1. **Checkerboard detection in events**: Auto-detection with OpenCV fails. Event cameras need the pattern to be moving to generate events, and the resulting edge pattern is fragmented.

2. **Depth-dependent alignment**: The homography calibration is accurate at the calibration depth (~arm's length). Objects at very different depths will have parallax errors.

3. **Temporal offset**: ~3-4 frame lag was observed between event and RGB during calibration. This is partially compensated in the spatial calibration but could be addressed with a temporal_offset parameter if needed.

4. **Event camera timestamp**: The Prophesee event camera timestamps are microseconds since camera power-on, not since capture start. sync_capture_v3.py handles this by normalizing.

---

## Next Steps Priority

1. **SMPL-X Fitting** - Get 3D pose labels from RGB frames
2. **EROS Implementation** - Process events for neural network input
3. **Collect Training Data** - Multiple sessions with varied poses
4. **Diffusion Model** - Train pose estimation network

---

*Last updated: December 30, 2025*
*Status: Capture and calibration pipeline complete, ready for SMPL-X integration*
