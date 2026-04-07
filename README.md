# Event + RGB-D Synchronized Capture Pipeline

Part of the **E-SMPLX** project: 3D human pose estimation using event cameras and RGB-D sensing.

This module handles synchronized data capture, spatial calibration, and preprocessing of an Intel RealSense D415 (RGB-D) and SilkyEvCam (event camera) — producing aligned multimodal datasets ready for downstream SMPL-X pose fitting.

---

## Hardware Requirements

| Component | Model | Specs |
|-----------|-------|-------|
| Compute | Jetson Orin Nano Developer Kit | JetPack 6.x, Ubuntu, CUDA 12.6 |
| RGB-D Camera | Intel RealSense D415 | 640×480 @ 30fps, FOV ~69° |
| Event Camera | SilkyEvCam (Prophesee Gen3.1) | 640×480 VGA, 200µs latency, 120dB dynamic range |

Both cameras share similar resolution and FOV (~70°), which simplifies spatial alignment.

---

## Software Requirements

- Python 3.10+
- PyTorch 2.8.0 with CUDA 12.6
- pyrealsense2 (Intel RealSense SDK)
- Metavision SDK / OpenEB (Prophesee event camera SDK)
- numpy, opencv-python, matplotlib, h5py

### Install Python dependencies
```bash
pip install numpy opencv-python matplotlib pyrealsense2 h5py
```

### Install RealSense SDK
Follow the official guide: https://github.com/IntelRealSense/librealsense

### Install OpenEB (Metavision SDK)
Follow the official guide: https://github.com/prophesee-ai/openeb

### Activate Metavision SDK (required every session)
```bash
source ~/openeb/build/utils/scripts/setup_env.sh
```

---

## Pipeline Overview

```
Step 0   verify_system.py          Check hardware, drivers, and Python dependencies
   |
Step 1   sync_capture_v3.py        Capture synchronized RGB + Depth + Events
   |
Step 2   visualize_timeline.py     Verify temporal alignment visually
   |
Step 3   align_cameras.py          Interactive spatial calibration (event cam → RGB space)
   |
Step 4   process_aligned.py        Apply calibration and export clean aligned dataset
   |
Output   training_data/            Ready for SMPL-X fitting or EROS processing
```

---

## Usage

### Step 0 — Verify system
```bash
python3 verify_system.py
```
Checks GPU, CUDA, PyTorch, both camera drivers, and all Python dependencies.

### Step 1 — Capture a session
```bash
python3 sync_capture_v3.py
# Enter duration in seconds when prompted (e.g. 10)
# Output saved to: synchronized_capture/session_YYYYMMDD_HHMMSS/
```

Captures RGB frames, depth maps, and event streams simultaneously with ~2ms temporal accuracy. Both cameras run in separate threads; the sync point is a shared `capture_started` flag that discards any pre-buffered events.

### Step 2 — Verify temporal sync
```bash
python3 visualize_timeline.py synchronized_capture/session_XXXX/
```
Displays a timeline showing RGB frame timestamps and event chunk timestamps overlaid. They should overlap cleanly across the full session duration.

You can also browse frames interactively:
```bash
python3 visualize_capture.py synchronized_capture/session_XXXX/
# SPACE = pause, arrow keys = scrub, Q = quit
```

### Step 3 — Spatial calibration
```bash
python3 align_cameras.py synchronized_capture/session_XXXX/
```

Opens an interactive window showing the event camera warped onto the RGB frame. Nudge the alignment until edges match, then save.

**Controls:**
```
W / S          Move up / down
A / D          Move left / right
Q / E          Rotate CCW / CW
Z / X          Scale down / up
V              Toggle overlay ↔ side-by-side view
+ / -          Adjust overlay opacity
C              Auto-detect checkerboard (if available)
Enter          Save calibration
ESC            Quit
```

Calibration is saved to `synchronized_capture/session_XXXX/calibration/spatial_calibration.json`.

> **Note:** Run calibration once per physical hardware setup. Re-use the saved JSON across sessions as long as the cameras are not moved.

### Step 4 — Export aligned dataset
```bash
python3 process_aligned.py synchronized_capture/session_XXXX/ \
    --export training_data/session_XXXX_aligned/
```

Loads the spatial calibration automatically, transforms all event coordinates into RGB camera space, and exports the clean dataset.

Optional flags:
```
--visualize          Preview the aligned overlay before exporting
--frame-step N       Export every N frames (default: 1 = all)
--event-window MS    Event accumulation window in ms (default: 33ms = 1 frame)
--calibration PATH   Manually specify a calibration JSON path
```

---

## Output Structure

```
training_data/session_XXXX_aligned/
├── rgb/                  # PNG frames (640×480, BGR)
├── depth/                # Float32 numpy arrays, values in metres (.npy)
├── events/               # Spatially aligned raw events per frame (.npy)
├── event_frames/         # Accumulated event images aligned to RGB (.png)
└── metadata.json         # Frame count, timestamps, calibration flag, depth scale
```

Each `.npy` event file is a structured numpy array with fields: `x`, `y`, `t` (µs, normalized to 0), `p` (polarity: 0 or 1).

---

## Key Design Decisions

### Temporal synchronization
The Prophesee event camera timestamps count from camera power-on, not from capture start. `sync_capture_v3.py` records the first event timestamp after the capture flag is set and normalizes all subsequent event timestamps relative to that baseline. This produces a timeline that starts at t=0 for both RGB and event streams, with ~2ms alignment accuracy.

### Spatial calibration
Both cameras have similar FOV and resolution, so misalignment is mainly due to physical mounting offset (translation) with minor rotation. `align_cameras.py` computes a 3×3 homography matrix mapping event camera pixel space to RGB pixel space. The homography is depth-dependent — it is most accurate at the calibration distance (roughly arm's length, ~0.5–1.5m).

### Event accumulation
Events are captured in 10ms slices (`event_delta_t=10000µs`). During export, `process_aligned.py` accumulates ~33ms of events per RGB frame (matching the 30fps frame period). This window is configurable via `--event-window`.

---

## Known Limitations

- **Checkerboard auto-calibration** (`C` key in align_cameras.py) rarely succeeds on event data — the pattern needs motion to generate events, and the resulting edge pattern is too fragmented for OpenCV corner detection. Manual alignment is the reliable approach.
- **Depth-dependent alignment** — the homography is accurate at calibration depth. Objects significantly closer or further will show parallax error.
- **Timestamp drift** — over very long captures (>60s), a small drift may accumulate between RGB and event streams. For training data, keep individual sessions under 30 seconds.

---

## Verified Hardware Configuration

Tested and confirmed working on:
- Jetson Orin Nano, JetPack 6.x (R36.4.7), PyTorch 2.8.0, CUDA 12.6
- Intel RealSense D415, firmware 5.17.0.10
- SilkyEvCam (Prophesee Gen3.1), Metavision SDK via OpenEB

---

## Project Context

This preprocessing pipeline is the first stage of **E-SMPLX**, a system for real-time 3D human pose estimation from event cameras. The full pipeline is:

```
[This repo]  Capture + Calibrate + Preprocess
     ↓
     SMPL-X fitting on RGB frames → 3D pose ground truth labels
     ↓
     EROS event preprocessing → frame-like neural network input
     ↓
     Mamba-based diffusion model → 3D human pose from events only
```

---

## Authors

Hamed Fannan — Sheffield Hallam University
