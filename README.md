# Object Tracking and Next-Frame Position Prediction (Project 16)

This repository implements an end-to-end pipeline for tracking objects in video and forecasting their future image-plane positions from past motion history. It covers both a modular Python package with a command-line interface and a standalone Google Colab notebook (`dps_lab_de_tai_16_v2.ipynb`).

## Overview

Given one or more input videos (and optional ground-truth annotations), the pipeline runs through four main stages:

1. **Light video stabilization (pre-processing):** estimates global camera shake between consecutive frames using Lucas-Kanade optical flow and RANSAC partial affine fitting, smooths the camera trajectory with a Gaussian filter, and skips warping automatically if the camera is already static. When ground-truth bounding boxes are provided, they are transformed with the same per-frame affine matrix so labels remain pixel-aligned.
2. **Object detection and multi-object tracking:** detects target objects with YOLO11 and tracks them across frames using ByteTrack or OC-SORT, recording the bottom-center anchor `(px, py)` of each bounding box over time.
3. **Kalman track coasting during brief losses:** when an established track temporarily disappears due to occlusion or missed detections, a constant-velocity Kalman filter continues estimating its box for up to a configurable number of frames (stopping immediately if the object leaves the frame). Coasted boxes are drawn as dashed amber boxes on the video and evaluated in a separate table so they do not bias the main predictor comparison.
4. **Multi-horizon position forecasting and evaluation:** compares four motion predictors using past observations only across short-term (`+1, +3, +5` frames) and long-term (`+10, +15, +20` frames) horizons, then exports CSV metrics, plots, overlaid video, and HTML/Markdown reports.

## Technologies and Methods Used

### Core Stack

| Area | Tools / Libraries | Purpose |
|---|---|---|
| Language | Python 3.10+ | Package, CLI tools, unit tests, and Colab notebook |
| Object Detection | Ultralytics YOLO11 (`yolo11m.pt`) | Pretrained COCO detector, replaceable with fine-tuned weights |
| Multi-Object Tracking | ByteTrack (`bytetrack.yaml`), OC-SORT (`ocsort.yaml`), `lap` | Frame-to-frame ID association and optional tracker comparison |
| Computer Vision and Video | OpenCV (`opencv-python`), FFmpeg (optional) | Stabilization, video I/O, Kalman filtering, overlay rendering, H.264 conversion |
| Numerical Processing | NumPy, Pandas | Least-squares fitting, EKF updates, segmentation, CSV summaries |
| Visualization | Matplotlib | Error curves, motion breakdown, noise sensitivity, 2D trajectories |

### Prediction Models

All four models share the exact same measured past window (`history_window = 10` frames) at each forecast origin with no look-ahead leakage:

1. **Linear Regression (degree-1 OLS):** fits `x(t)` and `y(t)` linearly over recent past frames centered at the current frame.
2. **Polynomial Regression (degree-2 OLS):** fits a quadratic curve to capture longitudinal acceleration and deceleration, illustrating the trade-off between acceleration modeling and noise amplification at longer horizons.
3. **Kalman Filter (Constant Velocity):** 4-state linear filter `[x, y, vx, vy]` handling variable frame intervals across short tracking gaps.
4. **EKF CTRV (Constant Turn Rate and Velocity):** 5-state nonlinear filter `[x, y, speed, heading, turn_rate]` on the image plane with an analytic Jacobian, continuous midpoint/sinc transition near zero turn rate, and Joseph-form covariance updates.

### Evaluation Coverage

- **Accuracy metrics:** coordinate MAE, Mean Euclidean Error, 2D RMSE, P95 Euclidean Error, and diagonal-normalized error (`%` of frame diagonal for fair cross-resolution comparison).
- **Short-term vs long-term:** paired origins across all horizons, summarized both per horizon and by regime (`short_term` vs `long_term`).
- **Motion changes:** automatic or annotated stratification into `steady`, `turn`, `speed_change`, `turn_and_speed_change`, and `slow_or_stopped`.
- **Tracking noise analysis:** real tracker localization error against ground truth, paired clean-GT-history vs tracker-history ablation, synthetic Gaussian coordinate jitter (`sigma = 0, 1, 3, 5` px), occlusion breakdown (`0` vs `1`), tracking gaps, ID switches, and optional ByteTrack vs OC-SORT comparison.
- **Public vs real-world and calibration:** cohort comparison between public data (`public_test`) and group-recorded videos (`group_test`), plus cohort-balanced calibration of Kalman Filter and EKF CTRV parameters comparing `default_uncalibrated`, `public_only`, and `public_plus_group_added`.
- **Optional studies:** base vs fine-tuned YOLO weights comparison, resolution and frame-rate ablation, and single-track detailed inspection.

## Repository Structure

```text
.
├── README.md
├── Project 261.pdf
├── dps_lab_de_tai_16_v2.ipynb         Standalone Google Colab notebook
├── pyproject.toml
├── requirements.txt
├── examples/
│   ├── manifest.example.csv           Sample cohort assignment file
│   └── annotations.example.csv        Sample custom CSV ground-truth labels
├── src/dps_project16/
│   ├── config.py                      Constants, Config dataclass, validation
│   ├── utils.py                       File discovery, hashing, device selection, FFmpeg
│   ├── preprocessing.py               Optical-flow light stabilization and label warping
│   ├── coasting.py                    Kalman track coasting and separate coasting metrics
│   ├── predictors.py                  Linear, Polynomial, Kalman CV, and EKF CTRV models
│   ├── labels.py                      Manifest, UA-DETRAC XML, CSV annotations, IoU matching
│   ├── evaluation.py                  Track segmentation, motion classification, metrics
│   ├── reporting.py                   Plots, CSV exports, HTML/Markdown reports, single-track view
│   ├── calibration.py                 Cohort-balanced Kalman/EKF parameter tuning
│   ├── pipeline.py                    Video loop, batch runs, tracker and weight comparisons
│   ├── ablation.py                    Resolution and FPS sensitivity study
│   └── cli.py                         Command-line interface
├── scripts/
│   ├── run_experiment.py              Direct CLI runner without editable install
│   └── inspect_track.py               Extract tables and 5 plots for a single track_id
├── tests/
│   └── test_core.py                   Unit tests
├── video_input/                       Place input videos, manifest.csv, and labels here
├── video_output/
└── results/                           Default output folder for experiment runs
```

## Input Data Setup

Put your videos and optional metadata files into `video_input/` (or a Google Drive folder when using Colab):

1. **Videos:** supported formats are `.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v`, and `.webm`. Each video should have a unique filename stem, and `manifest` is reserved.
2. **Cohort file `manifest.csv` (optional):** see `examples/manifest.example.csv`. Assign each video to one of `public_calibration`, `public_test`, `group_added`, or `group_test`:
   ```csv
   video,cohort
   MVI_20011.mp4,public_calibration
   MVI_20012.mp4,public_test
   group_street_01.mp4,group_added
   group_street_02.mp4,group_test
   ```
3. **Ground-truth labels (optional):** place an annotation file with the same stem next to its video:
   - **UA-DETRAC XML:** `<video_stem>.xml` (parsed automatically including `occluded = 0` or `1`).
   - **Custom CSV:** `<video_stem>.csv` (see `examples/annotations.example.csv`) with required columns `frame,object_id,x1,y1,x2,y2` (0-indexed frames) and optional `motion` and `occluded`.
   - Videos without an annotation file still run and are evaluated in `tracker_proxy` mode.

## Usage Guide

### Option 1: Local or Server CLI

#### 1. Install dependencies

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
# Optional editable install to expose the `dps-track` command
pip install -e .
```

Installing `ffmpeg` on your `PATH` is recommended so output videos convert automatically to browser-playable H.264. Without FFmpeg, `prediction_mp4v.mp4` is still saved and playable in VLC.

#### 2. Run a standard batch experiment

```bash
python scripts/run_experiment.py --input video_input --output results
```

Or after `pip install -e .`:

```bash
dps-track --input video_input --output results
```

#### 3. Common experiment options

```bash
# Compare ByteTrack vs OC-SORT on the same input folder
python scripts/run_experiment.py --input video_input --output results --compare-trackers

# Compare base YOLO weights against fine-tuned weights
python scripts/run_experiment.py --input video_input --output results --fine-tuned-weights path/to/best.pt

# Run resolution (1.0x, 0.75x, 0.5x) and FPS (1x, 1/2x, 1/3x) ablation on one video
python scripts/run_experiment.py --input video_input --output results --env-ablation

# Track multiple COCO classes (2=car, 3=motorcycle, 0=person, 32=sports ball)
python scripts/run_experiment.py --input video_input --output results --classes 2 3

# Customize stabilization, Kalman coasting, horizons, and overlay appearance
python scripts/run_experiment.py --input video_input --output results \
    --horizons 1 3 5 10 15 20 \
    --trail-length 45 \
    --line-thickness 1 \
    --min-display-speed 1.0 \
    --max-coast-frames 8 \
    --coast-min-hits 5 \
    --stabilize-radius 15

# Disable stabilization or Kalman coasting for controlled comparisons
python scripts/run_experiment.py --input video_input --output results --no-stabilize --no-kalman-coast
```

Check all available flags with:

```bash
python scripts/run_experiment.py --help
```

#### 4. Inspect and plot a single vehicle ID

Once a run finishes, you can extract full tables and 5 plots (`error_by_horizon`, `noise_sensitivity`, `error_by_motion`, `trajectory_2d`, `error_over_time`) for one specific `track_id` without re-running YOLO:

```bash
python scripts/inspect_track.py --bundle results/run_.../video_xxx --list
python scripts/inspect_track.py --bundle results/run_.../video_xxx --track-id 5
```

### Option 2: Google Colab Notebook

1. Open `dps_lab_de_tai_16_v2.ipynb` in Google Colab and select a GPU runtime (T4 or A100).
2. Run the install, import, and config cells. Adjust `CONFIG = Config(...)` or the run flags (`COMPARE_TRACKERS`, `FINE_TUNED_WEIGHTS`, `RUN_ENVIRONMENTAL_ABLATION`) in the config cell if needed.
3. In the input cell, choose `INPUT_MODE = 'upload'` for browser upload or `INPUT_MODE = 'drive'` (recommended for large videos and XML files) and set `DRIVE_INPUT_DIR`.
4. Run the remaining cells to process all videos, inspect per-video reports in `view`, inspect a single vehicle in `inspect-track` by setting `TARGET_TRACK_ID`, and download the full output folder as a `.zip` archive.

## Outputs

Each run writes to `results/run_YYYYMMDD_HHMMSS_<id>/`:

### Batch-level files

- `index.html`: overview page linking all video reports, CSV summaries, and batch plots.
- `batch_status.csv`, `batch_metrics.csv`: per-video run status and metrics.
- `comparison_by_source.csv`, `comparison_by_source_regime.csv`, `plots/comparison_by_source.png`: comparison across `public_test` and `group_test`.
- `calibration_grid.csv`, `calibration_before_after.csv`, `plots/calibration_before_after.png`: parameter search and held-out comparison across `default_uncalibrated`, `public_only`, and `public_plus_group_added`.
- `tracker_comparison.csv` / `tracker_paired_forecasts.csv` or `weights_comparison.csv` / `weights_paired_forecasts.csv` when running comparison modes.
- `resolution_fps_study.csv` and `resolution_fps_study.png` when running `--env-ablation`.

### Per-video bundle (`video_<name>_<hash>/`)

- `report.html`, `report.md`, `config.json`: full summary report and run metadata.
- `prediction.mp4` (or `prediction_mp4v.mp4`): annotated video showing green tracked boxes, dashed amber Kalman-coasted boxes during brief losses, cyan/amber history trails, and thin 1 px forecast arrows (Red: Linear, Blue: Polynomial, Orange: Kalman, Magenta: EKF, hidden when speed is near zero).
- `preprocessed_stabilized.mp4`, `tables/stabilization_motion.csv`, `plots/stabilization_trajectory.png` when stabilization is applied.
- `tables/summary_pooled.csv` and `plots/error_by_horizon.png`: errors across all horizons.
- `tables/summary_horizon_regime.csv`: short-term vs long-term error breakdown.
- `tables/summary_by_motion.csv` and `plots/error_by_motion.png`: errors by motion category.
- `tables/summary_by_noise.csv` and `plots/noise_sensitivity.png`: sensitivity to synthetic coordinate noise.
- `tables/tracking_localization_error.csv`, `tables/summary_tracking_noise_ablation.csv`, and `plots/tracking_noise_ablation.png`: real tracker localization noise and clean-GT vs tracker-history ablation.
- `tables/kalman_coasting_observations.csv`, `tables/kalman_coasting_summary.csv`, and `plots/kalman_coasting_error.png`: separate evaluation of Kalman coasting by consecutive missed frames.
- `tables/summary_by_occlusion.csv`, `tables/tracking_gaps.csv`, `tables/tracking_labeled_objects.csv`, `tables/segment_audit.csv`, `tables/worst_predictions.csv`.
- `track_<id>/`: created when inspecting a single vehicle ID.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

Configuration, utility, CLI, and syntax tests run with only the Python standard library. Numerical tests for predictors, stabilization, UA-DETRAC XML parsing, and Kalman coasting run automatically once `numpy`, `pandas`, and `opencv-python` are installed.
