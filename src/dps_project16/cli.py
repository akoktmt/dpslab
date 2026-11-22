"""Command-line interface for running Project 16 tracking & trajectory prediction experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .utils import discover_videos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='dps-track',
        description='Project 16: Object tracking and multi-horizon trajectory prediction pipeline.',
    )
    parser.add_argument('--input', type=Path, default=Path('video_input'),
                        help='Input folder containing videos, optional manifest.csv, and .xml/.csv annotations.')
    parser.add_argument('--output', type=Path, default=Path('results'),
                        help='Output directory for experiment runs (must be outside --input).')
    parser.add_argument('--weights', default='yolo11m.pt', help='YOLO model weights path or name.')
    parser.add_argument('--tracker', default='bytetrack.yaml',
                        help='Ultralytics tracker YAML (e.g. bytetrack.yaml, ocsort.yaml, botsort.yaml).')
    parser.add_argument('--classes', type=int, nargs='+', default=[2],
                        help='COCO class IDs to track (2=car, 3=motorcycle, 0=person, 32=sports ball).')
    parser.add_argument('--ua-detrac-types', nargs='+', default=['car'],
                        help='Vehicle types to keep when loading UA-DETRAC XML labels.')
    parser.add_argument('--conf', type=float, default=0.10, help='Detection confidence threshold.')
    parser.add_argument('--imgsz', type=int, default=640, help='YOLO inference image size.')
    parser.add_argument('--device', default='auto', help="Device ('auto', 'cpu', '0', ...).")
    parser.add_argument('--history-window', type=int, default=10, help='Past observation window for predictors.')
    parser.add_argument('--horizons', type=int, nargs='+', default=[1, 3, 5, 10, 15, 20],
                        help='Forecast horizons in frames.')
    parser.add_argument('--short-term-max', type=int, default=5,
                        help='Max frame horizon grouped under short_term regime.')
    parser.add_argument('--min-display-speed', type=float, default=1.0,
                        help='Hide forecast arrows on video for stationary objects below this speed (px/frame).')
    parser.add_argument('--trail-length', type=int, default=45,
                        help='Number of past frames shown in the cyan tracking trail on video.')
    parser.add_argument('--line-thickness', type=int, default=1,
                        help='Stroke thickness (px) for forecast arrows on video.')
    parser.add_argument('--no-kalman-coast', action='store_true',
                        help='Disable Kalman Filter coasting during temporary tracking losses.')
    parser.add_argument('--max-coast-frames', type=int, default=8,
                        help='Maximum consecutive missed frames to estimate via Kalman coasting.')
    parser.add_argument('--coast-min-hits', type=int, default=5,
                        help='Minimum measured frames before a track is eligible for Kalman coasting.')
    parser.add_argument('--no-stabilize', action='store_true',
                        help='Disable pre-processing light video stabilization.')
    parser.add_argument('--stabilize-radius', type=int, default=15,
                        help='Gaussian smoothing radius (frames) for video stabilization.')
    parser.add_argument('--stabilize-zoom', type=float, default=1.0,
                        help='Border zoom factor during stabilization (1.0 = BORDER_REPLICATE, e.g. 1.04 = crop).')
    parser.add_argument('--compare-trackers', action='store_true',
                        help='Run paired comparison between ByteTrack and OC-SORT.')
    parser.add_argument('--fine-tuned-weights', default=None,
                        help='Path to fine-tuned YOLO weights to compare against --weights.')
    parser.add_argument('--env-ablation', action='store_true',
                        help='Also run resolution and FPS sensitivity study on one video.')
    parser.add_argument('--env-video', type=Path, default=None,
                        help='Specific video for --env-ablation (defaults to first video in --input).')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = Config(
        weights=args.weights,
        tracker=args.tracker,
        confidence=args.conf,
        image_size=args.imgsz,
        classes=tuple(args.classes),
        ua_detrac_vehicle_types=tuple(args.ua_detrac_types),
        history_window=args.history_window,
        horizons=tuple(args.horizons),
        short_term_max_horizon=args.short_term_max,
        device=args.device,
        min_display_speed_px_per_frame=args.min_display_speed,
        trail_display_length=args.trail_length,
        predict_line_thickness=args.line_thickness,
        enable_kalman_coast=not args.no_kalman_coast,
        max_coast_frames=args.max_coast_frames,
        coast_min_hits=args.coast_min_hits,
        stabilize_video=not args.no_stabilize,
        stabilize_smoothing_radius=args.stabilize_radius,
        stabilize_border_zoom=args.stabilize_zoom,
    )
    config.validate()

    # Lazy-import heavy CV/ML modules only after CLI arguments & config validate cleanly.
    from .ablation import run_resolution_fps_study
    from .pipeline import compare_detector_weights, compare_tracker_runs, run_batch

    if args.fine_tuned_weights:
        run_dir, _ = compare_detector_weights(
            args.input, args.output, config, [config.weights, args.fine_tuned_weights],
        )
    elif args.compare_trackers:
        run_dir, _ = compare_tracker_runs(args.input, args.output, config)
    else:
        run_dir, _ = run_batch(args.input, args.output, config)

    print(f'Completed primary experiment: {run_dir}')

    if args.env_ablation:
        target_video = args.env_video or discover_videos(args.input)[0]
        study_dir, _ = run_resolution_fps_study(target_video, args.output, config)
        print(f'Completed resolution/FPS ablation: {study_dir}')
    return 0
