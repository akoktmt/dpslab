"""End-to-end video processing, batch runs, tracker comparison, and detector weight comparison."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, replace
import html
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import traceback
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd

from .calibration import run_calibration
from .coasting import KalmanTrackCoaster, draw_dashed_rect
from .config import COAST_COLUMNS, COHORTS, Config, METHOD_COLORS, PRED_COLUMNS, TRACK_COLUMNS
from .evaluation import missing_history_frames, summarize_evaluation, tag_horizon_regime
from .labels import load_annotations, read_cohorts
from .predictors import predictors
from .preprocessing import preprocess_stabilize_video
from .reporting import plot_batch_comparison, render_report, save_evaluation
from .utils import (
    bundle_name,
    convert_for_browser,
    discover_videos,
    make_detector,
    now,
    resolve_device,
    sha256,
    write_json,
)


def estimate_recent_speed(history) -> float:
    """Estimate current speed (px/frame) using full-window net displacement and recent span."""
    obs = np.asarray(history, dtype=float)
    if len(obs) < 2:
        return 0.0
    total_dt = obs[-1, 0] - obs[0, 0]
    net_speed = float(np.linalg.norm(obs[-1, 1:3] - obs[0, 1:3]) / total_dt) if total_dt > 0 else 0.0
    recent_idx = max(0, len(obs) - 4)
    recent_dt = obs[-1, 0] - obs[recent_idx, 0]
    recent_speed = float(np.linalg.norm(obs[-1, 1:3] - obs[recent_idx, 1:3]) / recent_dt) if recent_dt > 0 else 0.0
    return min(net_speed, recent_speed)


def draw_forecast_arrows(frame, origin, predictions, horizons, color, thickness: int = 1) -> None:
    """Draw a thin continuous forecast with compact tangent arrowheads (no text labels)."""
    coordinates = np.array([origin] + [(p['px'], p['py']) for p in predictions], dtype=float)
    if len(coordinates) < 2 or not np.isfinite(coordinates).all():
        return
    height, width = frame.shape[:2]
    points = np.rint(np.clip(coordinates, [-width, -height], [2 * width, 2 * height])).astype(np.int32)
    cv2.polylines(frame, [points], False, color, thickness, cv2.LINE_AA)
    cumulative_length = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(coordinates, axis=0), axis=1))))
    for horizon in sorted(horizons):
        tip = coordinates[horizon]
        previous = horizon - 1
        while previous >= 0 and np.linalg.norm(tip - coordinates[previous]) < 1e-6:
            previous -= 1
        if previous < 0:
            continue
        direction = tip - coordinates[previous]
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        head_length = min(5.0, max(2.0, 0.22 * cumulative_length[horizon]))
        for side in (-1, 1):
            wing = tip - head_length * direction + side * 0.45 * head_length * normal
            wing = tuple(np.rint(np.clip(wing, [-width, -height], [2 * width, 2 * height])).astype(int))
            cv2.line(frame, wing, tuple(points[horizon]), color, thickness, cv2.LINE_AA)


def process_video(video: Path, bundle: Path, config: Config, cohort: str, detector_factory=make_detector):
    config.validate()
    bundle.mkdir(parents=True, exist_ok=False)
    write_json(bundle / 'status.json', {'status': 'running', 'source': str(video)})
    labels, label_path, label_format = load_annotations(video, config=config)
    work_video, labels, stab_info = preprocess_stabilize_video(video, bundle, config, labels=labels)
    methods = predictors(config)
    cap = cv2.VideoCapture(str(work_video))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {video}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        advertised_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError('Invalid FPS or video dimensions.')
        detector = detector_factory(config)
        before_tracking = None

        def capture_detections(predictor):
            nonlocal before_tracking
            before_tracking = predictor.results[0].boxes

        detector.add_callback('on_predict_postprocess_end', capture_detections)
        raw_video = bundle / 'prediction_mp4v.mp4'
        writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError('Cannot create output video.')
        histories = defaultdict(lambda: deque(maxlen=config.history_window))
        trails = defaultdict(lambda: deque(maxlen=config.trail_display_length))
        coaster = KalmanTrackCoaster(config, width, height)
        rows, coast_rows, detection_counts, frame_id = [], [], [], 0

        def point(x, y):
            return (int(np.clip(round(x), 0, width - 1)), int(np.clip(round(y), 0, height - 1)))

        def draw_trail(trail_points):
            for previous, current in zip(trail_points, list(trail_points)[1:]):
                if current[0] - previous[0] <= config.max_history_gap_frames + 1:
                    seg_color = (0, 180, 255) if (previous[3] or current[3]) else (255, 255, 0)
                    cv2.line(frame, point(*previous[1:3]), point(*current[1:3]), seg_color, 2, cv2.LINE_AA)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            before_tracking = None
            result = detector.track(
                frame,
                persist=True,
                tracker=config.tracker,
                classes=list(config.classes),
                conf=config.confidence,
                imgsz=config.image_size,
                device=config.device,
                verbose=False,
            )[0]
            boxes = result.boxes
            ids = boxes.id if boxes is not None else None
            detector_count = len(before_tracking) if before_tracking is not None else 0
            tracked_count = len(ids) if ids is not None else 0
            seen_tracks: set[int] = set()

            if detector_count and not tracked_count:
                for x1, y1, x2, y2 in before_tracking.xyxy.cpu().numpy():
                    cv2.rectangle(frame, point(x1, y1), point(x2, y2), (0, 225, 255), 2)
            if tracked_count:
                for box, track, cls, confidence in zip(
                    boxes.xyxy.cpu().numpy(),
                    ids.int().cpu().tolist(),
                    boxes.cls.int().cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                ):
                    x1, y1, x2, y2 = map(float, box)
                    px, py = (x1 + x2) / 2, y2
                    track = int(track)
                    seen_tracks.add(track)
                    class_name = detector.names[int(cls)]
                    coaster.update_measured(frame_id, track, x1, y1, x2, y2, class_name)
                    rows.append(dict(
                        video_id=video.name,
                        frame=frame_id,
                        track_id=track,
                        **{'class': class_name},
                        confidence=float(confidence),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        px=px,
                        py=py,
                    ))
                    history = histories[track]
                    if history and frame_id - history[-1][0] - 1 > config.max_history_gap_frames:
                        history.clear()
                    history.append((frame_id, px, py))
                    trail = trails[track]
                    if trail and frame_id - trail[-1][0] - 1 > config.max_history_gap_frames:
                        trail.clear()
                    trail.append((frame_id, px, py, False))
                    cv2.rectangle(frame, point(x1, y1), point(x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f'ID {track} {class_name}',
                        point(x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )
                    draw_trail(trail)
                    if (
                        len(history) == config.history_window
                        and missing_history_frames(history) <= config.max_history_gap_frames
                    ):
                        display_speed = estimate_recent_speed(history)
                        if display_speed > 0.0 and display_speed >= config.min_display_speed_px_per_frame:
                            for method, predictor in methods.items():
                                color = METHOD_COLORS[method]
                                predicted = predictor(history, max(config.horizons))
                                draw_forecast_arrows(
                                    frame,
                                    (px, py),
                                    predicted,
                                    config.horizons,
                                    color,
                                    thickness=config.predict_line_thickness,
                                )

            coasted = coaster.coast_unseen(video.name, frame_id, seen_tracks)
            for est in coasted:
                coast_rows.append(est)
                cid = est['track_id']
                trail = trails[cid]
                if trail and frame_id - trail[-1][0] - 1 > config.max_history_gap_frames:
                    trail.clear()
                trail.append((frame_id, est['px'], est['py'], True))
                draw_trail(trail)
                draw_dashed_rect(
                    frame,
                    point(est['x1'], est['y1']),
                    point(est['x2'], est['y2']),
                    (0, 180, 255),
                    thickness=1,
                )
                cv2.putText(
                    frame,
                    f"ID {cid} (KF est {est['coast_step']})",
                    point(est['x1'], max(18, est['y1'] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (0, 180, 255),
                    1,
                    cv2.LINE_AA,
                )

            detection_counts.append((frame_id, detector_count, tracked_count, len(coasted)))
            overlay = (
                f'Frame {frame_id} | Det {detector_count} / IDs {tracked_count} / KF-est {len(coasted)} '
                f'| LR red | Poly blue | KF orange | EKF magenta'
            )
            cv2.putText(frame, overlay, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
            cv2.putText(frame, overlay, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
            writer.write(frame)
            frame_id += 1
            if frame_id % 100 == 0:
                print(f'  {video.name}: {frame_id}/{advertised_frames} frames', flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frame_id == 0:
        raise ValueError('Video has no decodable frames.')
    warnings = []
    if advertised_frames > 0 and frame_id != advertised_frames:
        warnings.append(
            f'Decoded frame count ({frame_id}) differs from metadata ({advertised_frames}). '
            'Results cover the frames that were decoded.'
        )
    output_video, conversion_warning = convert_for_browser(raw_video, bundle / 'prediction.mp4')
    if conversion_warning:
        warnings.append(conversion_warning)
    raw = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    coast_df = pd.DataFrame(coast_rows, columns=COAST_COLUMNS)
    if labels is not None and not labels.empty and int(labels['frame'].max()) >= frame_id:
        raise ValueError('An annotation frame is outside the video. Check frame order, indexing, and video length.')
    diagonal = float(np.hypot(width, height))
    evaluations, samples, coverage = save_evaluation(
        raw, labels, fps, diagonal, config, bundle,
        coast_df=coast_df, coaster_stats=coaster.stats(),
    )
    frame_log = pd.DataFrame(
        detection_counts, columns=['frame', 'detector_boxes', 'tracked_boxes', 'coasted_boxes'],
    )
    frame_log.to_csv(bundle / 'tables' / 'frame_detection.csv', index=False, encoding='utf-8-sig')
    detected, tracked = frame_log['detector_boxes'].gt(0), frame_log['tracked_boxes'].gt(0)
    coverage.update(
        frames_with_detections=int(detected.sum()),
        frames_with_tracks=int(tracked.sum()),
        frames_with_detections_no_track=int((detected & ~tracked).sum()),
        frames_with_kalman_coasting=int(frame_log['coasted_boxes'].gt(0).sum()),
    )
    reference = 'independent_label' if labels is not None else 'tracker_proxy'
    versions = {}
    for package in ['ultralytics', 'torch', 'numpy', 'pandas', 'opencv-python', 'matplotlib']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    metadata = dict(
        video_id=video.name,
        source_path=str(video.resolve()),
        source_sha256=sha256(video),
        created_at=now().isoformat(),
        fps=fps,
        width=width,
        height=height,
        advertised_frames=advertised_frames,
        processed_frames=frame_id,
        duration_seconds=frame_id / fps,
        prediction_video=output_video.name,
        config=asdict(config),
        stabilization=stab_info,
        cohort=cohort,
        reference=reference,
        label_format=label_format,
        position_anchor='bottom_center',
        annotation_file=label_path.name if label_path else None,
        annotation_sha256=sha256(label_path) if label_path else None,
        gap_policy=(
            'Keep same-ID histories within the missing-frame budget; '
            'split after larger gaps; no interpolated observations'
        ),
        sample_policy=(
            'Shared measured history and all requested reference targets; '
            'tracker proxy uses observations from the same segment'
        ),
        motion_policy=(
            'Classified from recent velocity [t-past_span, t] vs future '
            'displacement [t, t+max_horizon] so all horizons share paired strata'
        ),
        coasting_policy=(
            'Kalman coasting bridges brief tracking losses for visualization and separate '
            'coasting evaluation; 4-method forecast benchmarks use measured observations only'
        ),
        clipping_for_evaluation=False,
        coordinate_precision='float',
        prediction_models=dict(
            linear='OLS degree-1 x(t), y(t)',
            polynomial='OLS degree-2 x(t), y(t) capturing constant acceleration',
            kalman='Constant velocity, state [x, y, vx, vy]',
            ekf='Image-plane CTRV, state [x, y, speed, heading, turn_rate]',
            coordinates='Pixels and frames, heading in radians',
            history='Same observations for all methods, restart at each forecast origin',
        ),
        python=platform.python_version(),
        packages=versions,
        coverage=coverage,
        warnings=warnings,
    )
    write_json(bundle / 'config.json', metadata)
    render_report(bundle, metadata)
    status = 'completed' if samples else 'no_evaluation_samples'
    result = dict(
        video=video.name,
        status=status,
        cohort=cohort,
        reference=reference,
        fps=fps,
        output_folder=str(bundle.resolve()),
        eligible_origins=coverage['eligible_origins'],
        frames_with_detections=coverage['frames_with_detections'],
        frames_with_tracks=coverage['frames_with_tracks'],
        frames_with_detections_no_track=coverage['frames_with_detections_no_track'],
        error='',
        warnings='; '.join(warnings),
    )
    write_json(bundle / 'status.json', result)
    study_case = dict(
        samples=samples,
        fps=fps,
        diagonal=diagonal,
        cohort=cohort,
        reference=reference,
        source_sha256=metadata['source_sha256'],
    )
    return result, evaluations, study_case


def run_batch(input_dir: str | Path, output_dir: str | Path, config: Config | None = None, detector_factory=make_detector):
    config = config or Config()
    config.validate()
    config = replace(config, device=resolve_device(config.device))
    source = Path(input_dir).resolve()
    videos = discover_videos(source)
    if not videos:
        raise ValueError('No supported videos found.')
    stems = [video.stem.casefold() for video in videos]
    if len(set(stems)) != len(stems) or 'manifest' in stems:
        raise ValueError('Video filenames must have distinct stems. The stem manifest is reserved.')
    cohorts = read_cohorts(source, videos)
    unmatched_labels = [
        file.name
        for file in source.iterdir()
        if file.suffix.lower() in {'.csv', '.xml'}
        and file.name != 'manifest.csv'
        and file.stem not in {p.stem for p in videos}
    ]
    if unmatched_labels:
        print('Annotation files without a matching video', sorted(unmatched_labels))
    output = Path(output_dir).resolve()
    if output == source or source in output.parents:
        raise ValueError('Choose an output directory outside the input directory.')
    run_dir = output / f"run_{now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(
        run_dir / 'run_config.json',
        dict(config=asdict(config), cohorts=cohorts, videos=[p.name for p in videos]),
    )
    results, batch_clean, cases = [], [], []
    for index, video in enumerate(videos, 1):
        bundle = run_dir / bundle_name(video, source)
        cohort = cohorts.get(video.name, 'unassigned')
        print(f'[{index}/{len(videos)}] {video.name} ({cohort})', flush=True)
        try:
            result, evaluations, case = process_video(video, bundle, config, cohort, detector_factory)
            if cohort in COHORTS:
                cases.append(case)
            if not evaluations.empty:
                clean = evaluations.loc[evaluations['noise_sigma_px'] == 0]
                batch_clean.append(clean.assign(cohort=cohort, reference=result['reference']))
        except Exception as exc:
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
            result = dict(
                video=video.name,
                cohort=cohort,
                status='failed',
                output_folder=str(bundle),
                eligible_origins=0,
                error=str(exc),
            )
            write_json(bundle / 'status.json', result)
            (bundle / 'report.html').write_text(
                '<!doctype html><meta charset="utf-8"><h1>Video processing failed</h1><p>'
                + html.escape(str(exc))
                + '</p><p>See error.log for details.</p>',
                encoding='utf-8',
            )
            print(f'  FAILED: {exc}', flush=True)
        results.append(result)
        pd.DataFrame(results).to_csv(run_dir / 'batch_status.csv', index=False, encoding='utf-8-sig')

    clean = (
        pd.concat(batch_clean, ignore_index=True)
        if batch_clean
        else pd.DataFrame(columns=[*PRED_COLUMNS, 'cohort', 'reference'])
    )
    per_video_keys = ['video_id', 'cohort', 'reference', 'method', 'horizon', 'horizon_seconds']
    summarize_evaluation(clean, per_video_keys).to_csv(
        run_dir / 'batch_metrics.csv', index=False, encoding='utf-8-sig',
    )

    report_cases = clean.loc[clean['cohort'].isin({'public_test', 'group_test', 'unassigned'})]
    source_keys = ['cohort', 'reference', 'method', 'horizon']
    comparison_df = summarize_evaluation(report_cases, source_keys)
    comparison_df.to_csv(run_dir / 'comparison_by_source.csv', index=False, encoding='utf-8-sig')
    summarize_evaluation(
        tag_horizon_regime(report_cases, config),
        ['cohort', 'reference', 'horizon_regime', 'method'],
    ).to_csv(run_dir / 'comparison_by_source_regime.csv', index=False, encoding='utf-8-sig')
    plot_batch_comparison(comparison_df, run_dir / 'plots')

    calibration_status = run_calibration(cases, config, run_dir)
    (run_dir / 'calibration_status.txt').write_text(calibration_status + '\n', encoding='utf-8')
    report_links = ''.join(
        f'<li><a href="{Path(r["output_folder"]).name}/report.html">'
        f'{html.escape(r["video"])}</a> · {r["status"]}</li>'
        for r in results
    )
    table_links = ''.join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(run_dir.glob('*.csv')))
    batch_charts = (
        ''.join(
            f'<img src="plots/{p.name}" alt="{p.stem}" style="max-width:100%;margin:12px 0">'
            for p in sorted((run_dir / 'plots').glob('*.png'))
        )
        if (run_dir / 'plots').is_dir()
        else ''
    )
    (run_dir / 'index.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Project 16</title>'
        '<h1>Project 16 results</h1><h2>Per-video reports</h2><ul>'
        + report_links
        + '</ul><h2>Summary tables</h2><ul>'
        + table_links
        + '</ul><p>'
        + html.escape(calibration_status)
        + '</p>'
        + batch_charts
        + '</html>',
        encoding='utf-8',
    )
    print(f'Results saved to {run_dir}', flush=True)
    return run_dir, results


def summarize_common_forecasts(results: list[dict], variant_column: str = 'tracker') -> pd.DataFrame:
    """Pair independently labeled samples by object, time, method and horizon across variants."""
    keys = ['video_id', 'object_id', 'current_frame', 'target_frame', 'method', 'horizon']
    groups = [variant_column, 'video_id', 'motion', 'motion_source', 'method', 'horizon', 'horizon_seconds']
    sources = defaultdict(list)
    for row in results:
        if row.get('reference') != 'independent_label' or row['status'] != 'completed':
            continue
        target = Path(row['output_folder']) / 'tables' / 'predictions.csv'
        table = pd.read_csv(target, dtype={'object_id': str})
        clean = table.loc[table['noise_sigma_px'].eq(0)].assign(**{variant_column: row[variant_column]})
        sources[row['video']].append(clean)
    paired = []
    for versions in sources.values():
        if len(versions) < 2:
            continue
        common_keys = versions[0][keys]
        for other in versions[1:]:
            common_keys = common_keys.merge(other[keys], on=keys, validate='one_to_one')
        paired.extend(table.merge(common_keys, on=keys, validate='one_to_one') for table in versions)
    rows = (
        pd.concat(paired, ignore_index=True)
        if paired
        else pd.DataFrame(columns=[*PRED_COLUMNS, variant_column])
    )
    return summarize_evaluation(rows, groups)


def _compare_variants(
    input_dir: str | Path,
    output_dir: str | Path,
    config: Config,
    variant_column: str,
    variants: list[tuple[str, Config]],
    prefix: str,
    title: str,
    detector_factory=make_detector,
):
    source, output = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output == source or source in output.parents:
        raise ValueError('Choose an output directory outside the input directory.')
    root = output / f"{prefix}_{now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    root.mkdir(parents=True, exist_ok=False)
    results, metrics, sources, reports, diagnostics = [], [], [], [], []
    for label, run_config in variants:
        safe = re.sub(r'[^\w-]+', '_', str(label)).strip('_') or 'variant'
        run_dir, rows = run_batch(source, root / safe, run_config, detector_factory)
        current = [dict(row, **{variant_column: str(label)}) for row in rows]
        results.extend(current)
        metrics.append(pd.read_csv(run_dir / 'batch_metrics.csv').assign(**{variant_column: str(label)}))
        sources.append(pd.read_csv(run_dir / 'comparison_by_source.csv').assign(**{variant_column: str(label)}))
        reports.append((str(label), run_dir))
        for row in current:
            item = {key: row[key] for key in ('video', variant_column, 'cohort', 'status')}
            if row['status'] != 'failed':
                bundle = Path(row['output_folder'])
                metadata = json.loads((bundle / 'config.json').read_text(encoding='utf-8'))
                item.update(reference=metadata['reference'], **metadata['coverage'])
            diagnostics.append(item)

    paired = summarize_common_forecasts(results, variant_column=variant_column)
    tables = {
        'batch_status.csv': pd.DataFrame(results),
        'batch_metrics.csv': pd.concat(metrics, ignore_index=True),
        'comparison_by_source.csv': pd.concat(sources, ignore_index=True),
        f'{variant_column}_comparison.csv': pd.DataFrame(diagnostics),
        f'{variant_column}_paired_forecasts.csv': paired,
    }
    for name, table in tables.items():
        table.to_csv(root / name, index=False, encoding='utf-8-sig')
    report_links = ''.join(
        f'<li><a href="{directory.relative_to(root).as_posix()}/index.html">{html.escape(name)}</a></li>'
        for name, directory in reports
    )
    table_links = ''.join(f'<li><a href="{name}">{name}</a></li>' for name in tables)
    (root / 'index.html').write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f'<h1>{html.escape(title)}</h1><ul>'
        + report_links
        + '</ul><ul>'
        + table_links
        + '</ul></html>',
        encoding='utf-8',
    )
    (root / 'calibration_status.txt').write_text(
        f'See calibration results in each {variant_column} folder.\n', encoding='utf-8',
    )
    return root, results


def compare_tracker_runs(input_dir: str | Path, output_dir: str | Path, config: Config, detector_factory=make_detector):
    variants = [(t, replace(config, tracker=t)) for t in ('bytetrack.yaml', 'ocsort.yaml')]
    return _compare_variants(
        input_dir, output_dir, config, 'tracker', variants, 'tracking', 'ByteTrack vs OC-SORT', detector_factory,
    )


def compare_detector_weights(
    input_dir: str | Path,
    output_dir: str | Path,
    config: Config,
    weights_list: list[str],
    detector_factory=make_detector,
):
    variants = [(Path(w).name, replace(config, weights=str(w))) for w in weights_list]
    return _compare_variants(
        input_dir, output_dir, config, 'weights', variants, 'detector', 'Base vs Fine-tuned Detector', detector_factory,
    )
