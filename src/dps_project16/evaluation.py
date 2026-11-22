"""Tracking segmentation, motion classification, diagnostics, and prediction metrics."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .config import (
    AUDIT_COLUMNS,
    LOCALIZATION_COLUMNS,
    METRICS,
    PRED_COLUMNS,
    SAMPLE_COLUMNS,
    TRACKING_LABEL_COLUMNS,
)
from .labels import box_iou, match_annotations
from .predictors import predictors


def missing_history_frames(history) -> int:
    return int(history[-1][0] - history[0][0]) - (len(history) - 1)


def prepare_tracking(raw: pd.DataFrame, max_gap_frames: int = 0) -> pd.DataFrame:
    """Validate observations and segment each track after a gap larger than the limit."""
    required = ['video_id', 'track_id', 'frame', 'px', 'py']
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    data = raw.copy()
    if data.empty:
        raise ValueError('No tracked observations. Check video and detector settings.')
    if data[required].isna().any().any():
        raise ValueError('Missing video/track/frame/coordinate values.')
    numeric = ['track_id', 'frame', 'px', 'py']
    data[numeric] = data[numeric].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite track/frame/coordinate values.')
    for column in ['frame', 'track_id']:
        if (data[column] < 0).any() or (data[column] % 1 != 0).any():
            raise ValueError(f'{column} must contain non-negative integers.')
        data[column] = data[column].astype(np.int64)
    data[['px', 'py']] = data[['px', 'py']].astype(float)
    keys = ['video_id', 'track_id']
    if data.duplicated(keys + ['frame']).any():
        raise ValueError('Duplicate (video_id, track_id, frame) observations.')
    data = data.sort_values(keys + ['frame']).reset_index(drop=True)
    frame_step = data.groupby(keys, sort=False)['frame'].diff()
    boundaries = frame_step.gt(max_gap_frames + 1)
    data['segment_id'] = boundaries.groupby([data[key] for key in keys]).cumsum().astype(int)
    return data


def classify_motion(past, origin, future, past_span: int, future_span: int, config) -> str:
    before = (np.asarray(origin) - past) / past_span
    after = (np.asarray(future) - origin) / future_span
    speed_before, speed_after = np.linalg.norm(before), np.linalg.norm(after)
    floor = config.min_motion_px_per_frame
    if max(speed_before, speed_after) < floor:
        return 'slow_or_stopped'
    speed_change = (
        abs(speed_after - speed_before) / max(speed_before, floor) >= config.relative_speed_change
    )
    turn = False
    if min(speed_before, speed_after) >= floor:
        cosine = np.dot(before, after) / (speed_before * speed_after)
        turn = np.degrees(np.arccos(np.clip(cosine, -1, 1))) >= config.turn_degrees
    if turn and speed_change:
        return 'turn_and_speed_change'
    if turn:
        return 'turn'
    return 'speed_change' if speed_change else 'steady'


def find_past_anchor(frame: int, target_span: int, history_frames: list[int], lookup):
    """Return (point, span) at frame - target_span, or nearest earlier available history frame."""
    preferred = frame - target_span
    point = lookup(preferred)
    if point is not None:
        return point, target_span
    candidates = sorted(
        (f for f in history_frames if f < frame),
        key=lambda f: (abs(f - preferred), f),
    )
    for past_frame in candidates:
        point = lookup(past_frame)
        if point is not None:
            return point, frame - past_frame
    return None, None


def build_evaluation_samples(observations: pd.DataFrame, labels: pd.DataFrame | None, config, matches=None):
    independent = labels is not None
    label_rows = {(row.frame, row.object_id): row for row in labels.itertuples()} if independent else {}
    if matches is None:
        matches = match_annotations(observations, labels, config.label_iou) if independent else {}
    window, horizons = config.history_window, config.horizons
    furthest = max(horizons)
    motion_span = min(3, window - 1)
    samples, audit = [], []
    keys = ['video_id', 'track_id', 'segment_id']
    for (video_id, track, segment), group in observations.groupby(keys, sort=True):
        values = group[['frame', 'px', 'py']].to_numpy(dtype=float)
        count = len(values)
        index_by_frame = {int(row[0]): i for i, row in enumerate(values)}
        stats = dict.fromkeys(AUDIT_COLUMNS[4:], 0)
        stats['insufficient_history'] = min(window - 1, count)
        for i in range(window - 1, count):
            frame = int(values[i, 0])
            history = values[i - window + 1:i + 1]
            gaps = missing_history_frames(history)
            if gaps > config.max_history_gap_frames:
                stats['history_gap_budget'] += 1
                continue
            history_frames = [int(f) for f in history[:, 0]]
            motion, motion_source, occluded = 'unclassified', 'unavailable', ''
            object_id = matches.get((frame, track))
            if independent:
                if object_id is None:
                    stats['unmatched_origin'] += 1
                    continue
                if any(matches.get((f, track), object_id) != object_id for f in history_frames):
                    stats['identity_conflict'] += 1
                    continue
                target_rows = {h: label_rows.get((frame + h, object_id)) for h in horizons}
                if any(row is None for row in target_rows.values()):
                    stats['missing_future_label'] += 1
                    continue
                references = {h: (row.px, row.py) for h, row in target_rows.items()}
                origin = label_rows[(frame, object_id)]
                occluded = origin.occluded
                if origin.motion:
                    motion, motion_source = origin.motion, 'annotation'
                else:
                    past_pt, actual_span = find_past_anchor(
                        frame,
                        motion_span,
                        history_frames,
                        lambda f: (
                            (label_rows[(f, object_id)].px, label_rows[(f, object_id)].py)
                            if (f, object_id) in label_rows
                            else None
                        ),
                    )
                    if past_pt is not None:
                        motion = classify_motion(
                            past_pt, (origin.px, origin.py), references[furthest], actual_span, furthest, config,
                        )
                        motion_source = 'label_coordinates'
            else:
                targets = {h: index_by_frame.get(frame + h) for h in horizons}
                if any(index is None for index in targets.values()):
                    stats['no_future_track'] += 1
                    continue
                references = {h: tuple(values[index, 1:3]) for h, index in targets.items()}
                past_pt, actual_span = find_past_anchor(
                    frame,
                    motion_span,
                    history_frames,
                    lambda f: (values[index_by_frame[f], 1:3] if f in index_by_frame else None),
                )
                if past_pt is not None:
                    motion = classify_motion(
                        past_pt, values[i, 1:3], references[furthest], actual_span, furthest, config,
                    )
                    motion_source = 'tracker_coordinates'

            stats['eligible_origins'] += 1
            samples.append(dict(
                video_id=video_id,
                track_id=track,
                segment_id=segment,
                current_frame=frame,
                history_start_frame=int(history[0, 0]),
                history_missing_frames=gaps,
                object_id=object_id,
                motion=motion,
                motion_source=motion_source,
                occluded=occluded,
                history=history,
                references=references,
            ))
        audit.append(dict(video_id=video_id, track_id=track, segment_id=segment, observations=count, **stats))
    return samples, pd.DataFrame(audit, columns=AUDIT_COLUMNS)


def evaluate_labeled_tracking(labels: pd.DataFrame | None, matches: dict):
    """Measure association on annotated targets, resetting at every gap in the labels."""
    if labels is None:
        return pd.DataFrame(columns=TRACKING_LABEL_COLUMNS), {}
    id_at_label = {(frame, object_id): track_id for (frame, track_id), object_id in matches.items()}
    records = []
    for object_id, trajectory in labels.sort_values('frame').groupby('object_id'):
        previous_frame, previous_id, last_id = None, None, None
        matched, switches, reacquisitions, new_ids = 0, 0, 0, 0
        for frame in trajectory['frame']:
            if previous_frame is None or frame != previous_frame + 1:
                previous_id, last_id = None, None
            track_id = id_at_label.get((frame, object_id))
            if track_id is not None:
                matched += 1
                if previous_id is not None:
                    switches += int(track_id != previous_id)
                elif last_id is not None:
                    reacquisitions += 1
                    new_ids += int(track_id != last_id)
                last_id = track_id
            previous_frame, previous_id = frame, track_id
        records.append(dict(
            object_id=object_id,
            labeled_boxes=len(trajectory),
            matched_boxes=matched,
            unmatched_boxes=len(trajectory) - matched,
            matched_fraction=matched / len(trajectory),
            consecutive_id_switches=switches,
            reacquisitions_after_gap=reacquisitions,
            reacquisitions_with_new_id=new_ids,
        ))
    by_object = pd.DataFrame(records, columns=TRACKING_LABEL_COLUMNS)
    total_columns = [c for c in TRACKING_LABEL_COLUMNS[1:] if c != 'matched_fraction']
    summary = {f'tracking_{column}': int(by_object[column].sum()) for column in total_columns}
    summary['tracking_matched_fraction'] = summary['tracking_matched_boxes'] / len(labels) if len(labels) else None
    return by_object, summary


def evaluate_tracking_localization(observations: pd.DataFrame, labels: pd.DataFrame | None, matches: dict):
    """Quantify real detector/tracker coordinate noise against matched ground-truth boxes."""
    if labels is None or not matches or observations.empty:
        return pd.DataFrame(columns=LOCALIZATION_COLUMNS), {}
    obs_rows = {(int(r.frame), int(r.track_id)): r for r in observations.itertuples()}
    gt_rows = {(int(r.frame), str(r.object_id)): r for r in labels.itertuples()}
    records = []
    for (frame, track_id), object_id in sorted(matches.items()):
        obs = obs_rows.get((int(frame), int(track_id)))
        gt = gt_rows.get((int(frame), str(object_id)))
        if obs is None or gt is None:
            continue
        dx = float(obs.px - gt.px)
        dy = float(obs.py - gt.py)
        err = float(np.hypot(dx, dy))
        iou = box_iou((obs.x1, obs.y1, obs.x2, obs.y2), (gt.x1, gt.y1, gt.x2, gt.y2))
        records.append(dict(
            frame=int(frame),
            track_id=int(track_id),
            object_id=str(object_id),
            obs_px=float(obs.px),
            obs_py=float(obs.py),
            gt_px=float(gt.px),
            gt_py=float(gt.py),
            dx=dx,
            dy=dy,
            euclidean_error=err,
            iou=iou,
        ))
    table = pd.DataFrame(records, columns=LOCALIZATION_COLUMNS)
    if table.empty:
        return table, {}
    summary = dict(
        tracking_loc_mae_px=float(((table['dx'].abs() + table['dy'].abs()) / 2).mean()),
        tracking_loc_mean_euclidean_px=float(table['euclidean_error'].mean()),
        tracking_loc_rmse_2d_px=float(np.sqrt((table['euclidean_error'] ** 2).mean())),
        tracking_loc_p95_euclidean_px=float(table['euclidean_error'].quantile(0.95)),
        tracking_loc_std_x_px=float(table['dx'].std(ddof=0)),
        tracking_loc_std_y_px=float(table['dy'].std(ddof=0)),
        tracking_loc_mean_iou=float(table['iou'].mean()),
    )
    return table, summary


def list_tracking_gaps(observations: pd.DataFrame, fps: float) -> pd.DataFrame:
    gaps = observations[['video_id', 'track_id', 'frame']].copy()
    gaps['last_observed_frame'] = gaps.groupby(['video_id', 'track_id'])['frame'].shift()
    gaps['missing_frames'] = gaps['frame'] - gaps['last_observed_frame'] - 1
    gaps = gaps.loc[gaps['missing_frames'].gt(0)].rename(columns={'frame': 'next_observed_frame'})
    gaps[['last_observed_frame', 'missing_frames']] = gaps[['last_observed_frame', 'missing_frames']].astype(int)
    gaps['missing_seconds'] = gaps['missing_frames'] / fps
    return gaps.sort_values(['missing_frames', 'track_id', 'next_observed_frame'], ascending=[False, True, True])


def evaluate_predictors(samples, fps: float, diagonal: float, config, methods=None, sigmas=None) -> pd.DataFrame:
    methods = predictors(config) if methods is None else methods
    sigmas = config.noise_sigmas_px if sigmas is None else sigmas
    noise = {}
    if samples and any(sigmas):
        keys = sorted({
            (sample['track_id'], int(frame))
            for sample in samples
            for frame in sample['history'][:, 0]
        })
        video_seed = int.from_bytes(hashlib.sha256(samples[0]['video_id'].encode()).digest()[:4], 'little')
        rng = np.random.default_rng([config.noise_seed, video_seed])
        noise = dict(zip(keys, rng.normal(size=(len(keys), 2))))

    records = []
    for sample in samples:
        history = sample['history']
        metadata = {k: sample[k] for k in SAMPLE_COLUMNS}
        for sigma in sigmas:
            perturbed = history
            if sigma:
                perturbed = history.copy()
                offsets = [noise[(sample['track_id'], int(frame))] for frame in history[:, 0]]
                perturbed[:, 1:3] += sigma * np.asarray(offsets)
            for name, predictor in methods.items():
                predicted = predictor(perturbed, max(config.horizons))
                for h in config.horizons:
                    point = predicted[h - 1]
                    x, y = point['px'], point['py']
                    reference_x, reference_y = sample['references'][h]
                    dx, dy = x - reference_x, y - reference_y
                    distance = float(np.hypot(dx, dy))
                    if not np.isfinite(distance) or point['frame'] != sample['current_frame'] + h:
                        raise ValueError(f'Invalid prediction from {name} at horizon +{h}.')
                    records.append(dict(
                        **metadata,
                        method=name,
                        noise_sigma_px=sigma,
                        target_frame=point['frame'],
                        horizon=h,
                        horizon_seconds=h / fps,
                        pred_x=x,
                        pred_y=y,
                        reference_x=reference_x,
                        reference_y=reference_y,
                        dx=dx,
                        dy=dy,
                        euclidean_error=distance,
                        euclidean_pct_diagonal=100 * distance / diagonal,
                    ))
    return pd.DataFrame(records, columns=PRED_COLUMNS)


def summarize_evaluation(evaluations: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    extra = [] if 'horizon_seconds' in keys else ['mean_horizon_seconds']
    columns = [*keys, *extra, 'n_samples', 'n_videos', 'n_tracks', *METRICS]
    if evaluations.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for values, group in evaluations.groupby(keys, dropna=False, sort=True):
        if len(keys) == 1:
            values = (values,)
        error = group['euclidean_error']
        row = dict(zip(keys, values))
        if extra:
            row['mean_horizon_seconds'] = float(group['horizon_seconds'].mean())
        row.update(
            n_samples=len(group),
            n_videos=int(group['video_id'].nunique()),
            n_tracks=int(len(group[['video_id', 'track_id']].drop_duplicates())),
            MAE_coordinate_pixel=float(((group['dx'].abs() + group['dy'].abs()) / 2).mean()),
            Mean_Euclidean_Error_pixel=float(error.mean()),
            RMSE_2D_pixel=float(np.sqrt((error ** 2).mean())),
            P95_Euclidean_Error_pixel=float(error.quantile(0.95)),
            Mean_Euclidean_pct_diagonal=float(group['euclidean_pct_diagonal'].mean()),
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def tag_horizon_regime(evaluations: pd.DataFrame, config) -> pd.DataFrame:
    if evaluations.empty:
        return evaluations.assign(horizon_regime=pd.Series(dtype=str))
    regimes = np.where(evaluations['horizon'] <= config.short_term_max_horizon, 'short_term', 'long_term')
    return evaluations.assign(horizon_regime=regimes)


def evaluate_tracking_noise_ablation(samples, labels, fps: float, diagonal: float, config) -> pd.DataFrame:
    """Compare paired predictions made from clean GT history vs noisy tracker history."""
    keys = ['history_source', 'method', 'horizon', 'horizon_seconds']
    empty_cols = [*keys, 'n_samples', 'n_videos', 'n_tracks', *METRICS, 'delta_vs_gt_mean_euclidean_px']
    if labels is None or not samples:
        return pd.DataFrame(columns=empty_cols)
    label_coords = {
        (int(r.frame), str(r.object_id)): (float(r.px), float(r.py))
        for r in labels.itertuples()
    }
    tracker_paired, gt_paired = [], []
    for sample in samples:
        obj_id = str(sample['object_id'])
        frames = [int(f) for f in sample['history'][:, 0]]
        if all((f, obj_id) in label_coords for f in frames):
            gt_history = np.array([[f, *label_coords[(f, obj_id)]] for f in frames], dtype=float)
            tracker_paired.append(sample)
            gt_paired.append(dict(sample, history=gt_history))
    if not tracker_paired:
        return pd.DataFrame(columns=empty_cols)
    tracker_eval = evaluate_predictors(tracker_paired, fps, diagonal, config, sigmas=(0.0,)).assign(
        history_source='tracker_observed',
    )
    gt_eval = evaluate_predictors(gt_paired, fps, diagonal, config, sigmas=(0.0,)).assign(
        history_source='ground_truth_clean',
    )
    summary = summarize_evaluation(pd.concat([gt_eval, tracker_eval], ignore_index=True), keys)
    gt_lookup = (
        summary.loc[summary['history_source'] == 'ground_truth_clean']
        .set_index(['method', 'horizon'])['Mean_Euclidean_Error_pixel']
        .to_dict()
    )
    summary['delta_vs_gt_mean_euclidean_px'] = [
        float(row.Mean_Euclidean_Error_pixel - gt_lookup[(row.method, row.horizon)])
        if row.history_source == 'tracker_observed'
        else 0.0
        for row in summary.itertuples()
    ]
    return summary
