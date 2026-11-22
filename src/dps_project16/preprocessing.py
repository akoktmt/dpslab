"""Pre-processing light video stabilization using LK optical flow, RANSAC affine, and Gaussian smoothing."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def gaussian_smooth_1d(values, radius: int) -> np.ndarray:
    """Edge-padded 1D Gaussian smoothing preserving start/end camera trajectory."""
    arr = np.asarray(values, dtype=float)
    if radius < 1 or len(arr) < 3:
        return arr.copy()
    sigma = max(1.0, radius / 2.5)
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, (radius, radius), mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def affine_around_center(
    cx: float,
    cy: float,
    dx: float,
    dy: float,
    angle_rad: float,
    zoom: float = 1.0,
) -> np.ndarray:
    """2x3 affine matrix rotating by angle_rad around (cx, cy), scaling by zoom, and translating by (dx, dy)."""
    a = float(zoom * math.cos(angle_rad))
    b = float(zoom * math.sin(angle_rad))
    tx = float((1.0 - a) * cx + b * cy + dx)
    ty = float(-b * cx + (1.0 - a) * cy + dy)
    return np.array([[a, -b, tx], [b, a, ty]], dtype=float)


def transform_labels_affine(
    labels: pd.DataFrame | None,
    matrices: list[np.ndarray],
    width: int,
    height: int,
) -> pd.DataFrame | None:
    """Warp ground-truth bounding boxes with the exact per-frame stabilization matrix."""
    if labels is None or labels.empty:
        return labels
    if int(labels['frame'].max()) >= len(matrices):
        raise ValueError('An annotation frame is outside the video. Check frame order, indexing, and video length.')
    transformed = labels.copy()
    frames = transformed['frame'].to_numpy(dtype=int)
    x1s = transformed['x1'].to_numpy(dtype=float)
    y1s = transformed['y1'].to_numpy(dtype=float)
    x2s = transformed['x2'].to_numpy(dtype=float)
    y2s = transformed['y2'].to_numpy(dtype=float)
    new_x1 = np.empty(len(transformed), dtype=float)
    new_y1 = np.empty(len(transformed), dtype=float)
    new_x2 = np.empty(len(transformed), dtype=float)
    new_y2 = np.empty(len(transformed), dtype=float)
    for idx in range(len(transformed)):
        mat = matrices[frames[idx]]
        corners = np.array([
            [x1s[idx], y1s[idx], 1.0],
            [x2s[idx], y1s[idx], 1.0],
            [x2s[idx], y2s[idx], 1.0],
            [x1s[idx], y2s[idx], 1.0],
        ], dtype=float)
        warped = corners @ mat.T
        new_x1[idx] = np.clip(warped[:, 0].min(), 0.0, width - 1.0)
        new_y1[idx] = np.clip(warped[:, 1].min(), 0.0, height - 1.0)
        new_x2[idx] = np.clip(warped[:, 0].max(), 0.0, width - 1.0)
        new_y2[idx] = np.clip(warped[:, 1].max(), 0.0, height - 1.0)
    transformed['x1'], transformed['y1'] = new_x1, new_y1
    transformed['x2'], transformed['y2'] = new_x2, new_y2
    transformed = transformed.loc[
        (transformed['x2'] > transformed['x1']) & (transformed['y2'] > transformed['y1'])
    ].copy()
    transformed['px'] = (transformed['x1'] + transformed['x2']) / 2
    transformed['py'] = transformed['y2']
    return transformed


def plot_stabilization(motion_df: pd.DataFrame, destination: Path) -> None:
    if motion_df.empty:
        return
    destination.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.8), sharex=True)
    specs = [
        ('traj_x_px', 'smooth_x_px', 'Camera X trajectory (px)'),
        ('traj_y_px', 'smooth_y_px', 'Camera Y trajectory (px)'),
        ('traj_a_deg', 'smooth_a_deg', 'Camera rotation (deg)'),
    ]
    frames = motion_df['frame']
    for ax, (raw_col, smooth_col, ylabel) in zip(axes, specs):
        ax.plot(frames, motion_df[raw_col], label='Raw camera path', alpha=0.75, linewidth=1.2)
        ax.plot(frames, motion_df[smooth_col], label='Smoothed path', linewidth=1.8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_title('Pre-processing light video stabilization: Raw vs Smoothed camera motion')
    axes[-1].set_xlabel('Frame')
    fig.tight_layout()
    fig.savefig(destination / 'stabilization_trajectory.png', dpi=150)
    plt.close(fig)


def preprocess_stabilize_video(
    video: Path,
    bundle: Path,
    config,
    labels: pd.DataFrame | None = None,
) -> tuple[Path, pd.DataFrame | None, dict]:
    """Lightly stabilize video before detection/tracking and sync any ground-truth labels."""
    if not config.stabilize_video:
        return video, labels, dict(enabled=False, applied=False, reason='disabled')

    print(f'  {video.name}: pre-processing light stabilization (pass 1: motion estimation)...', flush=True)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {video}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError('Invalid FPS or video dimensions.')
        ok, prev_frame = cap.read()
        if not ok:
            raise ValueError('Video has no decodable frames.')
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        cx, cy = width / 2.0, height / 2.0
        max_step = 0.15 * min(width, height)
        max_rad_step = math.radians(10.0)
        deltas = [(0.0, 0.0, 0.0, 0)]
        while True:
            ok, curr_frame = cap.read()
            if not ok:
                break
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            dc_x, dc_y, da, n_inliers = 0.0, 0.0, 0.0, 0
            prev_pts = cv2.goodFeaturesToTrack(
                prev_gray, maxCorners=300, qualityLevel=0.01, minDistance=25, blockSize=3,
            )
            if prev_pts is not None and len(prev_pts) >= 10:
                curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
                if curr_pts is not None and status is not None:
                    valid = status.ravel() == 1
                    p0, p1 = prev_pts[valid], curr_pts[valid]
                    if len(p0) >= 6:
                        mat, inliers = cv2.estimateAffinePartial2D(
                            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                        )
                        inlier_count = int(inliers.sum()) if inliers is not None else 0
                        if mat is not None and inlier_count >= 6:
                            scale = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
                            cand_da = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
                            cand_cx = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2] - cx)
                            cand_cy = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2] - cy)
                            if (
                                0.95 <= scale <= 1.05
                                and abs(cand_da) <= max_rad_step
                                and math.hypot(cand_cx, cand_cy) <= max_step
                            ):
                                dc_x, dc_y, da, n_inliers = cand_cx, cand_cy, cand_da, inlier_count
            deltas.append((dc_x, dc_y, da, n_inliers))
            prev_gray = curr_gray
    finally:
        cap.release()

    n_frames = len(deltas)
    delta_arr = np.asarray([[d[0], d[1], d[2]] for d in deltas], dtype=float)
    inliers_arr = np.asarray([d[3] for d in deltas], dtype=int)
    trajectory = np.cumsum(delta_arr, axis=0)
    radius = min(config.stabilize_smoothing_radius, max(1, (n_frames - 1) // 2)) if n_frames >= 3 else 0
    smoothed = (
        np.column_stack([gaussian_smooth_1d(trajectory[:, j], radius) for j in range(3)])
        if radius >= 1
        else trajectory.copy()
    )
    raw_corr = smoothed - trajectory
    max_rad = math.radians(config.stabilize_max_angle_deg)
    clipped_corr = np.column_stack([
        np.clip(raw_corr[:, 0], -config.stabilize_max_shift_px, config.stabilize_max_shift_px),
        np.clip(raw_corr[:, 1], -config.stabilize_max_shift_px, config.stabilize_max_shift_px),
        np.clip(raw_corr[:, 2], -max_rad, max_rad),
    ])

    raw_shift_mag = np.hypot(raw_corr[:, 0], raw_corr[:, 1])
    applied_shift_mag = np.hypot(clipped_corr[:, 0], clipped_corr[:, 1])
    raw_shake_rms_px = float(np.sqrt(np.mean(raw_shift_mag ** 2)))
    max_shift_px = float(applied_shift_mag.max())
    max_angle_deg = float(np.degrees(np.abs(clipped_corr[:, 2]).max()))
    needs_warp = (n_frames >= 3) and (
        max_shift_px >= 0.25 or max_angle_deg >= 0.05 or config.stabilize_border_zoom > 1.0
    )

    tables_dir = bundle / 'tables'
    tables_dir.mkdir(exist_ok=True)
    motion_df = pd.DataFrame(dict(
        frame=np.arange(n_frames, dtype=int),
        dx_px=delta_arr[:, 0],
        dy_px=delta_arr[:, 1],
        da_deg=np.degrees(delta_arr[:, 2]),
        traj_x_px=trajectory[:, 0],
        traj_y_px=trajectory[:, 1],
        traj_a_deg=np.degrees(trajectory[:, 2]),
        smooth_x_px=smoothed[:, 0],
        smooth_y_px=smoothed[:, 1],
        smooth_a_deg=np.degrees(smoothed[:, 2]),
        corr_x_px=clipped_corr[:, 0],
        corr_y_px=clipped_corr[:, 1],
        corr_a_deg=np.degrees(clipped_corr[:, 2]),
        inliers=inliers_arr,
    ))
    motion_df.to_csv(tables_dir / 'stabilization_motion.csv', index=False, encoding='utf-8-sig')

    stab_info = dict(
        enabled=True,
        applied=bool(needs_warp),
        reason=('applied' if needs_warp else 'already_steady'),
        smoothing_radius_frames=int(radius),
        max_shift_limit_px=float(config.stabilize_max_shift_px),
        max_angle_limit_deg=float(config.stabilize_max_angle_deg),
        border_zoom=float(config.stabilize_border_zoom),
        raw_shake_rms_px=raw_shake_rms_px,
        max_shift_applied_px=max_shift_px,
        max_angle_applied_deg=max_angle_deg,
        stabilized_video=None,
    )
    if not needs_warp:
        print(
            f'  {video.name}: video is already steady (RMS shake {raw_shake_rms_px:.2f} px), skipping warp.',
            flush=True,
        )
        return video, labels, stab_info

    print(
        f'  {video.name}: pre-processing light stabilization (pass 2: warping {n_frames} frames, '
        f'RMS shake {raw_shake_rms_px:.2f} px)...',
        flush=True,
    )
    matrices = [
        affine_around_center(cx, cy, cx_c, cy_c, ca_c, config.stabilize_border_zoom)
        for cx_c, cy_c, ca_c in clipped_corr
    ]
    out_video = bundle / 'preprocessed_stabilized.mp4'
    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    try:
        if not cap.isOpened() or not writer.isOpened():
            raise RuntimeError('Cannot open video reader/writer for stabilization.')
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mat = matrices[min(idx, len(matrices) - 1)]
            warped = cv2.warpAffine(
                frame, mat, (width, height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            writer.write(warped)
            idx += 1
    finally:
        cap.release()
        writer.release()

    synced_labels = transform_labels_affine(labels, matrices, width, height)
    plot_stabilization(motion_df, bundle / 'plots')
    stab_info['stabilized_video'] = out_video.name
    return out_video, synced_labels, stab_info
