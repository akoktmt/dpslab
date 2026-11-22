"""Kalman-based track coasting (occlusion / missed-detection bridging) and evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import COAST_COLUMNS
from .labels import box_iou

COAST_SUMMARY_COLUMNS = [
    'coast_step',
    'n_estimated',
    'recovered_fraction',
    'n_gt_present',
    'occluded_fraction',
    'MAE_coordinate_pixel',
    'Mean_Euclidean_Error_pixel',
    'RMSE_2D_pixel',
    'P95_Euclidean_Error_pixel',
    'Mean_Euclidean_pct_diagonal',
    'Mean_IoU',
]


@dataclass
class _CoastState:
    kf: object
    box_wh: tuple[float, float]
    class_name: str
    hits: int
    missed: int
    last_measured_frame: int
    last_frame: int
    episode_id: int


def _make_cv_kalman(px: float, py: float, config) -> cv2.KalmanFilter:
    kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
    kf.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=float,
    )
    kf.measurementMatrix = np.eye(2, 4)
    acceleration = np.vstack((0.5 * np.eye(2), np.eye(2)))
    kf.processNoiseCov = config.kalman_acceleration_std ** 2 * (acceleration @ acceleration.T)
    measurement_variance = config.kalman_measurement_std ** 2
    kf.measurementNoiseCov = np.eye(2) * measurement_variance
    kf.errorCovPost = np.diag([
        measurement_variance,
        measurement_variance,
        100 * measurement_variance,
        100 * measurement_variance,
    ])
    kf.statePost = np.array([[px], [py], [0.0], [0.0]], dtype=float)
    return kf


class KalmanTrackCoaster:
    """Maintain per-track CV Kalman Filters to estimate positions during brief tracking losses."""

    def __init__(self, config, width: int, height: int):
        self.config = config
        self.width = int(width)
        self.height = int(height)
        self.states: dict[int, _CoastState] = {}
        self.episodes: int = 0
        self.recovered_episodes: int = 0
        self._episode_records: dict[int, list[dict]] = {}

    def update_measured(
        self,
        frame_id: int,
        track_id: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        class_name: str,
    ) -> None:
        px, py = (x1 + x2) / 2.0, y2
        box_wh = (max(1.0, x2 - x1), max(1.0, y2 - y1))
        state = self.states.get(track_id)
        if state is None or frame_id - state.last_frame != 1:
            self.states[track_id] = _CoastState(
                kf=_make_cv_kalman(px, py, self.config),
                box_wh=box_wh,
                class_name=class_name,
                hits=1,
                missed=0,
                last_measured_frame=frame_id,
                last_frame=frame_id,
                episode_id=0,
            )
            return

        if state.missed > 0:
            self.recovered_episodes += 1
            for rec in self._episode_records.get(state.episode_id, []):
                rec['recovered'] = True

        state.kf.predict()
        state.kf.correct(np.array([[px], [py]], dtype=float))
        state.box_wh = box_wh
        state.class_name = class_name
        state.hits += 1
        state.missed = 0
        state.last_measured_frame = frame_id
        state.last_frame = frame_id
        state.episode_id = 0

    def coast_unseen(self, video_name: str, frame_id: int, seen_track_ids: set[int]) -> list[dict]:
        """Predict 1 step forward for established tracks missing in the current frame."""
        if not self.config.enable_kalman_coast or self.config.max_coast_frames <= 0:
            for tid in list(self.states):
                if tid not in seen_track_ids:
                    del self.states[tid]
            return []

        estimates: list[dict] = []
        expired: list[int] = []
        for tid, state in self.states.items():
            if tid in seen_track_ids:
                continue
            if state.hits < self.config.coast_min_hits or state.missed >= self.config.max_coast_frames:
                expired.append(tid)
                continue

            pred = state.kf.predict()
            est_px, est_py = float(pred[0, 0]), float(pred[1, 0])
            vx, vy = float(pred[2, 0]), float(pred[3, 0])
            w, h = state.box_wh
            ex1, ex2 = est_px - w / 2.0, est_px + w / 2.0
            ey1, ey2 = est_py - h, est_py

            # Stop coasting immediately if estimated object exits frame boundaries.
            if not (0.0 <= est_px < self.width and 0.0 <= est_py < self.height):
                expired.append(tid)
                continue
            cx1 = max(0.0, min(self.width - 1.0, ex1))
            cx2 = max(0.0, min(self.width - 1.0, ex2))
            cy1 = max(0.0, min(self.height - 1.0, ey1))
            cy2 = max(0.0, min(self.height - 1.0, ey2))
            if (cx2 - cx1) * (cy2 - cy1) < 0.25 * (w * h):
                expired.append(tid)
                continue

            if state.missed == 0:
                self.episodes += 1
                state.episode_id = self.episodes
                self._episode_records[state.episode_id] = []

            state.missed += 1
            state.last_frame = frame_id
            record = dict(
                video_id=video_name,
                frame=frame_id,
                track_id=tid,
                **{'class': state.class_name},
                coast_step=state.missed,
                last_measured_frame=state.last_measured_frame,
                x1=cx1,
                y1=cy1,
                x2=cx2,
                y2=cy2,
                px=est_px,
                py=est_py,
                vx=vx,
                vy=vy,
                recovered=False,
            )
            self._episode_records[state.episode_id].append(record)
            estimates.append(record)

        for tid in expired:
            del self.states[tid]
        return estimates

    def stats(self) -> dict:
        return dict(
            kalman_coast_episodes=int(self.episodes),
            kalman_coast_recovered_episodes=int(self.recovered_episodes),
        )


def draw_dashed_rect(
    frame,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash: int = 6,
    gap: int = 4,
) -> None:
    """Draw a dashed rectangle to visually distinguish Kalman-coasted boxes from detections."""
    x1, y1 = pt1
    x2, y2 = pt2
    step = max(1, dash + gap)
    for x in range(x1, x2, step):
        cv2.line(frame, (x, y1), (min(x + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y2), (min(x + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, step):
        cv2.line(frame, (x1, y), (x1, min(y + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y), (x2, min(y + dash, y2)), color, thickness, cv2.LINE_AA)


def evaluate_kalman_coasting(
    coast_df: pd.DataFrame | None,
    labels: pd.DataFrame | None,
    matches: dict,
    diagonal: float,
    coaster_stats: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Evaluate Kalman coasted estimates separately from the 4-method benchmark (zero bias)."""
    stats = dict(coaster_stats or {})
    if coast_df is None or coast_df.empty:
        empty_obs = pd.DataFrame(columns=COAST_COLUMNS)
        empty_sum = pd.DataFrame(columns=COAST_SUMMARY_COLUMNS)
        summary_meta = dict(
            kalman_coast_frames=0,
            kalman_coast_episodes=int(stats.get('kalman_coast_episodes', 0)),
            kalman_coast_recovered_episodes=int(stats.get('kalman_coast_recovered_episodes', 0)),
            kalman_coast_gt_evaluated_frames=0,
            kalman_coast_mean_euclidean_px=None,
            kalman_coast_mean_iou=None,
        )
        return empty_obs, empty_sum, summary_meta

    table = coast_df.copy()
    label_rows = (
        {(int(r.frame), str(r.object_id)): r for r in labels.itertuples()}
        if labels is not None
        else {}
    )
    gt_object_ids, dxs, dys, errs, pcts, ious, gt_occ = [], [], [], [], [], [], []
    for row in table.itertuples():
        obj_id = matches.get((int(row.last_measured_frame), int(row.track_id))) if label_rows else None
        gt = label_rows.get((int(row.frame), str(obj_id))) if obj_id is not None else None
        if gt is None:
            gt_object_ids.append('')
            dxs.append(np.nan)
            dys.append(np.nan)
            errs.append(np.nan)
            pcts.append(np.nan)
            ious.append(np.nan)
            gt_occ.append('')
        else:
            dx = float(row.px - gt.px)
            dy = float(row.py - gt.py)
            err = float(np.hypot(dx, dy))
            iou = box_iou((row.x1, row.y1, row.x2, row.y2), (gt.x1, gt.y1, gt.x2, gt.y2))
            gt_object_ids.append(str(obj_id))
            dxs.append(dx)
            dys.append(dy)
            errs.append(err)
            pcts.append(100.0 * err / diagonal)
            ious.append(iou)
            gt_occ.append(str(gt.occluded))

    table['object_id'] = gt_object_ids
    table['dx'] = dxs
    table['dy'] = dys
    table['euclidean_error'] = errs
    table['euclidean_pct_diagonal'] = pcts
    table['iou'] = ious
    table['gt_occluded'] = gt_occ

    rows = []
    for step, group in table.groupby('coast_step', sort=True):
        valid = group.dropna(subset=['euclidean_error'])
        occ_valid = valid.loc[valid['gt_occluded'].isin({'0', '1'})]
        rows.append(dict(
            coast_step=int(step),
            n_estimated=int(len(group)),
            recovered_fraction=float(group['recovered'].mean()),
            n_gt_present=int(len(valid)),
            occluded_fraction=(
                float((occ_valid['gt_occluded'] == '1').mean()) if not occ_valid.empty else np.nan
            ),
            MAE_coordinate_pixel=(
                float(((valid['dx'].abs() + valid['dy'].abs()) / 2).mean()) if not valid.empty else np.nan
            ),
            Mean_Euclidean_Error_pixel=(
                float(valid['euclidean_error'].mean()) if not valid.empty else np.nan
            ),
            RMSE_2D_pixel=(
                float(np.sqrt((valid['euclidean_error'] ** 2).mean())) if not valid.empty else np.nan
            ),
            P95_Euclidean_Error_pixel=(
                float(valid['euclidean_error'].quantile(0.95)) if not valid.empty else np.nan
            ),
            Mean_Euclidean_pct_diagonal=(
                float(valid['euclidean_pct_diagonal'].mean()) if not valid.empty else np.nan
            ),
            Mean_IoU=(float(valid['iou'].mean()) if not valid.empty else np.nan),
        ))
    summary_df = pd.DataFrame(rows, columns=COAST_SUMMARY_COLUMNS)
    valid_all = table.dropna(subset=['euclidean_error'])
    summary_meta = dict(
        kalman_coast_frames=int(len(table)),
        kalman_coast_episodes=int(stats.get('kalman_coast_episodes', 0)),
        kalman_coast_recovered_episodes=int(stats.get('kalman_coast_recovered_episodes', 0)),
        kalman_coast_gt_evaluated_frames=int(len(valid_all)),
        kalman_coast_mean_euclidean_px=(
            float(valid_all['euclidean_error'].mean()) if not valid_all.empty else None
        ),
        kalman_coast_mean_iou=(float(valid_all['iou'].mean()) if not valid_all.empty else None),
    )
    return table, summary_df, summary_meta


def plot_kalman_coasting(coast_summary: pd.DataFrame, destination: Path) -> None:
    if coast_summary.empty:
        return
    valid = coast_summary.dropna(subset=['Mean_Euclidean_Error_pixel'])
    if valid.empty:
        return
    destination.mkdir(exist_ok=True)
    steps = valid['coast_step'].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].plot(steps, valid['Mean_Euclidean_Error_pixel'], 'o-', color='#ff7f0e', label='Mean Euclidean')
    axes[0].plot(steps, valid['RMSE_2D_pixel'], 's--', color='#d62728', label='2D RMSE')
    axes[0].set(
        title='Kalman coasting error during missed detections',
        xlabel='Consecutive missed frames (coast step)',
        ylabel='Position error (pixels)',
        xticks=steps,
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(steps, valid['Mean_IoU'], 'o-', color='#1f77b4', label='Mean IoU vs GT')
    axes[1].set(
        title='Kalman coasting box IoU vs ground truth',
        xlabel='Consecutive missed frames (coast step)',
        ylabel='Mean IoU',
        ylim=(0, 1.05),
        xticks=steps,
    )
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(destination / 'kalman_coasting_error.png', dpi=150)
    plt.close(fig)
