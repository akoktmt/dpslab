"""Configuration and shared constants for Project 16 (Object Tracking & Trajectory Prediction)."""
from __future__ import annotations

from dataclasses import dataclass
import math

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm'}
COHORTS = {'public_calibration', 'public_test', 'group_added', 'group_test'}
MOTIONS = {
    'steady',
    'turn',
    'speed_change',
    'turn_and_speed_change',
    'slow_or_stopped',
    'unclassified',
}

METHOD_LINEAR = 'Linear Regression'
METHOD_POLY = 'Polynomial Regression'
METHOD_KALMAN = 'Kalman Filter'
METHOD_EKF = 'EKF CTRV'
METHODS = (METHOD_LINEAR, METHOD_POLY, METHOD_KALMAN, METHOD_EKF)

# BGR colors for OpenCV video overlay
METHOD_COLORS = {
    METHOD_LINEAR: (0, 0, 255),      # Red
    METHOD_POLY: (255, 100, 0),      # Blue
    METHOD_KALMAN: (0, 165, 255),    # Orange
    METHOD_EKF: (255, 0, 255),       # Magenta
}
METHOD_PLOT_COLORS = {
    METHOD_LINEAR: '#d62728',
    METHOD_POLY: '#1f77b4',
    METHOD_KALMAN: '#ff7f0e',
    METHOD_EKF: '#9467bd',
}

BOX_COLUMNS = ['x1', 'y1', 'x2', 'y2']
TRACK_COLUMNS = [
    'video_id', 'frame', 'track_id', 'class', 'confidence',
    *BOX_COLUMNS, 'px', 'py',
]
LABEL_COLUMNS = ['frame', 'object_id', *BOX_COLUMNS, 'motion', 'occluded']
SAMPLE_COLUMNS = [
    'video_id', 'track_id', 'segment_id', 'current_frame',
    'history_start_frame', 'history_missing_frames', 'object_id',
    'motion', 'motion_source', 'occluded',
]
PRED_COLUMNS = [
    *SAMPLE_COLUMNS, 'method', 'noise_sigma_px', 'target_frame', 'horizon',
    'horizon_seconds', 'pred_x', 'pred_y', 'reference_x', 'reference_y',
    'dx', 'dy', 'euclidean_error', 'euclidean_pct_diagonal',
]
METRICS = [
    'MAE_coordinate_pixel',
    'Mean_Euclidean_Error_pixel',
    'RMSE_2D_pixel',
    'P95_Euclidean_Error_pixel',
    'Mean_Euclidean_pct_diagonal',
]
AUDIT_COLUMNS = [
    'video_id', 'track_id', 'segment_id', 'observations',
    'insufficient_history', 'history_gap_budget', 'no_future_track',
    'unmatched_origin', 'identity_conflict', 'missing_future_label',
    'eligible_origins',
]
TRACKING_LABEL_COLUMNS = [
    'object_id', 'labeled_boxes', 'matched_boxes', 'unmatched_boxes',
    'matched_fraction', 'consecutive_id_switches',
    'reacquisitions_after_gap', 'reacquisitions_with_new_id',
]
LOCALIZATION_COLUMNS = [
    'frame', 'track_id', 'object_id', 'obs_px', 'obs_py',
    'gt_px', 'gt_py', 'dx', 'dy', 'euclidean_error', 'iou',
]
COAST_COLUMNS = [
    'video_id', 'frame', 'track_id', 'class', 'coast_step', 'last_measured_frame',
    *BOX_COLUMNS, 'px', 'py', 'vx', 'vy', 'recovered',
]


@dataclass(frozen=True)
class Config:
    weights: str = 'yolo11m.pt'
    tracker: str = 'bytetrack.yaml'
    confidence: float = 0.10
    image_size: int = 640
    max_history_gap_frames: int = 2
    classes: tuple[int, ...] = (2,)  # COCO: 0=person, 2=car, 3=motorcycle, 5=bus, 7=truck, 32=sports ball
    ua_detrac_vehicle_types: tuple[str, ...] = ('car',)
    history_window: int = 10
    # Short-term (1, 3, 5) vs long-term (10, 15, 20). Reduce max horizon if tracks are very short.
    horizons: tuple[int, ...] = (1, 3, 5, 10, 15, 20)
    short_term_max_horizon: int = 5
    device: str = 'auto'
    label_iou: float = 0.50
    turn_degrees: float = 25.0
    relative_speed_change: float = 0.35
    min_motion_px_per_frame: float = 1.0
    min_display_speed_px_per_frame: float = 1.0
    trail_display_length: int = 45
    predict_line_thickness: int = 1
    enable_kalman_coast: bool = True
    max_coast_frames: int = 8
    coast_min_hits: int = 5
    stabilize_video: bool = True
    stabilize_smoothing_radius: int = 15
    stabilize_max_shift_px: float = 20.0
    stabilize_max_angle_deg: float = 1.5
    stabilize_border_zoom: float = 1.0
    noise_sigmas_px: tuple[float, ...] = (0.0, 1.0, 3.0, 5.0)
    noise_seed: int = 16
    kalman_measurement_std: float = 3.0   # px
    kalman_acceleration_std: float = 0.8  # px/frame^2
    ekf_turn_acceleration_std: float = 0.01  # rad/frame^2
    ekf_initial_turn_std: float = 0.10    # rad/frame
    calibration_grid: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, 6.0)
    ekf_turn_calibration_grid: tuple[float, ...] = (0.002, 0.005, 0.01, 0.03, 0.08)

    def validate(self) -> None:
        if type(self.history_window) is not int or self.history_window < 2:
            raise ValueError('history_window must be an integer of at least 2.')
        if type(self.image_size) is not int or self.image_size < 32:
            raise ValueError('image_size must be an integer of at least 32.')
        if type(self.max_history_gap_frames) is not int or self.max_history_gap_frames < 0:
            raise ValueError('max_history_gap_frames must be a non-negative integer.')
        if not self.horizons or any(type(h) is not int or h < 1 for h in self.horizons):
            raise ValueError('Prediction horizons must be positive integers.')
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError('Prediction horizons must be distinct.')
        if type(self.short_term_max_horizon) is not int or self.short_term_max_horizon < 1:
            raise ValueError('short_term_max_horizon must be a positive integer.')
        if not self.ua_detrac_vehicle_types or any(not str(v).strip() for v in self.ua_detrac_vehicle_types):
            raise ValueError('ua_detrac_vehicle_types must contain at least one non-empty string.')
        if not 0 < self.confidence <= 1 or not 0 < self.label_iou <= 1:
            raise ValueError('confidence and label_iou must be in (0, 1].')
        if not 0 < self.turn_degrees <= 180:
            raise ValueError('turn_degrees must be in (0, 180].')
        positive = (
            self.min_motion_px_per_frame,
            self.relative_speed_change,
            self.kalman_measurement_std,
            self.kalman_acceleration_std,
            self.ekf_turn_acceleration_std,
            self.ekf_initial_turn_std,
            *self.calibration_grid,
            *self.ekf_turn_calibration_grid,
        )
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError('Motion, Kalman, and calibration parameters must be finite and positive.')
        if not math.isfinite(self.min_display_speed_px_per_frame) or self.min_display_speed_px_per_frame < 0:
            raise ValueError('min_display_speed_px_per_frame must be finite and non-negative.')
        if type(self.trail_display_length) is not int or self.trail_display_length < 2:
            raise ValueError('trail_display_length must be an integer of at least 2.')
        if type(self.predict_line_thickness) is not int or self.predict_line_thickness < 1:
            raise ValueError('predict_line_thickness must be a positive integer.')
        if type(self.enable_kalman_coast) is not bool:
            raise ValueError('enable_kalman_coast must be a boolean.')
        if type(self.max_coast_frames) is not int or self.max_coast_frames < 0:
            raise ValueError('max_coast_frames must be a non-negative integer.')
        if type(self.coast_min_hits) is not int or self.coast_min_hits < 2:
            raise ValueError('coast_min_hits must be an integer of at least 2.')
        if type(self.stabilize_video) is not bool:
            raise ValueError('stabilize_video must be a boolean.')
        if type(self.stabilize_smoothing_radius) is not int or self.stabilize_smoothing_radius < 1:
            raise ValueError('stabilize_smoothing_radius must be a positive integer.')
        if not math.isfinite(self.stabilize_max_shift_px) or self.stabilize_max_shift_px < 0:
            raise ValueError('stabilize_max_shift_px must be finite and non-negative.')
        if not math.isfinite(self.stabilize_max_angle_deg) or not 0 <= self.stabilize_max_angle_deg <= 15:
            raise ValueError('stabilize_max_angle_deg must be in [0, 15].')
        if not math.isfinite(self.stabilize_border_zoom) or not 1.0 <= self.stabilize_border_zoom <= 1.2:
            raise ValueError('stabilize_border_zoom must be in [1.0, 1.2].')
        if (
            0 not in self.noise_sigmas_px
            or len(set(self.noise_sigmas_px)) != len(self.noise_sigmas_px)
            or any(not math.isfinite(v) or v < 0 for v in self.noise_sigmas_px)
        ):
            raise ValueError('Noise levels must be finite, non-negative, distinct, and include zero.')
        if type(self.noise_seed) is not int or self.noise_seed < 0:
            raise ValueError('noise_seed must be a non-negative integer.')
