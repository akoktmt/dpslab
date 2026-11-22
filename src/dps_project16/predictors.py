"""Trajectory prediction models: Linear Regression, Polynomial deg-2, Kalman CV, and EKF CTRV."""
from __future__ import annotations

import cv2
import numpy as np

from .config import METHOD_EKF, METHOD_KALMAN, METHOD_LINEAR, METHOD_POLY


def _validate_history(history, max_horizon: int) -> np.ndarray:
    observations = np.asarray(list(history), dtype=float)
    if (
        observations.ndim != 2
        or observations.shape[1] != 3
        or len(observations) < 2
        or not np.isfinite(observations).all()
    ):
        raise ValueError('Expected at least two finite (frame, x, y) observations.')
    times = observations[:, 0]
    if (times < 0).any() or (times % 1 != 0).any() or (np.diff(times) <= 0).any():
        raise ValueError('History frames must be non-negative integers in strictly increasing order.')
    if type(max_horizon) is not int or max_horizon < 1:
        raise ValueError('max_horizon must be a positive integer.')
    return observations


def predict_linear(history, max_horizon: int) -> list[dict]:
    """Ordinary least squares (degree 1) for x(t), y(t) using past observations only."""
    observations = _validate_history(history, max_horizon)
    current_frame = int(observations[-1, 0])
    times = observations[:, 0] - current_frame
    design = np.column_stack([np.ones(len(times)), times])
    coefficients = np.linalg.lstsq(design, observations[:, 1:3], rcond=None)[0]
    horizons = np.arange(1, max_horizon + 1, dtype=float)
    positions = np.column_stack([np.ones(len(horizons)), horizons]) @ coefficients
    return [
        {'frame': int(current_frame + h), 'px': float(x), 'py': float(y)}
        for h, (x, y) in zip(horizons.astype(int), positions)
    ]


def predict_polynomial(history, max_horizon: int, degree: int = 2) -> list[dict]:
    """Quadratic OLS for x(t), y(t) capturing constant acceleration, past data only."""
    observations = _validate_history(history, max_horizon)
    effective_degree = min(int(degree), len(observations) - 1)
    current_frame = int(observations[-1, 0])
    times = observations[:, 0] - current_frame
    design = np.vander(times, N=effective_degree + 1, increasing=True)
    coefficients = np.linalg.lstsq(design, observations[:, 1:3], rcond=None)[0]
    horizons = np.arange(1, max_horizon + 1, dtype=float)
    positions = np.vander(horizons, N=effective_degree + 1, increasing=True) @ coefficients
    return [
        {'frame': int(current_frame + h), 'px': float(x), 'py': float(y)}
        for h, (x, y) in zip(horizons.astype(int), positions)
    ]


def predict_kalman(history, max_horizon: int, config) -> list[dict]:
    """Filter timestamped observations and forecast a 4-state constant-velocity model."""
    observations = _validate_history(history, max_horizon)
    current_frame = int(observations[-1, 0])
    points = observations[:, 1:3]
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
    kf.statePost = np.array([[points[0, 0]], [points[0, 1]], [0.0], [0.0]])
    elapsed = np.diff(observations[:, 0]).astype(int)
    for frame_steps, measurement in zip(elapsed, points[1:]):
        for _ in range(frame_steps):
            kf.predict()
        kf.correct(measurement.reshape(2, 1))

    predictions = []
    for horizon in range(1, max_horizon + 1):
        x, y = kf.predict()[:2, 0]
        predictions.append({'frame': current_frame + horizon, 'px': float(x), 'py': float(y)})
    return predictions


def ctrv_transition(state: np.ndarray, dt: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Image-plane CTRV transition and analytic Jacobian for [x, y, v, heading, turn_rate]."""
    x, y, speed, heading, turn_rate = state
    half_turn = 0.5 * turn_rate * dt
    if abs(half_turn) < 1e-4:
        sinc = 1 - half_turn ** 2 / 6 + half_turn ** 4 / 120
        sinc_derivative = -half_turn / 3 + half_turn ** 3 / 30
    else:
        sinc = np.sin(half_turn) / half_turn
        sinc_derivative = (half_turn * np.cos(half_turn) - np.sin(half_turn)) / half_turn ** 2
    mid_heading = heading + half_turn
    cosine, sine = np.cos(mid_heading), np.sin(mid_heading)
    distance = speed * dt * sinc
    result = np.array([
        x + distance * cosine,
        y + distance * sine,
        speed,
        heading + turn_rate * dt,
        turn_rate,
    ])
    jacobian = np.eye(5)
    jacobian[0, 2] = dt * sinc * cosine
    jacobian[1, 2] = dt * sinc * sine
    jacobian[0, 3] = -distance * sine
    jacobian[1, 3] = distance * cosine
    jacobian[0, 4] = 0.5 * speed * dt ** 2 * (sinc_derivative * cosine - sinc * sine)
    jacobian[1, 4] = 0.5 * speed * dt ** 2 * (sinc_derivative * sine + sinc * cosine)
    jacobian[3, 4] = dt
    return result, jacobian


def predict_ekf(history, max_horizon: int, config) -> list[dict]:
    """Position-only EKF for image-plane constant turn rate and speed (CTRV)."""
    observations = _validate_history(history, max_horizon)
    times, points = observations[:, 0], observations[:, 1:3]

    interval = times[1] - times[0]
    displacement = points[1] - points[0]
    speed = np.linalg.norm(displacement) / interval
    heading = np.arctan2(displacement[1], displacement[0]) if speed > 1e-8 else 0.0
    state = np.array([*points[1], speed, heading, 0.0])
    variance = config.kalman_measurement_std ** 2
    covariance = np.diag([
        variance,
        variance,
        2 * variance / interval ** 2,
        np.pi ** 2,
        config.ekf_initial_turn_std ** 2,
    ])
    measurement_matrix = np.eye(2, 5)
    measurement_noise = np.eye(2) * variance
    process_variances = np.diag([
        config.kalman_acceleration_std ** 2,
        config.ekf_turn_acceleration_std ** 2,
    ])
    identity = np.eye(5)

    for previous, current, position in zip(times[1:-1], times[2:], points[2:]):
        for _ in range(int(current - previous)):
            predicted, jacobian = ctrv_transition(state)
            cosine, sine = np.cos(state[3]), np.sin(state[3])
            noise_map = np.array([
                [0.5 * cosine, 0],
                [0.5 * sine, 0],
                [1, 0],
                [0, 0.5],
                [0, 1],
            ])
            covariance = jacobian @ covariance @ jacobian.T + noise_map @ process_variances @ noise_map.T
            state = predicted
        innovation = position - measurement_matrix @ state
        innovation_covariance = measurement_matrix @ covariance @ measurement_matrix.T + measurement_noise
        gain = np.linalg.solve(innovation_covariance, measurement_matrix @ covariance).T
        state = state + gain @ innovation
        state[3] = (state[3] + np.pi) % (2 * np.pi) - np.pi
        correction = identity - gain @ measurement_matrix
        covariance = correction @ covariance @ correction.T + gain @ measurement_noise @ gain.T
        covariance = 0.5 * (covariance + covariance.T)

    predictions = []
    for horizon in range(1, max_horizon + 1):
        state, _ = ctrv_transition(state)
        predictions.append(dict(frame=int(times[-1]) + horizon, px=float(state[0]), py=float(state[1])))
    return predictions


def predictors(config) -> dict:
    return {
        METHOD_LINEAR: predict_linear,
        METHOD_POLY: predict_polynomial,
        METHOD_KALMAN: lambda history, horizon: predict_kalman(history, horizon, config),
        METHOD_EKF: lambda history, horizon: predict_ekf(history, horizon, config),
    }
