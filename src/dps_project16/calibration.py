"""Cohort-balanced Kalman Filter & EKF CTRV parameter calibration (before vs after adding group data)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import COHORTS, METHOD_EKF, METHOD_KALMAN
from .evaluation import evaluate_predictors, summarize_evaluation
from .predictors import predictors
from .reporting import plot_calibration_comparison


def _eval_single_method(cases: list[dict], config, method_name: str) -> pd.DataFrame:
    method_fn = predictors(config)[method_name]
    parts = [
        evaluate_predictors(
            case['samples'],
            case['fps'],
            case['diagonal'],
            config,
            methods={method_name: method_fn},
            sigmas=(0.0,),
        ).assign(cohort=case['cohort'])
        for case in cases
    ]
    return pd.concat(parts, ignore_index=True)


def _cohort_balanced_score(rows: pd.DataFrame, active_cohorts: set[str]) -> tuple[float, float, int, int]:
    selected = rows.loc[rows['cohort'].isin(active_cohorts)]
    cohort_means = selected.groupby('cohort')['euclidean_pct_diagonal'].mean()
    return (
        float(cohort_means.mean()),
        float(selected['euclidean_pct_diagonal'].mean()),
        int(len(selected)),
        int(selected['video_id'].nunique()),
    )


def run_calibration(cases: list[dict], config, run_dir: Path) -> str:
    cases = [case for case in cases if case['cohort'] in COHORTS]
    labeled = [case for case in cases if case['reference'] == 'independent_label' and case['samples']]
    available = {case['cohort'] for case in labeled}
    missing = {'public_calibration', 'group_added'} - available
    test_cohorts = available & {'public_test', 'group_test'}
    files_by_digest = defaultdict(set)
    for case in cases:
        files_by_digest[case['source_sha256']].add(case['cohort'])
    if any(len(cohorts) > 1 for cohorts in files_by_digest.values()):
        return 'Calibration skipped because the same video appears in multiple cohorts.'
    if missing or not test_cohorts or not config.calibration_grid or not config.ekf_turn_calibration_grid:
        return (
            'Calibration requires eligible labeled samples in public_calibration, '
            'group_added, and at least one test cohort, as well as non-empty parameter grids.'
        )

    calibration_cases = [case for case in labeled if case['cohort'] in {'public_calibration', 'group_added'}]
    test_cases = [case for case in labeled if case['cohort'] in test_cohorts]
    stages = {
        'public_only': {'public_calibration'},
        'public_plus_group_added': {'public_calibration', 'group_added'},
    }
    accel_grid = sorted(set((*config.calibration_grid, config.kalman_acceleration_std)))
    turn_grid = sorted(set((*config.ekf_turn_calibration_grid, config.ekf_turn_acceleration_std)))

    grid_records = []
    # 1. Grid search for Kalman Filter (kalman_acceleration_std)
    for a_std in accel_grid:
        cfg = replace(config, kalman_acceleration_std=a_std)
        rows = _eval_single_method(calibration_cases, cfg, METHOD_KALMAN)
        for stage, cohorts in stages.items():
            bal, pooled, n_pred, n_vid = _cohort_balanced_score(rows, cohorts)
            grid_records.append(dict(
                method=METHOD_KALMAN,
                stage=stage,
                kalman_acceleration_std=a_std,
                ekf_turn_acceleration_std=np.nan,
                n_predictions=n_pred,
                n_videos=n_vid,
                cohort_balanced_pct_diagonal=bal,
                pooled_mean_pct_diagonal=pooled,
            ))

    # 2. Coordinate search for EKF CTRV: sweep acceleration std first, then turn acceleration std
    ekf_stage1 = []
    for a_std in accel_grid:
        cfg = replace(config, kalman_acceleration_std=a_std)
        rows = _eval_single_method(calibration_cases, cfg, METHOD_EKF)
        for stage, cohorts in stages.items():
            bal, pooled, n_pred, n_vid = _cohort_balanced_score(rows, cohorts)
            rec = dict(
                method=METHOD_EKF,
                stage=stage,
                kalman_acceleration_std=a_std,
                ekf_turn_acceleration_std=config.ekf_turn_acceleration_std,
                n_predictions=n_pred,
                n_videos=n_vid,
                cohort_balanced_pct_diagonal=bal,
                pooled_mean_pct_diagonal=pooled,
            )
            ekf_stage1.append(rec)
            grid_records.append(rec)

    ekf_stage1_df = pd.DataFrame(ekf_stage1)
    best_ekf_accel = {}
    for stage, cand in ekf_stage1_df.groupby('stage'):
        best_row = cand.sort_values(['cohort_balanced_pct_diagonal', 'kalman_acceleration_std']).iloc[0]
        best_ekf_accel[stage] = float(best_row['kalman_acceleration_std'])

    for a_std in sorted(set(best_ekf_accel.values())):
        for t_std in turn_grid:
            if t_std == config.ekf_turn_acceleration_std:
                continue
            cfg = replace(config, kalman_acceleration_std=a_std, ekf_turn_acceleration_std=t_std)
            rows = _eval_single_method(calibration_cases, cfg, METHOD_EKF)
            for stage, cohorts in stages.items():
                if best_ekf_accel[stage] != a_std:
                    continue
                bal, pooled, n_pred, n_vid = _cohort_balanced_score(rows, cohorts)
                grid_records.append(dict(
                    method=METHOD_EKF,
                    stage=stage,
                    kalman_acceleration_std=a_std,
                    ekf_turn_acceleration_std=t_std,
                    n_predictions=n_pred,
                    n_videos=n_vid,
                    cohort_balanced_pct_diagonal=bal,
                    pooled_mean_pct_diagonal=pooled,
                ))

    scores = pd.DataFrame(grid_records)
    scores.to_csv(run_dir / 'calibration_grid.csv', index=False, encoding='utf-8-sig')

    comparison = []
    for method_name in (METHOD_KALMAN, METHOD_EKF):
        stage_params = {
            'default_uncalibrated': (config.kalman_acceleration_std, config.ekf_turn_acceleration_std),
        }
        for stage in ('public_only', 'public_plus_group_added'):
            cand = scores.loc[(scores['method'] == method_name) & (scores['stage'] == stage)]
            best = cand.sort_values(
                ['cohort_balanced_pct_diagonal', 'kalman_acceleration_std', 'ekf_turn_acceleration_std'],
                na_position='first',
            ).iloc[0]
            a_std = float(best['kalman_acceleration_std'])
            t_std = (
                config.ekf_turn_acceleration_std
                if pd.isna(best['ekf_turn_acceleration_std'])
                else float(best['ekf_turn_acceleration_std'])
            )
            stage_params[stage] = (a_std, t_std)

        for stage, (a_std, t_std) in stage_params.items():
            cfg = replace(config, kalman_acceleration_std=a_std, ekf_turn_acceleration_std=t_std)
            held_out = _eval_single_method(test_cases, cfg, method_name)
            summary = summarize_evaluation(held_out, ['cohort', 'method', 'horizon'])
            comparison.append(summary.assign(
                stage=stage,
                kalman_acceleration_std=a_std,
                ekf_turn_acceleration_std=(t_std if method_name == METHOD_EKF else np.nan),
            ))

    comparison_df = pd.concat(comparison, ignore_index=True)
    comparison_df.to_csv(run_dir / 'calibration_before_after.csv', index=False, encoding='utf-8-sig')
    plot_calibration_comparison(comparison_df, run_dir / 'plots')
    return (
        'Evaluated default, public_only, and public_plus_group_added configurations '
        'for Kalman Filter and EKF CTRV on held-out labeled test cohorts.'
    )
