"""Plotting, CSV exports, and HTML/Markdown reporting."""
from __future__ import annotations

import html
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .coasting import evaluate_kalman_coasting, plot_kalman_coasting
from .config import AUDIT_COLUMNS, METHOD_PLOT_COLORS, METHODS, METRICS, SAMPLE_COLUMNS
from .evaluation import (
    build_evaluation_samples,
    evaluate_labeled_tracking,
    evaluate_predictors,
    evaluate_tracking_localization,
    evaluate_tracking_noise_ablation,
    list_tracking_gaps,
    prepare_tracking,
    summarize_evaluation,
    tag_horizon_regime,
)
from .labels import match_annotations


def ordered_methods(present) -> list[str]:
    present_set = set(present)
    ordered = [m for m in METHODS if m in present_set]
    extras = sorted(m for m in present_set if m not in ordered)
    return ordered + extras


def plot_results(summary, noise, by_motion_plot, tracking_ablation, config, destination: Path) -> None:
    destination.mkdir(exist_ok=True)
    # 1. Error vs horizon (short-term -> long-term)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    horizons = sorted(summary['horizon'].unique())
    for method in ordered_methods(summary['method']):
        rows = summary.loc[summary['method'] == method].sort_values('horizon')
        color = METHOD_PLOT_COLORS.get(method)
        for ax, metric, label in zip(axes, METRICS[1:3], ('Mean Euclidean error', '2D RMSE')):
            ax.plot(rows['horizon'], rows[metric], 'o-', label=method, color=color)
            ax.set(xlabel='Prediction horizon (frames)', ylabel=f'{label} (pixels)', xticks=horizons)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    for ax in axes:
        if any(h > config.short_term_max_horizon for h in horizons):
            ax.axvline(config.short_term_max_horizon + 0.5, color='#666666', linestyle='--', linewidth=1)
    fig.tight_layout()
    fig.savefig(destination / 'error_by_horizon.png', dpi=150)
    plt.close(fig)

    # 2. Synthetic noise sensitivity across horizons (compact grid)
    noise_horizons = sorted(noise['horizon'].unique())
    ncols = min(3, len(noise_horizons))
    nrows = math.ceil(len(noise_horizons) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), squeeze=False)
    flat_axes = axes.ravel()
    for ax, horizon in zip(flat_axes, noise_horizons):
        subset = noise.loc[noise['horizon'] == horizon]
        for method in ordered_methods(subset['method']):
            rows = subset.loc[subset['method'] == method].sort_values('noise_sigma_px')
            ax.plot(
                rows['noise_sigma_px'],
                rows[METRICS[1]],
                'o-',
                label=method,
                color=METHOD_PLOT_COLORS.get(method),
            )
        ax.set(
            title=f'+{horizon} frames',
            xlabel='Synthetic noise σ (pixels)',
            ylabel='Mean Euclidean error (pixels)',
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in flat_axes[len(noise_horizons):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(destination / 'noise_sensitivity.png', dpi=150)
    plt.close(fig)

    # 3. Error by motion category (short-term vs long-term representative horizons)
    if not by_motion_plot.empty:
        short_candidates = [h for h in horizons if h <= config.short_term_max_horizon]
        short_h = max(short_candidates) if short_candidates else min(horizons)
        long_h = max(horizons)
        chosen = list(dict.fromkeys([short_h, long_h]))
        categories = [
            m
            for m in ('steady', 'turn', 'speed_change', 'turn_and_speed_change', 'slow_or_stopped', 'unclassified')
            if m in set(by_motion_plot['motion'])
        ]
        methods = ordered_methods(by_motion_plot['method'])
        fig, axes = plt.subplots(1, len(chosen), figsize=(6.2 * len(chosen), 4.2), squeeze=False)
        x = np.arange(len(categories))
        width = 0.8 / max(1, len(methods))
        for ax, horizon in zip(axes[0], chosen):
            sub = by_motion_plot.loc[by_motion_plot['horizon'] == horizon]
            for idx, method in enumerate(methods):
                vals = []
                for cat in categories:
                    match = sub.loc[(sub['motion'] == cat) & (sub['method'] == method), METRICS[1]]
                    vals.append(float(match.iloc[0]) if not match.empty else 0.0)
                offset = (idx - (len(methods) - 1) / 2) * width
                ax.bar(x + offset, vals, width, label=method, color=METHOD_PLOT_COLORS.get(method))
            ax.set(title=f'Error by motion (+{horizon} frames)', ylabel='Mean Euclidean error (pixels)')
            ax.set_xticks(x)
            ax.set_xticklabels(categories, rotation=20, ha='right', fontsize=8)
            ax.grid(axis='y', alpha=0.25)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(destination / 'error_by_motion.png', dpi=150)
        plt.close(fig)

    # 4. Real tracking noise ablation (clean GT history vs observed tracker history)
    if not tracking_ablation.empty and len(tracking_ablation['history_source'].unique()) == 2:
        methods = ordered_methods(tracking_ablation['method'])
        ncols = min(2, len(methods))
        nrows = math.ceil(len(methods) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), squeeze=False)
        flat_axes = axes.ravel()
        for ax, method in zip(flat_axes, methods):
            sub = tracking_ablation.loc[tracking_ablation['method'] == method]
            for source, style, label in [
                ('ground_truth_clean', 'o--', 'Clean GT history (no tracking noise)'),
                ('tracker_observed', 's-', 'Observed tracker history (real noise)'),
            ]:
                rows = sub.loc[sub['history_source'] == source].sort_values('horizon')
                if not rows.empty:
                    ax.plot(rows['horizon'], rows[METRICS[1]], style, label=label)
            ax.set(
                title=method,
                xlabel='Prediction horizon (frames)',
                ylabel='Mean Euclidean error (pixels)',
                xticks=horizons,
            )
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        for ax in flat_axes[len(methods):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(destination / 'tracking_noise_ablation.png', dpi=150)
        plt.close(fig)


def plot_batch_comparison(comparison_df: pd.DataFrame, destination: Path) -> None:
    if comparison_df.empty:
        return
    panels = list(
        comparison_df[['cohort', 'reference']]
        .drop_duplicates()
        .sort_values(['cohort', 'reference'])
        .itertuples(index=False, name=None)
    )
    if not panels:
        return
    destination.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.0), squeeze=False)
    for ax, (cohort, reference) in zip(axes[0], panels):
        sub = comparison_df.loc[
            (comparison_df['cohort'] == cohort) & (comparison_df['reference'] == reference)
        ]
        horizons = sorted(sub['horizon'].unique())
        for method in ordered_methods(sub['method']):
            rows = sub.loc[sub['method'] == method].sort_values('horizon')
            ax.plot(
                rows['horizon'],
                rows['Mean_Euclidean_pct_diagonal'],
                'o-',
                label=method,
                color=METHOD_PLOT_COLORS.get(method),
            )
        ax.set(
            title=f'{cohort} ({reference})',
            xlabel='Prediction horizon (frames)',
            ylabel='Mean Euclidean error (% diagonal)',
            xticks=horizons,
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination / 'comparison_by_source.png', dpi=150)
    plt.close(fig)


def plot_calibration_comparison(cal_df: pd.DataFrame, destination: Path) -> None:
    if cal_df.empty:
        return
    destination.mkdir(exist_ok=True)
    cohorts = sorted(cal_df['cohort'].unique())
    methods = ordered_methods(cal_df['method'])
    fig, axes = plt.subplots(
        len(methods), len(cohorts), figsize=(5.2 * len(cohorts), 3.6 * len(methods)), squeeze=False,
    )
    stage_styles = {
        'default_uncalibrated': ('o:', '#7f7f7f'),
        'public_only': ('s--', '#1f77b4'),
        'public_plus_group_added': ('^-', '#2ca02c'),
    }
    for r, method in enumerate(methods):
        for c, cohort in enumerate(cohorts):
            ax = axes[r, c]
            sub = cal_df.loc[(cal_df['method'] == method) & (cal_df['cohort'] == cohort)]
            horizons = sorted(sub['horizon'].unique())
            for stage in ('default_uncalibrated', 'public_only', 'public_plus_group_added'):
                rows = sub.loc[sub['stage'] == stage].sort_values('horizon')
                if not rows.empty:
                    style, color = stage_styles[stage]
                    ax.plot(
                        rows['horizon'],
                        rows['Mean_Euclidean_pct_diagonal'],
                        style,
                        label=stage,
                        color=color,
                    )
            ax.set(
                title=f'{method} · {cohort}',
                xlabel='Horizon (frames)',
                ylabel='Mean Euclidean (% diag)',
                xticks=horizons,
            )
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination / 'calibration_before_after.png', dpi=150)
    plt.close(fig)


def save_evaluation(
    raw,
    labels,
    fps: float,
    diagonal: float,
    config,
    bundle: Path,
    coast_df=None,
    coaster_stats: dict | None = None,
):
    tables = bundle / 'tables'
    tables.mkdir(exist_ok=True)
    observations = (
        raw.assign(segment_id=pd.Series(dtype=int))
        if raw.empty
        else prepare_tracking(raw, config.max_history_gap_frames)
    )
    matches = match_annotations(observations, labels, config.label_iou) if labels is not None else {}
    samples, audit = build_evaluation_samples(observations, labels, config, matches=matches)
    by_object, tracking_quality = evaluate_labeled_tracking(labels, matches)
    loc_table, loc_summary = evaluate_tracking_localization(observations, labels, matches)
    coast_obs, coast_summary, coast_meta = evaluate_kalman_coasting(
        coast_df, labels, matches, diagonal, coaster_stats=coaster_stats,
    )
    gaps = list_tracking_gaps(observations, fps)
    evaluations = evaluate_predictors(samples, fps, diagonal, config)
    clean = evaluations.loc[evaluations['noise_sigma_px'] == 0]
    keys = ['method', 'horizon', 'horizon_seconds']
    summary = summarize_evaluation(clean, keys)
    regime_summary = summarize_evaluation(tag_horizon_regime(clean, config), ['horizon_regime', 'method'])
    noise = summarize_evaluation(evaluations, ['noise_sigma_px', *keys])
    per_track = summarize_evaluation(clean, ['track_id', *keys])
    macro = per_track.groupby(keys, as_index=False)[METRICS].mean()
    macro = macro.rename(columns={metric: 'Mean_per_track_' + metric for metric in METRICS})
    by_motion = summarize_evaluation(clean, ['motion', 'motion_source', *keys])
    by_motion_plot = summarize_evaluation(clean, ['motion', 'method', 'horizon'])
    by_occlusion = summarize_evaluation(
        clean.loc[clean['occluded'].isin({'0', '1'})], ['occluded', *keys],
    )
    tracking_ablation = evaluate_tracking_noise_ablation(samples, labels, fps, diagonal, config)

    tables_to_save = {
        'tracking_observations': observations,
        'sample_manifest': pd.DataFrame(samples, columns=SAMPLE_COLUMNS),
        'segment_audit': audit,
        'tracking_gaps': gaps,
        'tracking_labeled_objects': by_object,
        'tracking_localization_error': loc_table,
        'kalman_coasting_observations': coast_obs,
        'kalman_coasting_summary': coast_summary,
        'predictions': evaluations,
        'summary_pooled': summary,
        'summary_horizon_regime': regime_summary,
        'summary_per_track': per_track,
        'summary_macro': macro,
        'summary_by_motion': by_motion,
        'summary_by_occlusion': by_occlusion,
        'summary_by_noise': noise,
        'summary_tracking_noise_ablation': tracking_ablation,
        'worst_predictions': clean.nlargest(20, 'euclidean_error') if not clean.empty else clean,
    }
    for name, table in tables_to_save.items():
        table.to_csv(tables / f'{name}.csv', index=False, encoding='utf-8-sig')
    if samples:
        plot_results(summary, noise, by_motion_plot, tracking_ablation, config, bundle / 'plots')
    plot_kalman_coasting(coast_summary, bundle / 'plots')
    n_tracks = int(observations['track_id'].nunique())
    coverage = dict(
        observations=len(observations),
        tracks=n_tracks,
        segments=len(audit),
        observed_gaps=len(gaps),
        short_observed_gaps=int(gaps['missing_frames'].between(1, config.max_history_gap_frames).sum()),
        gap_splits=len(audit) - n_tracks,
        eligible_histories_with_gaps=sum(sample['history_missing_frames'] > 0 for sample in samples),
        eligible_tracks=int(clean['track_id'].nunique()),
        **{column: int(audit[column].sum()) for column in AUDIT_COLUMNS[4:]},
    )
    coverage['eligible_origin_fraction'] = len(samples) / len(observations) if len(observations) else None
    coverage['labeled_boxes'] = len(labels) if labels is not None else None
    coverage.update(tracking_quality)
    coverage.update(loc_summary)
    coverage.update(coast_meta)
    return evaluations, samples, coverage


def render_report(bundle: Path, metadata: dict) -> None:
    video_id = html.escape(metadata['video_id'])
    cohort = html.escape(str(metadata['cohort']))
    video_path = metadata['prediction_video']
    title = f'Project 16 · {video_id}'
    reference = (
        'Independently annotated bounding boxes'
        if metadata['reference'] == 'independent_label'
        else 'Tracker boxes (proxy reference)'
    )
    table_specs = [
        ('Error by forecast horizon', 'summary_pooled'),
        ('Short-term vs long-term forecast', 'summary_horizon_regime'),
        ('Error by motion category', 'summary_by_motion'),
        ('Real tracking noise ablation (GT vs tracker history)', 'summary_tracking_noise_ablation'),
        ('Error by annotated occlusion', 'summary_by_occlusion'),
        ('Sensitivity to synthetic coordinate noise', 'summary_by_noise'),
        ('Kalman coasting during tracking loss (separate from 4-method benchmark)', 'kalman_coasting_summary'),
    ]
    coverage = pd.DataFrame(metadata['coverage'].items(), columns=['Metric', 'Value'])
    coverage = coverage.to_html(index=False, border=0)
    sections, markdown_tables = [], []
    for heading, filename in table_specs:
        table = pd.read_csv(bundle / 'tables' / f'{filename}.csv')
        if not table.empty:
            sections.append(
                f'<h2>{heading}</h2>'
                + table.to_html(index=False, float_format=lambda x: f'{x:.4f}', border=0)
            )
            markdown_tables.append(f'## {heading}\n\n' + table.to_string(index=False))
    if not sections:
        sections.append('<p>No eligible evaluation samples. See segment_audit.csv.</p>')
    charts = ''.join(
        f'<img src="plots/{p.name}" alt="{p.stem}">'
        for p in sorted((bundle / 'plots').glob('*.png'))
    )
    links = ''.join(
        f'<li><a href="tables/{p.name}">{p.name}</a></li>'
        for p in sorted((bundle / 'tables').glob('*.csv'))
    )
    warnings = ''.join(f'<p>{html.escape(warning)}</p>' for warning in metadata['warnings'])
    stab = metadata.get('stabilization') or {}
    if not stab.get('enabled'):
        stab_line = 'Disabled'
    elif stab.get('applied'):
        stab_line = (
            f"Applied (radius={stab['smoothing_radius_frames']}f, "
            f"raw shake RMS={stab['raw_shake_rms_px']:.2f} px, "
            f"max correction={stab['max_shift_applied_px']:.2f} px / "
            f"{stab['max_angle_applied_deg']:.2f}°)"
        )
    else:
        stab_line = (
            f"Enabled · skipped ({stab.get('reason', 'already_steady')}, "
            f"raw shake RMS={stab.get('raw_shake_rms_px', 0.0):.2f} px)"
        )
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#173042}}
table{{border-collapse:collapse;display:block;overflow-x:auto;margin:20px 0;font-size:14px}}
td,th{{border:1px solid #ccd7de;padding:8px;text-align:left}}th{{background:#eaf2f7}}
video,img{{max-width:100%;margin:12px 0}}h1,h2{{color:#155e75}}
@media print{{video{{display:none}}body{{margin:0}}}}</style></head>
<body><h1>{title}</h1>
<p>Cohort {cohort}. {metadata['width']} × {metadata['height']} px,
{metadata['fps']:g} FPS, {metadata['processed_frames']} frames.</p>
<p>Pre-processing stabilization: {html.escape(stab_line)}.</p>
<p>Weights {html.escape(str(metadata['config']['weights']))}. Tracker {html.escape(metadata['config']['tracker'])}. Evaluation reference {reference}.</p>
<p>Green: tracked object. Dashed amber: Kalman-estimated box during tracking loss. Yellow: detection without an ID. Cyan/amber: history trail. Red: Linear Regression. Blue: Polynomial Regression. Orange: Kalman Filter. Magenta: EKF CTRV.</p>
{warnings}<video controls preload="metadata" src="{video_path}"></video>
<h2>Coverage & Tracking Quality</h2>{coverage}
{''.join(sections)}{charts}
<h2>Result files</h2><ul>{links}<li><a href="config.json">config.json</a></li></ul>
</body></html>'''
    (bundle / 'report.html').write_text(document, encoding='utf-8')
    text = [
        f"# Project 16 · {metadata['video_id']}",
        f"Cohort {metadata['cohort']}. Evaluation reference {reference}.",
        f"Pre-processing stabilization: {stab_line}.",
        *metadata['warnings'],
        '## Coverage & Tracking Quality',
        pd.DataFrame(metadata['coverage'].items()).to_string(index=False, header=False),
        *markdown_tables,
    ]
    if not sections or not markdown_tables:
        text.append('No eligible evaluation samples.')
    (bundle / 'report.md').write_text('\n\n'.join(text) + '\n', encoding='utf-8')
