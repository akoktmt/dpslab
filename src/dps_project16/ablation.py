"""Resolution and frame-rate (FPS) sensitivity ablation study."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from .config import Config, LABEL_COLUMNS, METHOD_PLOT_COLORS
from .evaluation import summarize_evaluation
from .labels import load_annotations
from .pipeline import process_video
from .reporting import ordered_methods
from .utils import make_detector, now, resolve_device


def _create_degraded_video(video: Path, dest_dir: Path, scale: float = 1.0, stride: int = 1, config=None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    new_w = max(32, int(round(width * scale)) // 2 * 2)
    new_h = max(32, int(round(height * scale)) // 2 * 2)
    sx, sy = new_w / width, new_h / height
    new_fps = fps / stride
    tag = f'{video.stem}_s{int(round(scale * 100))}_f{stride}'
    out_video = dest_dir / f'{tag}.mp4'
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*'mp4v'), new_fps, (new_w, new_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot create degraded video: {out_video}')
    src_idx, dst_idx = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if src_idx % stride == 0:
                if (new_w, new_h) != (width, height):
                    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                    frame = cv2.resize(frame, (new_w, new_h), interpolation=interp)
                writer.write(frame)
                dst_idx += 1
            src_idx += 1
    finally:
        cap.release()
        writer.release()

    labels, _, _ = load_annotations(video, config=config)
    if labels is not None and not labels.empty:
        sub = labels.loc[(labels['frame'] % stride == 0) & ((labels['frame'] // stride) < dst_idx)].copy()
        sub['frame'] = (sub['frame'] // stride).astype(int)
        sub['x1'] = sub['x1'] * sx
        sub['x2'] = sub['x2'] * sx
        sub['y1'] = sub['y1'] * sy
        sub['y2'] = sub['y2'] * sy
        sub = sub.loc[(sub['x2'] > sub['x1']) & (sub['y2'] > sub['y1'])]
        sub[LABEL_COLUMNS].to_csv(out_video.with_suffix('.csv'), index=False, encoding='utf-8-sig')
    return out_video, dict(scale=scale, stride=stride, width=new_w, height=new_h, effective_fps=new_fps)


def run_resolution_fps_study(
    video: str | Path,
    output_dir: str | Path,
    config: Config,
    scales: tuple[float, ...] = (1.0, 0.75, 0.5),
    fps_strides: tuple[int, ...] = (1, 2, 3),
    detector_factory=make_detector,
):
    """Evaluate sensitivity to video resolution (varying scale at stride=1) and FPS (varying stride at scale=1)."""
    video = Path(video).resolve()
    config = replace(config, device=resolve_device(config.device))
    study_dir = Path(output_dir).resolve() / f'env_ablation_{now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}'
    tmp_videos = study_dir / 'degraded_inputs'
    tmp_videos.mkdir(parents=True, exist_ok=False)

    conditions = [('resolution', s, 1) for s in scales] + [('fps', 1.0, st) for st in fps_strides if st != 1]
    records = []
    for axis_name, scale, stride in conditions:
        print(f'[Env Ablation] {video.name}: axis={axis_name}, scale={scale}, stride={stride}', flush=True)
        deg_video, info = _create_degraded_video(video, tmp_videos, scale=scale, stride=stride, config=config)
        bundle = study_dir / f'{axis_name}_s{int(round(scale * 100))}_f{stride}'
        adj_horizons = tuple(sorted({max(1, round(h / stride)) for h in config.horizons}))
        run_cfg = replace(config, horizons=adj_horizons)
        result, evaluations, _ = process_video(deg_video, bundle, run_cfg, 'ablation', detector_factory)
        meta = json.loads((bundle / 'config.json').read_text(encoding='utf-8'))
        clean = evaluations.loc[evaluations['noise_sigma_px'] == 0]
        summary = summarize_evaluation(clean, ['method', 'horizon', 'horizon_seconds'])
        for row in summary.itertuples(index=False):
            records.append(dict(
                axis=axis_name,
                source_video=video.name,
                **info,
                reference=result['reference'],
                tracking_matched_fraction=meta['coverage'].get('tracking_matched_fraction'),
                tracking_id_switches=meta['coverage'].get('tracking_consecutive_id_switches'),
                **row._asdict(),
            ))

    study_df = pd.DataFrame(records)
    study_df.to_csv(study_dir / 'resolution_fps_study.csv', index=False, encoding='utf-8-sig')
    if not study_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        res_df = study_df.loc[study_df['axis'] == 'resolution']
        if not res_df.empty:
            target_h = int(res_df['horizon'].max())
            sub = res_df.loc[res_df['horizon'] == target_h]
            for method in ordered_methods(sub['method']):
                rows = sub.loc[sub['method'] == method].sort_values('scale')
                axes[0].plot(
                    rows['scale'],
                    rows['Mean_Euclidean_pct_diagonal'],
                    'o-',
                    label=method,
                    color=METHOD_PLOT_COLORS.get(method),
                )
            axes[0].set(
                title=f'Resolution sensitivity (+{target_h} frames)',
                xlabel='Resolution scale factor',
                ylabel='Mean Euclidean (% diagonal)',
            )
            axes[0].grid(alpha=0.25)
            axes[0].legend(fontsize=8)
        fps_df = study_df.loc[(study_df['axis'] == 'fps') | ((study_df['scale'] == 1.0) & (study_df['stride'] == 1))]
        if not fps_df.empty:
            max_h_per_fps = fps_df.groupby('effective_fps')['horizon'].transform('max')
            matched = fps_df.loc[fps_df['horizon'] == max_h_per_fps]
            mean_sec = float(matched['horizon_seconds'].mean())
            for method in ordered_methods(matched['method']):
                rows = matched.loc[matched['method'] == method].sort_values('effective_fps')
                axes[1].plot(
                    rows['effective_fps'],
                    rows['Mean_Euclidean_pct_diagonal'],
                    'o-',
                    label=method,
                    color=METHOD_PLOT_COLORS.get(method),
                )
            axes[1].set(
                title=f'Frame rate sensitivity (~{mean_sec:.2f}s lead time)',
                xlabel='Effective FPS',
                ylabel='Mean Euclidean (% diagonal)',
            )
            axes[1].grid(alpha=0.25)
            axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(study_dir / 'resolution_fps_study.png', dpi=150)
        plt.close(fig)
    print('Environmental ablation saved to:', study_dir)
    return study_dir, study_df
