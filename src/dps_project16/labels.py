"""Cohort manifest reading, UA-DETRAC XML / CSV annotations, and IoU matching."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .config import BOX_COLUMNS, COHORTS, LABEL_COLUMNS, MOTIONS


def read_cohorts(input_dir: Path, videos: list[Path]) -> dict[str, str]:
    manifest = input_dir / 'manifest.csv'
    if not manifest.exists():
        return {}
    table = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if not {'video', 'cohort'}.issubset(table):
        raise ValueError('manifest.csv requires the video and cohort columns.')
    table = table[['video', 'cohort']].apply(lambda col: col.str.strip())
    if table['video'].duplicated().any():
        raise ValueError('manifest.csv contains duplicate video names.')
    unknown = set(table['video']) - {video.name for video in videos}
    if unknown:
        raise ValueError(f'Videos listed in manifest.csv are missing from the input folder: {sorted(unknown)}')
    invalid = set(table['cohort']) - COHORTS
    if invalid:
        raise ValueError(f'Invalid cohorts in manifest.csv: {sorted(invalid)}')
    return dict(zip(table['video'], table['cohort']))


def read_ua_detrac(path: str | Path, vehicle_types: tuple[str, ...] = ('car',)) -> pd.DataFrame:
    allowed_types = {str(v).strip().lower() for v in vehicle_types}
    rows = []
    for frame in ET.parse(path).getroot().findall('frame'):
        frame_id = int(frame.attrib['num']) - 1
        for target in frame.findall('target_list/target'):
            attributes = target.find('attribute')
            if attributes is None or attributes.get('vehicle_type', '').strip().lower() not in allowed_types:
                continue
            box = target.find('box').attrib
            x, y = float(box['left']), float(box['top'])
            # Mark non-occluded targets as '0' so summary_by_occlusion compares 0 vs 1.
            occluded = '1' if len(target.findall('occlusion/region_overlap')) else '0'
            rows.append((
                frame_id,
                target.attrib['id'],
                x,
                y,
                x + float(box['width']),
                y + float(box['height']),
                '',
                occluded,
            ))
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def load_annotations(video: Path, config=None) -> tuple[pd.DataFrame | None, Path | None, str]:
    csv_path, xml_path = video.with_suffix('.csv'), video.with_suffix('.xml')
    if csv_path.is_file() and xml_path.is_file():
        raise ValueError(f'Provide only one CSV or XML annotation file for {video.name}.')
    vehicle_types = config.ua_detrac_vehicle_types if config is not None else ('car',)
    if xml_path.is_file():
        labels = read_ua_detrac(xml_path, vehicle_types=vehicle_types)
        source = 'ua_detrac_xml'
    elif csv_path.is_file():
        labels = pd.read_csv(csv_path, dtype={'object_id': str}, keep_default_na=False)
        source = 'annotation_csv'
    else:
        return None, None, 'tracker_proxy'

    missing = set(LABEL_COLUMNS[:6]) - set(labels)
    if missing:
        raise ValueError(f'Missing annotation columns: {sorted(missing)}')
    numeric = ['frame', *BOX_COLUMNS]
    labels[numeric] = labels[numeric].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(labels[numeric].to_numpy(dtype=float)).all():
        raise ValueError('Annotation coordinates and frame numbers must be finite.')
    if (labels['frame'] < 0).any() or (labels['frame'] % 1 != 0).any():
        raise ValueError('Annotation frame numbers must be non-negative integers.')
    labels['frame'] = labels['frame'].astype(int)
    labels['object_id'] = labels['object_id'].astype(str).str.strip()
    if (labels['object_id'] == '').any() or labels.duplicated(['frame', 'object_id']).any():
        raise ValueError('object_id must be non-empty and unique within each frame.')
    if ((labels['x2'] <= labels['x1']) | (labels['y2'] <= labels['y1'])).any():
        raise ValueError('Annotation boxes must satisfy x2 > x1 and y2 > y1.')
    for column, allowed in [('motion', MOTIONS), ('occluded', {'0', '1'})]:
        series = labels.get(column, pd.Series('', index=labels.index)).astype(str).str.strip()
        if column == 'occluded':
            series = series.replace({'0.0': '0', '1.0': '1', 'False': '0', 'True': '1', 'false': '0', 'true': '1'})
        labels[column] = series
        if not set(labels[column]).issubset(allowed | {''}):
            raise ValueError(f'Invalid value in column {column}.')
    labels['px'] = (labels['x1'] + labels['x2']) / 2
    labels['py'] = labels['y2']
    label_path = xml_path if source == 'ua_detrac_xml' else csv_path
    return labels, label_path, source


def box_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return float(inter / union) if union > 0 else 0.0


def match_annotations(observations: pd.DataFrame, labels: pd.DataFrame, min_iou: float) -> dict[tuple[int, int], str]:
    matches: dict[tuple[int, int], str] = {}
    label_frames = {frame: table for frame, table in labels.groupby('frame')}
    for frame, tracks in observations.groupby('frame'):
        if frame not in label_frames:
            continue
        targets = label_frames[frame].sort_values('object_id')
        tracks = tracks.sort_values('track_id')
        track_boxes = tracks[BOX_COLUMNS].to_numpy(float)[:, None, :]
        label_boxes = targets[BOX_COLUMNS].to_numpy(float)[None, :, :]
        overlap = np.maximum(
            np.minimum(track_boxes[..., 2:], label_boxes[..., 2:])
            - np.maximum(track_boxes[..., :2], label_boxes[..., :2]),
            0,
        )
        intersection = overlap.prod(axis=-1)
        union = (
            (track_boxes[..., 2:] - track_boxes[..., :2]).prod(axis=-1)
            + (label_boxes[..., 2:] - label_boxes[..., :2]).prod(axis=-1)
            - intersection
        )
        ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        candidates = sorted((-ious[i, j], i, j) for i, j in zip(*np.where(ious >= min_iou)))
        used_tracks, used_labels = set(), set()
        track_ids, object_ids = tracks['track_id'].tolist(), targets['object_id'].tolist()
        for _, i, j in candidates:
            if i not in used_tracks and j not in used_labels:
                matches[(frame, track_ids[i])] = object_ids[j]
                used_tracks.add(i)
                used_labels.add(j)
    return matches
