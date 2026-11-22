"""Filesystem, hashing, device resolution, and FFmpeg helper utilities."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from zoneinfo import ZoneInfo

from .config import VIDEO_EXTENSIONS


def now() -> datetime:
    try:
        return datetime.now(ZoneInfo('Asia/Bangkok'))
    except Exception:
        return datetime.now()


def write_json(path: str | Path, data: dict) -> None:
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding='utf-8',
    )


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def make_detector(config):
    """Instantiate a fresh YOLO model per video so tracker state cannot leak across videos."""
    from ultralytics import YOLO

    return YOLO(config.weights)


def resolve_device(device: str) -> str:
    if device != 'auto':
        return device
    import torch

    return '0' if torch.cuda.is_available() else 'cpu'


def discover_videos(input_dir: str | Path, recursive: bool = False) -> list[Path]:
    source = Path(input_dir).resolve()
    if not source.is_dir():
        raise ValueError(f'Input folder does not exist: {source}')
    paths = source.rglob('*') if recursive else source.iterdir()
    return sorted(
        (p for p in paths if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: str(p.relative_to(source)).casefold(),
    )


def bundle_name(video: Path, input_dir: Path) -> str:
    relative = Path(video).resolve().relative_to(Path(input_dir).resolve()).as_posix()
    safe = re.sub(r'[^\w-]+', '_', video.stem, flags=re.UNICODE).strip('_')[:70] or 'video'
    suffix = hashlib.sha256(relative.encode('utf-8')).hexdigest()[:8]
    return f'video_{safe}_{video.suffix[1:].lower()}_{suffix}'


def convert_for_browser(source: Path, destination: Path) -> tuple[Path, str | None]:
    """Convert MP4V video to browser-friendly H.264 if FFmpeg is installed."""
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        return source, 'FFmpeg is unavailable. Open the MP4V video in VLC if needed.'
    result = subprocess.run(
        [
            ffmpeg, '-y', '-i', str(source), '-an', '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
            '-movflags', '+faststart', str(destination),
        ],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    (source.parent / 'ffmpeg.log').write_text(result.stderr, encoding='utf-8')
    if result.returncode == 0 and destination.exists() and destination.stat().st_size:
        return destination, None
    return source, 'H.264 conversion failed. The MP4V video is available. See ffmpeg.log.'
