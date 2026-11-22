"""Inspect and plot evaluation tables + charts for a single track_id from an existing video bundle."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Evaluate tables and charts for one specific track_id from a processed video bundle.',
    )
    parser.add_argument('--bundle', type=Path, required=True,
                        help='Path to a per-video output folder (e.g. results/run_.../video_xxx).')
    parser.add_argument('--track-id', type=int, default=None,
                        help='Specific track_id to evaluate and plot.')
    parser.add_argument('--list', action='store_true',
                        help='List available track_ids sorted by number of evaluation origins.')
    parser.add_argument('--output', type=Path, default=None,
                        help='Optional custom output directory (defaults to <bundle>/track_<id>).')
    args = parser.parse_args(argv)

    import pandas as pd
    from dps_project16.reporting import inspect_single_track

    if args.list or args.track_id is None:
        preds = pd.read_csv(args.bundle / 'tables' / 'predictions.csv')
        counts = (
            preds.loc[preds['noise_sigma_px'] == 0]
            .groupby('track_id')['current_frame']
            .nunique()
            .sort_values(ascending=False)
        )
        print('Available track_ids (sorted by eligible forecast origins):')
        for tid, cnt in counts.items():
            print(f'  track_id={int(tid):4d} | origins={int(cnt)}')
        if args.track_id is None:
            return 0

    result = inspect_single_track(args.bundle, args.track_id, output_dir=args.output)
    if result is not None:
        print('\n--- Summary by horizon ---')
        print(result['tables']['summary_pooled'].to_string(index=False))
        print('\n--- Short-term vs Long-term ---')
        print(result['tables']['summary_horizon_regime'].to_string(index=False))
        print('\nGenerated charts:')
        for chart in result['charts']:
            print(' ', chart)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
