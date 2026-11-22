"""Convenience CLI launcher that works without installing the package first."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dps_project16.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
