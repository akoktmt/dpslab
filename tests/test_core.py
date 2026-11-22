"""Unit tests for dps_project16 (works in stdlib-only environments and expands when ML deps exist)."""
from __future__ import annotations

import ast
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dps_project16.cli import build_parser
from dps_project16.config import Config, METHODS
from dps_project16.utils import bundle_name, discover_videos, sha256, write_json

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
HAS_CV2 = importlib.util.find_spec('cv2') is not None
HAS_PANDAS = importlib.util.find_spec('pandas') is not None


class TestConfigAndUtils(unittest.TestCase):
    def test_default_config_validates(self):
        cfg = Config()
        cfg.validate()
        self.assertEqual(len(METHODS), 4)
        self.assertTrue(cfg.stabilize_video)
        self.assertTrue(cfg.enable_kalman_coast)
        self.assertEqual(cfg.max_coast_frames, 8)
        self.assertEqual(cfg.coast_min_hits, 5)
        self.assertEqual(cfg.trail_display_length, 45)
        self.assertEqual(cfg.predict_line_thickness, 1)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            replace(Config(), history_window=1).validate()
        with self.assertRaises(ValueError):
            replace(Config(), horizons=(1, 1)).validate()
        with self.assertRaises(ValueError):
            replace(Config(), noise_sigmas_px=(1.0, 3.0)).validate()
        with self.assertRaises(ValueError):
            replace(Config(), stabilize_border_zoom=0.9).validate()
        with self.assertRaises(ValueError):
            replace(Config(), predict_line_thickness=0).validate()
        with self.assertRaises(ValueError):
            replace(Config(), trail_display_length=1).validate()
        with self.assertRaises(ValueError):
            replace(Config(), max_coast_frames=-1).validate()
        with self.assertRaises(ValueError):
            replace(Config(), coast_min_hits=1).validate()

    def test_cli_parser_defaults_and_flags(self):
        parser = build_parser()
        args = parser.parse_args([
            '--input', 'video_input', '--no-stabilize', '--no-kalman-coast',
            '--max-coast-frames', '12', '--horizons', '1', '3', '5',
        ])
        self.assertTrue(args.no_stabilize)
        self.assertTrue(args.no_kalman_coast)
        self.assertEqual(args.max_coast_frames, 12)
        self.assertEqual(args.horizons, [1, 3, 5])
        self.assertEqual(args.trail_length, 45)
        self.assertEqual(args.line_thickness, 1)

    def test_discover_videos_and_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'b.mp4').write_bytes(b'vid-b')
            (root / 'a.avi').write_bytes(b'vid-a')
            (root / 'note.txt').write_text('ignore', encoding='utf-8')
            videos = discover_videos(root)
            self.assertEqual([v.name for v in videos], ['a.avi', 'b.mp4'])
            self.assertTrue(bundle_name(videos[0], root).startswith('video_a_avi_'))
            self.assertEqual(len(sha256(videos[0])), 64)
            out_json = root / 'meta.json'
            write_json(out_json, {'ok': True, 'count': 2})
            self.assertIn('"ok": true', out_json.read_text(encoding='utf-8'))

    def test_all_package_modules_parse_cleanly(self):
        pkg_dir = SRC / 'dps_project16'
        py_files = sorted(pkg_dir.glob('*.py'))
        self.assertGreaterEqual(len(py_files), 10)
        for path in py_files:
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


@unittest.skipUnless(HAS_NUMPY and HAS_CV2 and HAS_PANDAS, 'Requires numpy, opencv-python, and pandas')
class TestNumericalComponents(unittest.TestCase):
    def test_predictors_constant_velocity(self):
        import numpy as np
        from dps_project16.predictors import predict_ekf, predict_kalman, predict_linear, predict_polynomial

        cfg = Config()
        history = np.array([[t, 10.0 + 4.0 * t, 20.0 + 2.0 * t] for t in range(10)], dtype=float)
        for fn in (
            lambda h, m: predict_linear(h, m),
            lambda h, m: predict_polynomial(h, m),
            lambda h, m: predict_kalman(h, m, cfg),
            lambda h, m: predict_ekf(h, m, cfg),
        ):
            preds = fn(history, 5)
            self.assertEqual(len(preds), 5)
            self.assertEqual(preds[-1]['frame'], 14)
            self.assertAlmostEqual(preds[-1]['px'], 10.0 + 4.0 * 14, delta=2.0)
            self.assertAlmostEqual(preds[-1]['py'], 20.0 + 2.0 * 14, delta=2.0)

    def test_polynomial_captures_acceleration(self):
        import numpy as np
        from dps_project16.predictors import predict_polynomial

        # x(t) = 0.5 * t^2, y(t) = 10
        history = np.array([[t, 0.5 * t * t, 10.0] for t in range(10)], dtype=float)
        preds = predict_polynomial(history, 3)
        self.assertAlmostEqual(preds[2]['px'], 0.5 * 12 * 12, places=6)
        self.assertAlmostEqual(preds[2]['py'], 10.0, places=6)

    def test_affine_stabilization_and_occlusion_xml(self):
        from dps_project16.labels import read_ua_detrac
        from dps_project16.preprocessing import affine_around_center

        alpha = math.radians(1.5)
        mat = affine_around_center(640.0, 360.0, 0.0, 0.0, -alpha, 1.0)
        px_rot = 640.0 + 100.0 * math.cos(alpha)
        py_rot = 360.0 + 100.0 * math.sin(alpha)
        ux = mat[0, 0] * px_rot + mat[0, 1] * py_rot + mat[0, 2]
        uy = mat[1, 0] * px_rot + mat[1, 1] * py_rot + mat[1, 2]
        self.assertAlmostEqual(ux, 740.0, places=6)
        self.assertAlmostEqual(uy, 360.0, places=6)

        xml_sample = (
            '<sequence name="test"><frame num="1"><target_list>'
            '<target id="1"><box left="10" top="20" width="30" height="40"/>'
            '<attribute vehicle_type="car"/></target>'
            '<target id="2"><box left="50" top="60" width="30" height="40"/>'
            '<attribute vehicle_type="car"/>'
            '<occlusion><region_overlap left="55" top="65" width="10" height="10"/></occlusion></target>'
            '</target_list></frame></sequence>'
        )
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / 'sample.xml'
            xp.write_text(xml_sample, encoding='utf-8')
            df = read_ua_detrac(xp)
            self.assertEqual(df['occluded'].tolist(), ['0', '1'])

    def test_kalman_track_coaster_occlusion_and_recovery(self):
        from dps_project16.coasting import KalmanTrackCoaster

        cfg = replace(Config(), enable_kalman_coast=True, max_coast_frames=4, coast_min_hits=3)
        coaster = KalmanTrackCoaster(cfg, width=640, height=360)
        for f in range(5):
            x = 100.0 + 10.0 * f
            coaster.update_measured(f, 1, x - 20, 150, x + 20, 200, 'car')
        # Track 1 missing for frames 5 and 6 -> should coast
        est5 = coaster.coast_unseen('demo.mp4', 5, set())
        est6 = coaster.coast_unseen('demo.mp4', 6, set())
        self.assertEqual(len(est5), 1)
        self.assertEqual(len(est6), 1)
        self.assertEqual(est5[0]['coast_step'], 1)
        self.assertEqual(est6[0]['coast_step'], 2)
        self.assertFalse(est5[0]['recovered'])
        # Track 1 reappears on frame 7 -> marks episode recovered
        coaster.update_measured(7, 1, 150, 150, 190, 200, 'car')
        self.assertTrue(est5[0]['recovered'])
        self.assertTrue(est6[0]['recovered'])
        self.assertEqual(coaster.stats(), {'kalman_coast_episodes': 1, 'kalman_coast_recovered_episodes': 1})


if __name__ == '__main__':
    unittest.main()
