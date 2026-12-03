"""시간 누수와 결측 처리처럼 결과의 신뢰성에 영향을 주는 규칙을 검사한다."""
import json
import pickle
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.preprocess import align_labels, assign_splits, clean_segment, prepare

ROOT = Path(__file__).resolve().parents[1]


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT/'configs/legacy.json').read_text())

    def test_mixed_label_is_excluded(self):
        y = np.ones(350, dtype=int)
        y[0] = 2
        np.testing.assert_array_equal(align_labels(y, 2), [-1, 1])

    def test_time_splits_are_disjoint_with_gap(self):
        g = assign_splits(np.ones(4800, dtype=int), self.cfg)
        gap = self.cfg['boundary_gap_seconds']*4
        self.assertGreater(np.flatnonzero(g == 2).min()-np.flatnonzero(g == 1).max(), gap)
        self.assertGreater(np.flatnonzero(g == 3).min()-np.flatnonzero(g == 2).max(), gap)

    def test_only_short_internal_missing_values_are_filled(self):
        self.cfg['filter'] = 'none'
        x = np.column_stack([np.arange(30, dtype=float)]*2)
        x[3:5, 0] = np.nan
        x[10:14, 0] = np.nan
        x[0, 1] = np.nan
        clean, filled = clean_segment(x, self.cfg)
        self.assertEqual(filled, 2)
        np.testing.assert_allclose(clean[3:5, 0], [3, 4])
        self.assertTrue(np.isnan(clean[10:14, 0]).all())
        self.assertTrue(np.isnan(clean[0, 1]))

    def test_test_signal_cannot_change_training_or_scaler(self):
        n = 7200
        y = np.r_[np.ones(4800), np.full(1200, 2), np.full(1200, 3)].astype(int)
        t = np.arange(n)/4
        x = np.column_stack([2+np.sin(t/10), 32+.1*np.cos(t/20)])
        def run(values, folder):
            obj = {'signal': {'wrist': {'EDA': values[:, :1], 'TEMP': values[:, 1:]}},
                   'label': np.repeat(y, 175)}
            path = Path(folder)/'synthetic.pkl'
            with open(path, 'wb') as f:
                pickle.dump(obj, f)
            return prepare(path, self.cfg)
        with tempfile.TemporaryDirectory() as folder:
            a, meta_a, _ = run(x, folder)
            x[y == 2] += 10000
            b, meta_b, _ = run(x, folder)
        np.testing.assert_array_equal(a['train'], b['train'])
        self.assertEqual(meta_a['mean'], meta_b['mean'])
        self.assertEqual(meta_a['scale'], meta_b['scale'])
        self.assertLess(a['train_seconds'].max()+30, a['validation_seconds'].min())
        self.assertLess(a['validation_seconds'].max()+30, a['baseline_test_seconds'].min())


if __name__ == '__main__':
    unittest.main()
