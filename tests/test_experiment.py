import unittest
import numpy as np
from src.experiment import fit_model


class CalibrationTests(unittest.TestCase):
    def test_stress_does_not_change_pca_or_threshold(self):
        rng = np.random.default_rng(7)
        data = {k: rng.normal(size=(10, 8, 2)).astype(np.float32)
                for k in ('train', 'validation', 'baseline_test', 'stress', 'amusement')}
        cfg = {'device': 'cpu', 'latent_dim': 3, 'threshold_quantile': .95}
        rows_a, scores_a, _, model_a = fit_model('pca', data, cfg)
        data['stress'] *= 100
        rows_b, scores_b, _, model_b = fit_model('pca', data, cfg)
        self.assertEqual(rows_a[0]['threshold'], rows_b[0]['threshold'])
        np.testing.assert_array_equal(model_a.components_, model_b.components_)
        np.testing.assert_array_equal(scores_a['validation'], scores_b['validation'])


if __name__ == '__main__':
    unittest.main()
