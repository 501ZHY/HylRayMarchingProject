import unittest
import numpy as np
from compare_states import variation_metrics


class StateVariationTests(unittest.TestCase):
    def setUp(self):
        self.raw=np.random.default_rng(84).uniform(.01,.8,(8,128,3))

    def test_correct_reconstruction_preserves_changes(self):
        m=variation_metrics(self.raw,self.raw.copy())
        self.assertEqual(m['rgb_mae'],0)
        self.assertAlmostEqual(m['variation_std_ratio'],1)
        self.assertAlmostEqual(m['state_mean_correlation'],1)

    def test_single_state_collapse_is_detected(self):
        m=variation_metrics(self.raw,np.broadcast_to(self.raw[0],self.raw.shape))
        self.assertGreater(m['rgb_mae'],.1)
        self.assertLess(m['variation_std_ratio'],1e-10)
        self.assertEqual(m['fraction_variation_below_quarter'],1)

    def test_state_permutation_is_not_mistaken_for_success(self):
        m=variation_metrics(self.raw,self.raw[::-1])
        self.assertAlmostEqual(m['variation_std_ratio'],1)
        self.assertGreater(m['rgb_mae'],.1)


if __name__=='__main__':unittest.main()
