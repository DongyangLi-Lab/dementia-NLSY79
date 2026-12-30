import unittest

import numpy as np
import pandas as pd

from next_phase import common as c
from next_phase import weighting as w


def frame(n, mean, seed):
    rng = np.random.default_rng(seed)
    score = np.clip(np.round(rng.normal(mean, 3, n)), 0, 27)
    return pd.DataFrame({'baseline_cognition27': score, 'age_years': rng.normal(50 + mean / 10, 2, n),
                         'female': rng.integers(0, 2, n), 'outcome_cognition27': score + rng.integers(-3, 4, n),
                         'household_id': np.arange(n), 'person_id': np.arange(n)})


FEATURES = ['baseline_cognition27', 'age_years', 'female']


class WeightingTest(unittest.TestCase):
    def setUp(self):
        self.source, self.target = frame(3000, 15, 1), frame(1500, 17, 2)
        self.base = np.ones(len(self.source))
        self.before = w.balance(self.source, self.target, FEATURES, self.base).mean()

    def test_density_ratio_improves_balance(self):
        weights = w.density_ratio(self.source, self.target, FEATURES, self.base)
        self.assertAlmostEqual(weights.mean(), 1.0)
        self.assertLess(w.balance(self.source, self.target, FEATURES, weights).mean(), self.before / 3)
        self.assertLess(w.effective_sample_size(weights), len(weights))

    def test_entropy_balance_matches_means(self):
        weights = w.entropy_balance(self.source, self.target, FEATURES, self.base)
        self.assertLess(w.balance(self.source, self.target, FEATURES, weights).max(), 0.01)

    def test_coral_matches_moments_and_keeps_missing(self):
        source = self.source.copy()
        source.loc[0, 'age_years'] = np.nan
        moved = w.coral(source, self.target, FEATURES, self.base)
        self.assertTrue(np.isnan(moved.age_years.iloc[0]))
        self.assertAlmostEqual(moved.age_years.mean(), self.target.age_years.mean(), delta=0.05)
        self.assertAlmostEqual(moved.baseline_cognition27.std(), self.target.baseline_cognition27.std(), delta=0.05)
        self.assertTrue(moved.female.equals(source.female))

    def test_weights_do_not_need_outcomes(self):
        a = w.density_ratio(self.source, self.target, FEATURES, self.base)
        b = w.density_ratio(self.source, self.target.drop(columns='outcome_cognition27'), FEATURES, self.base)
        np.testing.assert_allclose(a, b)

    def test_recalibration_removes_shift(self):
        y = self.target.outcome_cognition27.to_numpy(float)
        fixed = w.recalibrate(y, y - 2.0, self.target.household_id)
        np.testing.assert_allclose(fixed, y, atol=1e-8)


class TargetTest(unittest.TestCase):
    def test_score_and_change_scales_share_error(self):
        data = frame(200, 16, 3)
        prediction = data.baseline_cognition27.to_numpy(float) - 0.5
        result = c.metrics(data.outcome_cognition27.to_numpy(float),
                           data.baseline_cognition27.to_numpy(float), prediction)
        change_error = c.target_values(data, 'change') - (-0.5)
        self.assertAlmostEqual(result['RMSE'], float(np.sqrt(np.mean(change_error ** 2))))
        np.testing.assert_allclose(c.to_score(np.full(200, -0.5), data, 'change'), prediction)


@unittest.skipUnless(c.DATA.exists(), 'model-ready archive not downloaded')
class SplitTest(unittest.TestCase):
    def test_locked_test_is_separate(self):
        _, development, _, _ = c.load()
        _, locked, _, _ = c.load(final=True)
        self.assertEqual((len(development), len(locked)), (1845, 460))
        self.assertFalse(set(development.household_id) & set(locked.household_id))


if __name__ == '__main__':
    unittest.main()
