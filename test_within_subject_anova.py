"""Independent statistical checks for the within-subject analysis module."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import stats

spec = importlib.util.spec_from_file_location("analysis", Path(__file__).with_name("04_within_subject_analysis.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
OUTCOME = "Work_Time_s"


def long_data(values):
    return pd.DataFrame([
        {"Participant_ID": str(i), "Condition_Num": j+1, "Trial_Num": 1,
         "Trial_Completed": True, "Label_Structure_OK": True, OUTCOME: value}
        for i, row in enumerate(values) for j, value in enumerate(row)
    ])


class RepeatedMeasuresTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(456)
        self.values = rng.normal(size=(24, 5))*np.array([1, 2, 4, 1, 3])
        self.values += rng.normal(10, 5, (24, 1)) + np.arange(5)

    def test_one_way_against_independent_nested_ols(self):
        data = long_data(self.values)
        row, pairs = analysis.repeated_measures_analysis(data, OUTCOME)
        n, k = self.values.shape
        y = self.values.ravel()
        subject_design = np.repeat(np.eye(n), k, axis=0)
        full_design = np.column_stack([subject_design, np.tile(np.eye(k)[:, 1:], (n, 1))])
        rss0 = np.sum((y-subject_design@np.linalg.lstsq(subject_design, y, rcond=None)[0])**2)
        rss1 = np.sum((y-full_design@np.linalg.lstsq(full_design, y, rcond=None)[0])**2)
        expected_f = ((rss0-rss1)/(k-1))/(rss1/((n-1)*(k-1)))
        self.assertAlmostEqual(row["RM_ANOVA_F"], expected_f, places=10)
        self.assertAlmostEqual(row["SS_Total"], row["SS_Condition"]+row["SS_Participant"]+row["SS_Error"])
        self.assertEqual(len(pairs), 10)
        for pair in pairs:
            self.assertAlmostEqual(pair["Plan_Posthoc_p_Bonferroni"], min(1, pair["Paired_t_p"]*10))
            excludes_zero = pair["Bonferroni_CI_Low"] > 0 or pair["Bonferroni_CI_High"] < 0
            self.assertEqual(excludes_zero, pair["Plan_Posthoc_p_Bonferroni"] < .05)

    def test_two_by_two_against_rm_sum_of_squares(self):
        # Independent decomposition: effect MS divided by subject x effect MS.
        y = self.values[:, :4].reshape(-1, 2, 2)
        n = len(y)
        grand = y.mean()
        subject = y.mean(axis=(1,2))
        a = y.mean(axis=(0,2))
        b = y.mean(axis=(0,1))
        ab = y.mean(axis=0)-a[:,None]-b[None,:]+grand
        sa = y.mean(axis=2)-subject[:,None]-a[None,:]+grand
        sb = y.mean(axis=1)-subject[:,None]-b[None,:]+grand
        sab = y-subject[:,None,None]-a[None,:,None]-b[None,None,:]+2*grand
        sab -= ab[None,:,:]+sa[:,:,None]+sb[:,None,:]
        ss = [2*n*np.sum((a-grand)**2), 2*n*np.sum((b-grand)**2), n*np.sum(ab**2)]
        errors = [2*np.sum(sa**2), 2*np.sum(sb**2), np.sum(sab**2)]
        rows, simple = analysis.factorial_rm_anova(long_data(self.values), OUTCOME)
        for row, effect_ss, error_ss in zip(rows, ss, errors):
            self.assertAlmostEqual(row["F"], effect_ss/(error_ss/(n-1)), places=10)
            self.assertAlmostEqual(row["Partial_Eta_Squared"], effect_ss/(effect_ss+error_ss), places=10)
        self.assertEqual(len(simple), 4)

    def test_trial_aggregation_and_model_specific_complete_cases(self):
        data = long_data(self.values)
        extra = data.iloc[[0]].copy()
        extra["Trial_Num"] = 2
        extra[OUTCOME] += 4
        data = pd.concat([data, extra], ignore_index=True)
        self.assertAlmostEqual(analysis.complete_condition_matrix(data, OUTCOME).loc['0',1], self.values[0,0]+2)
        data = data[~((data.Participant_ID == '1') & (data.Condition_Num == 5))]
        five, _ = analysis.repeated_measures_analysis(data, OUTCOME)
        four, _ = analysis.factorial_rm_anova(data, OUTCOME)
        self.assertEqual(five['N_Complete_Participants'], 23)
        self.assertEqual(four[0]['N_Participants'], 24)
        failed = data.iloc[[0]].copy()
        failed['Trial_Completed'] = False
        failed[OUTCOME] = 100000
        eligible = analysis.prepare_outcome(pd.concat([data, failed]), OUTCOME, [1,2,3,4,5])
        self.assertEqual(len(eligible), len(data))

    def test_sphericity_scale_and_subject_offset_invariance(self):
        base = analysis.mauchly_sphericity(self.values)
        changed = analysis.mauchly_sphericity(self.values*1e-6+np.arange(24)[:,None]*1e-5)
        np.testing.assert_allclose(base, changed, atol=1e-9)
        self.assertTrue(.25 <= base[-1] <= 1)
        self.assertGreaterEqual(stats.f.sf(5, 4*base[-1], 92*base[-1]), stats.f.sf(5,4,92))

    def test_non_normality_does_not_change_primary_test(self):
        rng = np.random.default_rng(34)
        values = rng.lognormal(0, 3, (30, 5))
        row, pairs = analysis.repeated_measures_analysis(long_data(values), OUTCOME)
        self.assertLess(row['Residual_Shapiro_p'], .05)
        self.assertNotIn('Friedman', row['Plan_Primary_Test'])
        self.assertTrue(all(p['Plan_Posthoc_Method'] == 'Paired t-test + Bonferroni' for p in pairs))


if __name__ == '__main__':
    unittest.main()
