"""Statistical boundary checks using synthetic labels only."""
import unittest

from analyze_two_reviewers import pair_stats


class TwoReviewerMetricsTests(unittest.TestCase):
    def test_unknown_is_excluded_without_becoming_negative(self):
        value = pair_stats([True, False, None, True], [True, False, False, None])
        self.assertEqual((value['n'], value['excluded'], value['equal']), (2, 2, 2))
        self.assertEqual(value['cohens_kappa'], 1)

    def test_perfect_constant_labels_have_undefined_kappa(self):
        value = pair_stats([False, False], [False, False])
        self.assertEqual(value['agreement'], 1)
        self.assertIsNone(value['cohens_kappa'])

    def test_opposite_balanced_raters_have_negative_one_kappa(self):
        value = pair_stats([True, True, False, False], [False, False, True, True])
        self.assertEqual(value['agreement'], 0)
        self.assertEqual(value['cohens_kappa'], -1)
        self.assertEqual(value['confusion_first_second'], {'00': 0, '01': 2, '10': 2, '11': 0})

    def test_no_known_pairs_cannot_estimate_agreement(self):
        value = pair_stats([None, True], [False, None])
        self.assertEqual(value['n'], 0)
        self.assertIsNone(value['agreement'])
        self.assertIsNone(value['cohens_kappa'])


if __name__ == '__main__':
    unittest.main()
