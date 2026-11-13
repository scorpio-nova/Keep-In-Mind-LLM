import unittest
from rebuttal.cot_redaction_20261111.core import closure, segments, apply_annotations


class GraphEditingTests(unittest.TestCase):
    def test_transitive_response_relations(self):
        k = closure(['A', 'B', 'C', 'D'], 1, [('A', 'B', 'LEFT'), ('B', 'C', 'LEFT')])
        self.assertIn(['x', 'A', 'C'], k['facts'])
        self.assertNotIn(['x', 'C', 'D'], k['facts'])

    def test_contradictory_history_is_not_explosion(self):
        k = closure(['A', 'B', 'C'], 1, [('A', 'B', 'LEFT'), ('B', 'C', 'LEFT'), ('C', 'A', 'LEFT')])
        self.assertEqual(k['status'], 'conflicting')
        self.assertEqual(k['facts'], [])

    def test_two_axes_are_separate(self):
        k = closure(['A', 'B', 'C'], 2, [('A', 'B', 'NW'), ('B', 'C', 'SW')])
        self.assertIn(['x', 'A', 'C'], k['facts'])
        self.assertNotIn(['y', 'A', 'C'], k['facts'])
        self.assertNotIn(['y', 'C', 'A'], k['facts'])

    def test_only_extra_relations_deleted_without_rewriting(self):
        turns = [{'role': 'assistant', 'content': '', 'thinking': 'A<C.\nC<D.\nCheck format.\n'}]
        job = {'objects': list('ABCD'), 'dimension': 1, 'turns': turns, 'segments': segments(turns),
               'closure': closure(list('ABCD'), 1, [('A', 'B', 'LEFT'), ('B', 'C', 'LEFT')])}
        annotation = {'segments': [
            {'id': 't0_l0', 'kind': 'adopted', 'relations': [{'axis': 'x', 'before': 'A', 'after': 'C'}]},
            {'id': 't0_l1', 'kind': 'adopted', 'relations': [{'axis': 'x', 'before': 'C', 'after': 'D'}]},
            {'id': 't0_l2', 'kind': 'generic', 'relations': []}]}
        out = apply_annotations(job, annotation)
        self.assertEqual(out['turns'][0]['thinking'], 'A<C.\nCheck format.\n')
        self.assertEqual(out['turns'][0]['content'], '')


if __name__ == '__main__':
    unittest.main()
