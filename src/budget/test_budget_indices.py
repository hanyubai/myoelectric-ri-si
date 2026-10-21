"""Meaningful sample-isolation and fixed-budget contract tests; synthetic labels only."""
import unittest
import numpy as np
from src.budget.budget_indices import (LABELS, REPS, center, segments, unique_span, window_rows,
                            disjoint, source_sessions, identity, make_index, unit_reference)

class BudgetIndexTests(unittest.TestCase):
    def fixture(self):
        y, r = [], []
        for c in LABELS:
            for rep in REPS:
                y.extend([0]*20 + [c]*4001)
                r.extend([0]*20 + [rep]*4001)
        return segments(np.asarray(y), np.asarray(r))

    def test_odd_length_exact_nesting(self):
        a, b = center((101, 4102), 1), center((101, 4102), 2)
        self.assertEqual(a[0]-b[0],1000)
        self.assertEqual(b[1]-a[1],1000)

    def test_short_segment_rejected(self):
        with self.assertRaises(ValueError): center((0,3999),2)

    def test_no_budget_search(self):
        with self.assertRaises(ValueError): center((0,9000),3)

    def test_missing_repetition_rejected(self):
        with self.assertRaises(ValueError): unique_span({},1,2)

    def test_multiple_segments_rejected(self):
        with self.assertRaises(ValueError): unique_span({(1,2):[(0,2000),(3000,6000)]},1,2)

    def test_nonfinite_labels_rejected(self):
        with self.assertRaises(ValueError): segments([np.nan],[2])

    def test_fractional_labels_rejected(self):
        with self.assertRaises(ValueError): segments([1],[2.5])

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError): segments([1,1],[2])

    def test_nested_overlap_rejected(self):
        with self.assertRaises(ValueError): disjoint([(0,10000)],[(4500,5000)])

    def test_touching_half_open_allowed(self):
        disjoint([(0,500),(100,600)],[(600,1100)])

    def test_source_rule_and_exclusions(self):
        self.assertEqual(source_sessions('S2_D3_T1'),['S2_D1_T1','S2_D1_T2','S2_D2_T1'])
        self.assertNotIn('S9_D1_T1',source_sessions('S9_D5_T2'))
        with self.assertRaises(ValueError): source_sessions('S1_D2_T1')

    def test_window_grid_counts(self):
        self.assertEqual(len(window_rows((0,2000),1,2)),16)
        self.assertEqual(len(window_rows((0,4000),1,2)),36)

    def test_complete_design_and_test_identity(self):
        spans,n=self.fixture();idx=make_index(spans,n,True)
        self.assertEqual(idx['source_full'].shape,(672,5))
        self.assertEqual(idx['test_full'].shape,(336,5))
        for rep in (2,4,6):
            u1,u2=[unit_reference('S1_D3_T1',idx,rep,b) for b in (1,2)]
            self.assertEqual(u1['test_rows'],u2['test_rows'])
            self.assertEqual(u1['source_sessions'],u2['source_sessions'])
            small=idx['calibration_full_1s'][u1['calibration_full_rows']]
            large=idx['calibration_full_2s'][u2['calibration_full_rows']]
            self.assertTrue(set(map(tuple,small)) <= set(map(tuple,large)))
            self.assertEqual(set(idx['test_full'][:,3]),{8,10,12})

    def test_training_blocks_and_unused_repetitions(self):
        spans,n=self.fixture();idx=make_index(spans,n,True)
        for b in (1,2):
            u=unit_reference('S1_D3_T1',idx,2,b)
            full=idx[u['calibration_full_key']][u['calibration_full_rows']]
            half=idx[u['calibration_half_key']]
            first,second=[half[u[f'calibration_half_{k}_rows']] for k in (0,1)]
            disjoint(first,second)
            self.assertTrue(set(map(tuple,first[:,:4])) <= set(map(tuple,full[:,:4])))
            self.assertTrue(set(map(tuple,second[:,:4])) <= set(map(tuple,full[:,:4])))
            self.assertEqual(set(full[:,3]),{2})
            self.assertEqual(len(full)-len(first)-len(second),28)

    def test_only_allowed_calibration_repetitions(self):
        spans,n=self.fixture();idx=make_index(spans,n,True)
        with self.assertRaises(ValueError): unit_reference('S1_D3_T1',idx,8,1)

    def test_session_identity_guard(self):
        for name in ('S0_D3_T1','S1_D6_T1','../S1_D3_T1'):
            with self.assertRaises(ValueError): identity(name)

if __name__=='__main__': unittest.main(verbosity=2)
