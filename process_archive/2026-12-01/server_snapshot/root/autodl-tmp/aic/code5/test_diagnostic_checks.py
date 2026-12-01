import unittest
import warnings
import numpy as np
import torch
from fusion_common import check_probability
from model_worker import audit_normalization


class DiagnosticTests(unittest.TestCase):
    def test_minor_probability_sum_warns_without_modifying_values(self):
        p=np.full((8,1024,1024),np.float32(1.00001/8))
        before=p.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');check_probability(p)
        self.assertTrue(caught)
        np.testing.assert_array_equal(p,before)

    def test_invalid_probabilities_still_fail(self):
        p=np.full((8,1024,1024),np.float32(.25))
        with self.assertRaises(ValueError):check_probability(p)
        p.fill(.125);p[0,0,0]=np.nan
        with self.assertRaises(ValueError):check_probability(p)

    def test_near_ties_are_recorded_and_larger_reversals_fail(self):
        raw=torch.tensor([0.,1e-8,-100.,-100.,-100.,-100.,-100.,-100.])[:,None,None]
        native=(raw.argmax(0)+1).byte().numpy()
        p=raw.softmax(0).numpy();p[0]=.5000001;p[1]=.4999999
        before=p.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');result=audit_normalization(raw,native,p)
        self.assertEqual(result['endpoint_mismatch_pixels'],1)
        self.assertTrue(caught)
        np.testing.assert_array_equal(p,before)
        p[0]=.51;p[1]=.49
        with self.assertRaises(ValueError):audit_normalization(raw,native,p)


if __name__=='__main__':unittest.main()
