import copy
import unittest
from quality_gate import grade,QualityDecision

def report(failed=10,mae=.01,ready=True,passed=False):
    row=dict(grid_regions_failed=failed,worst_regions=[],whole=dict(rgb_mae=mae,bad_fraction=.4))
    cohort=dict(passed=passed,severity=100.,checks=[row])
    return dict(supervision_ready=ready,cohorts=dict(train=copy.deepcopy(cohort),validation=cohort),
                directional_audit=dict(validation=dict(states=[dict(rgb_mae=mae)])))

class SharedSelectionTests(unittest.TestCase):
    def test_saturated_worst_region_still_selects_improvement(self):
        self.assertLess(grade(report(failed=2),'heldout'),grade(report(failed=10),'heldout'))
        self.assertLess(grade(report(mae=.001),'heldout'),grade(report(mae=.01),'heldout'))
    def test_complete_supervision_and_acceptance_priority(self):
        self.assertLess(grade(report(ready=True),'heldout'),grade(report(failed=0,mae=.0001,ready=False),'heldout'))
        self.assertLess(grade(report(passed=True),'heldout'),grade(report(failed=0,mae=.0001),'heldout'))
    def test_better_unmet_model_is_not_accepted(self):
        decision=QualityDecision()
        for i in range(10):self.assertIsNone(decision.observe(report(failed=1,mae=.001)))

if __name__=='__main__':unittest.main()
