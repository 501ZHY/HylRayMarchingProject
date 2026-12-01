import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from progressive_supervision import PrecisionSchedule,LossCalibration,brightness_scales,FixedAudit,compare_reference
from model import loss
from detail_training import DetailSampler,gradient_loss
from quality_gate import grade


class ProgressiveTests(unittest.TestCase):
    def test_plateau_advances_and_resume_preserves_sequence(self):
        s=PrecisionSchedule(1000,list(range(8)),20,patience=2);rng=np.random.default_rng(4)
        for step in range(100):
            s.before_update();s.record_update(s.choose_state(rng))
            if (step+1)%20==0:s.observe([1,2,3,4])
        self.assertEqual(s.directions,8)
        copy=PrecisionSchedule(1000,list(range(8)),20,patience=2);copy.load_state_dict(s.state_dict())
        for step in range(100,1000):
            self.assertEqual(s.before_update(),copy.before_update())
            state=s.choose_state(rng);s.record_update(state);copy.record_update(state)
            if (step+1)%20==0:self.assertEqual(s.observe([1,2,3,4]),copy.observe([1,2,3,4]))
        self.assertEqual(s.state_dict(),copy.state_dict());self.assertTrue(s.ready_to_freeze)
        self.assertEqual([h['directions'] for h in s.history],[8,16,32])

    def test_continuous_improvement_cannot_starve_final_joint_stage(self):
        from detail_training import late_learning_rate
        s=PrecisionSchedule(99000,list(range(64)),1000);rng=np.random.default_rng(2026)
        for step in range(1,99001):
            s.before_update();s.record_update(s.choose_state(rng))
            if step%1000==0:s.observe([.9**(step/1000)]*4)
        self.assertEqual([h['first_joint_update'] for h in s.history],[19801,39601,59401])
        self.assertTrue(all(min(h['state_visits'])>0 for h in s.history))
        self.assertEqual(s.stage_updates,39600);self.assertEqual(int(s.visits.min()),618)
        self.assertTrue(s.ready_to_freeze)
        self.assertGreater(late_learning_rate(59401,99000,.001),.0005)

    def test_single_improving_metric_does_not_reset_plateau(self):
        s=PrecisionSchedule(1000,[0],10,patience=2)
        for step in range(1,101):
            s.record_update(0)
            if step%10==0:s.observe([1,.8**(step/10),3,4])
        self.assertEqual(s.directions,8);self.assertEqual(s.history[0]['reason'],'multi_metric_plateau')

    def test_quality_or_frozen_checks_cannot_skip_joint_training(self):
        s=PrecisionSchedule(1000,[0],10)
        for _ in range(3):self.assertFalse(s.observe([1]*4,passed=True))
        self.assertFalse(s.ready_to_freeze)
        with self.assertRaises(ValueError):s.advance('forced')
        before=s.state_dict()
        self.assertFalse(s.observe([0]*4,passed=True,joint=False));self.assertEqual(s.state_dict(),before)

    def test_invalid_budget_and_legacy_resume_rejected(self):
        for budget,states,every in [(100,list(range(64)),10),(1000,[0],300)]:
            with self.assertRaises(ValueError):PrecisionSchedule(budget,states,every)
        s=PrecisionSchedule(1000,[0],100)
        with self.assertRaises(ValueError):s.load_state_dict({'stage':0})

    def test_direction_count_averages_without_increasing_weight(self):
        torch.manual_seed(4);target=torch.rand(16,6);pred=(target+.1).requires_grad_()
        n=torch.tensor([[0.,0.,1.]]).repeat(16,1);mask=torch.ones(16,dtype=torch.bool)
        args=(pred,target,n,mask,torch.ones(6),torch.ones(3)*.1)
        a=loss(*args,n[:4],return_terms=True)[2];b=loss(*args,n[:4].repeat(8,1),return_terms=True)[2]
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a,pred,retain_graph=True)[0],torch.autograd.grad(b,pred)[0])

    def test_loss_calibration_is_bounded_locked_and_restorable(self):
        c=LossCalibration(samples=2);p=torch.ones(5,requires_grad=True)
        for _ in range(2):c.observe(p,(p*p).mean(),(p*p*.1).mean(),(p*p*100).mean())
        self.assertEqual(c.direction,2.);self.assertLess(c.gradient,.01)
        locked=c.state_dict().copy();c.observe(p,p.sum()*100,p.sum(),p.sum())
        self.assertEqual(locked,c.state_dict())
        d=LossCalibration();d.load_state_dict(locked);self.assertEqual(c.state_dict(),d.state_dict())

    def test_brightness_floor_and_fixed_training_only_scale(self):
        targets=np.ones((2,4,6),np.float32);targets[0,:,:3]=0;targets[1,:,:3]=[1,2,3]
        d=SimpleNamespace(targets=targets);before=targets.copy()
        result=brightness_scales(d,[0,1],{0:np.arange(4),1:np.arange(4)})
        np.testing.assert_allclose(result['0'],[.005]*3)
        np.testing.assert_allclose(result['1'],np.array([1,2,3])*.282095)
        np.testing.assert_array_equal(targets,before)

    def test_one_state_or_metric_regression_cannot_be_hidden(self):
        ref={'states':[dict(state_index=s,surface_mae=.01,direction_mae=.02,gradient_mae=.03) for s in range(2)]}
        cur={'states':[dict(r) for r in ref['states']]};cur['states'][0]['surface_mae']=.0001;cur['states'][1]['direction_mae']=.03
        r=compare_reference(cur,ref);self.assertFalse(r['passed']);self.assertEqual(r['failed_metrics'],1)
        report=dict(cohorts={'known_reconstruction':dict(passed=True,severity=.1)},reference_guard=r,supervision_ready=True)
        self.assertEqual(grade(report,'reconstruction')[0],2)

    def fixture(self):
        count=1024;targets=np.ones((1,count,6),np.float32)*.1
        d=SimpleNamespace(meta={'total_pixels':count,'mappings':[dict(offset=0,size=count)],'fixed_normals':[[0,0,1],[0,0,-1]]},
            targets=targets,normals=np.tile([0.,0.,1.],(count,1)),surface=np.ones((1,count),bool),mapping_ids=np.zeros(count,np.int32))
        neighbors=np.full((count,4),-1);neighbors[:-1,0]=np.arange(1,count)
        return d,neighbors

    def test_fixed_audit_detects_direction_error_and_exact_reference(self):
        d,n=self.fixture();audit=FixedAudit(d,[0],{0:np.arange(1024)},n)
        model=torch.nn.Identity()
        def exact(model,data,features,state,ids,device):return data.targets[state,ids].copy()
        self.assertTrue(all(v==0 for k,v in audit.check(model,None,exact,'cpu')['states'][0].items() if k.endswith('_mae')))
        def wrong(*args):
            result=exact(*args);result[:,4]+=1;return result
        self.assertGreater(audit.check(model,None,wrong,'cpu')['states'][0]['direction_mae'],0)
        self.assertTrue(model.training)

    def test_fixed_high_gradient_details_are_guarded_separately(self):
        d,n=self.fixture();audit=FixedAudit(d,[0],{0:np.arange(1024)},n,detail_pools={0:np.array([511])})
        model=torch.nn.Identity()
        def exact(model,data,features,state,ids,device):return data.targets[state,ids].copy()
        def blurred(model,data,features,state,ids,device):
            c=exact(model,data,features,state,ids,device);c[ids==511,:3]+=.1;return c
        ref=audit.check(model,None,exact,'cpu');cur=audit.check(model,None,blurred,'cpu')
        self.assertEqual(cur['states'][0]['detail_pairs'],1)
        self.assertGreater(cur['states'][0]['detail_rgb_mae'],0.)
        self.assertGreater(cur['states'][0]['detail_gradient_mae'],0.)
        metrics={r['metric'] for r in compare_reference(cur,ref)['failures']}
        self.assertIn('detail_rgb_mae',metrics);self.assertIn('detail_gradient_mae',metrics)

    def test_dense_full_mapping_selection_survives_restore(self):
        d,n=self.fixture()
        def make(path):
            s=DetailSampler.__new__(DetailSampler);s.data=d;s.neighbors=n;s.states=[0];s.pixels={0:np.arange(1024)}
            s.tiles=[np.arange(1024)];s.local={0:[(0,np.arange(128),np.arange(1,129))]}
            s.precision=0;s.precision_seed=2026;s.dense_mappings={};s.output=path
            return s
        with tempfile.TemporaryDirectory() as path:
            s=make(Path(path));s.set_precision(2);self.assertGreater(len(s.local[0][0][1]),512)
            s.set_precision(3,dict(states=[dict(state_index=0,worst_tiles=[dict(tile=0)])]))
            self.assertEqual(len(s.local[0][0][1]),1024)
            restored=make(Path(path));restored.set_precision(3,dense_mappings=s.dense_mappings)
            np.testing.assert_array_equal(s.local[0][0][1],restored.local[0][0][1])

    def test_restore_retains_stage_two_anchors_after_full_mapping_skips_rng(self):
        data=SimpleNamespace(meta={'total_pixels':2048},mapping_ids=np.repeat([0,1],1024),surface=np.ones((1,2048),bool))
        neighbors=np.full((2048,4),-1,np.int64)
        def make(path):
            s=DetailSampler.__new__(DetailSampler);s.data=data;s.neighbors=neighbors;s.states=[0];s.pixels={0:np.arange(2048)}
            s.tiles=[np.arange(1024),np.arange(1024,2048)];s.local={0:[(i,p[:128],np.full(128,-1)) for i,p in enumerate(s.tiles)]}
            s.precision=0;s.precision_seed=2026;s.dense_mappings={};s.output=Path(path);return s
        with tempfile.TemporaryDirectory() as path:
            original=make(path);original.set_precision(2);original.set_precision(3,dense_mappings={0:[0]})
            direct=make(path);direct.set_precision(3,dense_mappings={0:[0]})
            self.assertGreater(len(original.local[0][1][1]),len(direct.local[0][1][1]))
            restored=make(path);restored.restore_precision(3,{0:[0]},[{'directions':8},{'directions':16},{'directions':32}])
            for a,b in zip(original.local[0],restored.local[0]):
                np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
            legacy=make(path);legacy.restore_precision(3,{0:[0]},[{'directions':8},{'directions':32}])
            np.testing.assert_array_equal(direct.local[0][1][1],legacy.local[0][1][1])


if __name__=='__main__':unittest.main()
