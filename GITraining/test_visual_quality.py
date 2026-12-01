import tempfile,unittest
from pathlib import Path
import numpy as np
from data import md5,write
from visual_quality import DEFAULT_LIMITS,analyze_pair,rasterize,load_plan
from quality_gate import QualityDecision,grade

class VisualTests(unittest.TestCase):
    def test_local_defect_cannot_hide_in_global_mean(self):
        a=np.ones((128,128,3),np.float32)*.1;b=a.copy();b[48:52,48:52]=.2
        v=dict(regions=[],profiles=[]);r=analyze_pair(a,b,np.ones((128,128),bool),v,DEFAULT_LIMITS)
        self.assertFalse(r['passed']);self.assertGreater(r['worst_regions'][0]['bad_fraction'],0)
        self.assertLess(r['whole']['rgb_mae'],.001)
    def test_reference_seam_is_not_model_error(self):
        a=np.ones((64,64,3),np.float32)*.1;a[:,32:]=.3
        v=dict(regions=[],profiles=[dict(name='seam',line=[0,.5,1,.5])]);mask=np.ones((64,64),bool)
        r=analyze_pair(a,a,mask,v,DEFAULT_LIMITS);self.assertTrue(r['passed']);self.assertEqual(r['profiles'][0]['peak_gradient_ratio'],0)
        b=a.copy();b[:,32:]+=.2;r=analyze_pair(a,b,mask,v,DEFAULT_LIMITS);self.assertFalse(r['passed']);self.assertGreater(r['profiles'][0]['peak_gradient_ratio'],1)
    def test_empty_roi_fails_and_invalid_plan_rejected(self):
        a=np.zeros((64,64,3));v=dict(regions=[dict(name='empty',rect=[0,0,.5,.5])],profiles=[]);mask=np.ones((64,64),bool);mask[:32,:32]=False
        self.assertFalse(analyze_pair(a,a,mask,v,DEFAULT_LIMITS)['passed'])
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'plan.json';write(p,dict(schema_version=1,views=[]))
            with self.assertRaises(ValueError):load_plan(p)
    def test_gate_prefers_validation_and_labels_fallback(self):
        d=QualityDecision(2,2)
        r={'cohorts':{'train':dict(passed=True,severity=.5),'validation':dict(passed=False,severity=2)}}
        self.assertIsNone(d.observe(r));self.assertIsNone(d.observe(r));self.assertEqual(d.observe(r),'train_only_passed')
        r['cohorts']['validation']=dict(passed=True,severity=.3)
        self.assertIsNone(d.observe(r));self.assertEqual(d.observe(r),'validation_passed')
        d=QualityDecision();r={'cohorts':{'known_reconstruction':dict(passed=True,severity=.4)}}
        self.assertIsNone(d.observe(r));self.assertEqual(d.observe(r),'known_reconstruction_passed')
    def test_raster_z_uv_and_cache(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'m').mkdir()
            tri=np.zeros((2,3,14),np.float32)
            tri[0,:,:3]=[[2,-1,-1],[2,1,-1],[2,0,1]];tri[1,:,:3]=tri[0,:,:3]*2
            tri[:,:,9]=1;tri[:,:,12:14]=[[[0,0],[1,0],[.5,1]]]*2
            p=root/'m/triangles.npy';np.save(p,tri)
            m=dict(stable_key='one',array_md5={'triangles.npy':md5(p)},width=8,height=8,padded_border=0,directory='m')
            v=dict(name='test',position=[0,0,0],forward=[1,0,0],right=[0,1,0],up=[0,0,1],width=64,height=64,fov=90)
            s=rasterize(root,[m],v,root/'cache');self.assertGreaterEqual(s['pixel'][32,32],0);self.assertTrue(np.allclose(s['normal'][32,32],[1,0,0]))
            self.assertGreater(s['pixel'][32,34]%8,s['pixel'][32,28]%8)
            again=rasterize(root,[m],v,root/'cache');np.testing.assert_array_equal(s['pixel'],again['pixel'])
    def test_near_clipped_triangle_renders(self):
        from visual_quality import _clip
        tri=np.array([[0,0,0,1,0,0,0,0],[1,1,0,1,0,0,1,0],[1,0,1,1,0,0,0,1]],float)
        clipped=_clip(tri,.1);self.assertEqual(len(clipped),2)
        self.assertTrue(all((t[:,0]>=.1-1e-8).all() for t in clipped))

if __name__=='__main__':unittest.main()
