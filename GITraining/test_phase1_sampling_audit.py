from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from phase1_sampling_audit import InstrumentedCoverageSampler,assert_batch_parity,audit_sampler
P=64;S=3
data=SimpleNamespace(mapping_ids=np.repeat(np.arange(4),16),normals=np.tile([0.,0.,1.],(P,1)).astype('float32'),
    surface=np.ones((S,P),bool),valid=np.ones((S,P),bool),targets=np.zeros((S,P,6),np.float32),uv=np.zeros((P,2),np.float32),meta={'mappings':[{}]*4},validation=[2])
normal=np.tile([.70710678,0.,.70710678],(8,8,1)).astype('float32')
gate=SimpleNamespace(training_views=[0],screens=[{'pixel':np.arange(P).reshape(8,8),'normal':normal}],masks={(0,0):np.ones((8,8),bool),(1,0):np.ones((8,8),bool)})
pixels={0:np.arange(P),1:np.arange(P)}
cold=InstrumentedCoverageSampler(data,[0,1],pixels,gate,2026,False)
assert assert_batch_parity(cold,256,3)['passed']
cb=cold.batch(256)
assert cb['_audit']['summary']['remaining_camera_hard']==64
assert cb['_audit']['summary']['neighbor_pairs']==0
assert not cb['_audit']['normal_changed'].any()
sampler=InstrumentedCoverageSampler(data,[0,1],pixels,gate,2026,False)
sampler.supervised=True;sampler.neighbors=np.stack([(np.arange(P)+1)%P]*4,-1)
for s in [0,1]:
    sampler.hard[s,0]=np.arange(16);sampler.direction_hard[s]=[np.arange(i*16,(i+1)*16) for i in range(4)]
assert assert_batch_parity(sampler,256,8)['passed']
summary,batches=audit_sampler(data,gate,[0,1],pixels,2026,4,sampler=sampler,batch_size=256)
for state,row in summary['states'].items():
    assert row['source_counts']==dict(uniform_uv=256,mapping_rotation=256,camera_uniform=256,camera_hard=0,direction_hard=128,neighbor=128)
    assert row['camera_anchor_normals_changed_over_0_1_degree']>0
    assert row['camera_anchor_angle_max']>44
    assert row['unique_primary_texels']<=P
assert set(batches)=={0,1}
try:audit_sampler(data,gate,[0,2],pixels,2026,sampler=sampler)
except ValueError:pass
else:raise AssertionError('Validation leakage guard did not fire')
print('PASS: cold/warm exact parity, provenance, replacement budget, normal changes, unique coverage, validation leakage guard')
