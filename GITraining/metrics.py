import numpy as np
from data import LUMA

class Stats:
    """Same 2048 logarithmic bins and reference luminance convention as UE CPU validator."""
    def __init__(self):
        self.count=0;self.abs=0.;self.sq=0.;self.ya=0.;self.ysq=0.;self.yr=0.;self.peak=0.;self.zero=0
        self.hist=np.zeros(2048,np.int64);self.band_count=np.zeros(3,np.int64);self.band_abs=np.zeros(3)
    def add(self,reference,prediction):
        a=np.asarray(reference,np.float64).reshape(-1,3);b=np.asarray(prediction,np.float64).reshape(-1,3)
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite evaluation output')
        if not len(a):return
        d=abs(a-b);e=d.max(-1);y=a@LUMA;dy=abs(b@LUMA-y)
        self.count+=len(a);self.abs+=float(d.sum());self.sq+=float((d*d).sum());self.ya+=float(dy.sum());self.ysq+=float((dy*dy).sum());self.yr+=float((dy/np.maximum(abs(y),.001)).sum());self.peak=max(self.peak,float(e.max()))
        self.zero+=int((e==0).sum());positive=e[e>0];bins=np.clip(np.floor((np.log10(positive)+12)/18*2048).astype(int),0,2047);self.hist+=np.bincount(bins,minlength=2048)
        bands=np.where(y<.01,0,np.where(y<1,1,2));self.band_count+=np.bincount(bands,minlength=3);self.band_abs+=np.bincount(bands,weights=d.sum(-1),minlength=3)
    def merge(self,other):
        for k in ('count','abs','sq','ya','ysq','yr','zero'):setattr(self,k,getattr(self,k)+getattr(other,k))
        self.peak=max(self.peak,other.peak);self.hist+=other.hist;self.band_count+=other.band_count;self.band_abs+=other.band_abs
    def quantile(self,q):
        target=int(np.ceil(self.count*q))
        if self.zero>=target:return 0.
        i=int(np.searchsorted(np.cumsum(self.hist)+self.zero,target))
        return self.peak if i>=2047 else min(self.peak,10**(-12+18*(i+1)/2048))
    def json(self):
        if not self.count:return {'sample_count':0}
        return {'sample_count':self.count,'rgb_mae':self.abs/(3*self.count),'rgb_rmse':np.sqrt(self.sq/(3*self.count)),
                'max_channel_error':self.peak,'max_channel_error_p95_upper':self.quantile(.95),'max_channel_error_p99_upper':self.quantile(.99),
                'luminance_mae':self.ya/self.count,'luminance_rmse':np.sqrt(self.ysq/self.count),'luminance_mean_relative_error_floor_0.001':self.yr/self.count,
                'reference_luminance_bands_lt0.01_lt1_ge1':[{'count':int(c),'rgb_mae':float(a/(3*c)) if c else None} for c,a in zip(self.band_count,self.band_abs)]}

def collection():return {pair:{domain:Stats() for domain in ('surface','fixed_directions')} for pair in ('model_vs_raw','model_vs_hq','raw_vs_hq','train_mean_vs_raw')}
def serialize(stats):return {p:{d:s.json() for d,s in domains.items()} for p,domains in stats.items()}
def merge(dest,source):
    for p in dest:
        for d in dest[p]:dest[p][d].merge(source[p][d])
