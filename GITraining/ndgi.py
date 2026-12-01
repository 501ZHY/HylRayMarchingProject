"""NDGI hybrid fields and independent tile decoders, adapted to six UE HQ coefficients.

Paper: https://arxiv.org/html/2604.12625v1, sections 3.3, 3.4, 4.
Raw random states use an explicit storage coordinate, NOT physical time. No BC7
bitstream is produced: block endpoint/weight simulation and uint8 export are distinct.
"""
import math
import numpy as np
import torch
from torch import nn


def round4(n): return max(4, (int(n)+3)//4*4)


def layout(mappings, tile_size=128, temporal_2d=24, temporal_3d=12):
    if tile_size < 4 or tile_size % 4 or temporal_2d < 2 or temporal_3d < 2:
        raise ValueError('Tile size must be a positive multiple of four; temporal sizes must be >= 2')
    if not mappings or any(m['index'] != i or min(m['width'],m['height']) < 1 for i,m in enumerate(mappings)):
        raise ValueError('Mappings must be nonempty, positive-sized and indexed consecutively')
    tiles=[]; maps=[]; shapes={k:[] for k in ('uv','ut','vt','uvt')}
    for m in mappings:
        nx=(m['width']+tile_size-1)//tile_size
        maps.append([m['offset'],m['width'],len(tiles),nx])
        for y in range(0,m['height'],tile_size):
            for x in range(0,m['width'],tile_size):
                w=min(tile_size,m['width']-x);h=min(tile_size,m['height']-y)
                tiles.append(dict(mapping=m['index'],x=x,y=y,width=w,height=h))
                shapes['uv'].append([round4(w),round4(h),1])
                shapes['ut'].append([round4(math.ceil(w/2)),temporal_2d,1])
                shapes['vt'].append([round4(math.ceil(h/2)),temporal_2d,1])
                shapes['uvt'].append([round4(math.ceil(w/4)),round4(math.ceil(h/4)),temporal_3d])
    return dict(tile_size=tile_size,maps=maps,tiles=tiles,shapes=shapes)


class FeatureField(nn.Module):
    """Flattened variable-size fields. BC simulation uses 2 endpoints + 16 weights/block."""
    def __init__(self, shapes, channels, block=False, packed=None):
        super().__init__();self.channels=channels;self.block=block;self.is3d=shapes[0][2]>1
        sizes=np.array(shapes,dtype=np.int64);counts=np.prod(sizes,axis=1)
        offsets=np.r_[0,np.cumsum(counts)[:-1]]
        self.register_buffer('sizes',torch.tensor(sizes),persistent=False)
        self.register_buffer('offsets',torch.tensor(offsets),persistent=False)
        self.total=int(counts.sum());self.frozen=False
        self.register_buffer('cached',None,persistent=False)
        if packed is not None:
            if packed.dtype!=torch.uint8 or tuple(packed.shape)!=(self.total,channels):raise ValueError('Packed feature layout mismatch')
            self.register_buffer('packed',packed);self.frozen=True
        elif block:
            blocks=(sizes[:,0]//4)*(sizes[:,1]//4)*sizes[:,2]
            self.register_buffer('block_offsets',torch.tensor(np.r_[0,np.cumsum(blocks)[:-1]]),persistent=False)
            self.endpoints=nn.Parameter(torch.randn(int(blocks.sum()),2,channels)*.3)
            self.weights=nn.Parameter(torch.randn(int(blocks.sum()),16)*.3)
        else:
            self.values=nn.Parameter(torch.randn(self.total,channels)*.3)

    def indices(self,tile,xyz):
        s=self.sizes[tile];p=torch.minimum(torch.maximum(xyz,torch.zeros_like(xyz)),s-1)
        return self.offsets[tile]+(p[...,2]*s[...,1]+p[...,1])*s[...,0]+p[...,0],p,s

    def fetch(self,tile,xyz,quantized=False):
        index,p,s=self.indices(tile,xyz)
        if hasattr(self,'packed'):return self.packed[index].float()/255.
        if self.cached is not None:return self.cached[index].float()/255.
        if self.block:
            block=self.block_offsets[tile]+(p[...,2]*(s[...,1]//4)+p[...,1]//4)*(s[...,0]//4)+p[...,0]//4
            weight=self.weights[block,(p[...,1]%4)*4+p[...,0]%4].sigmoid().unsqueeze(-1)
            ep=self.endpoints[block].sigmoid();v=ep[...,0,:]*(1-weight)+ep[...,1,:]*weight
        else:v=self.values[index].sigmoid()
        return torch.round(v*255)/255 if quantized else v

    def sample(self,tile,coordinate):
        # Spatial coordinates have GPU texture-center semantics. Temporal endpoints
        # map to the first/last slices (align_corners=True in the time dimension).
        s=self.sizes[tile];pos=coordinate.clone()
        pos[:,:2]=pos[:,:2]*s[:,:2]-.5
        pos[:,2]=pos[:,2]*(s[:,2]-1)
        lo=pos.floor().long();f=pos-lo
        out=0.
        for z in (range(2) if self.is3d else range(1)):
            for y in range(2):
                for x in range(2):
                    offset=lo.new_tensor([x,y,z]);weight=(f[:,0] if x else 1-f[:,0])*(f[:,1] if y else 1-f[:,1])
                    if self.is3d:weight=weight*(f[:,2] if z else 1-f[:,2])
                    out=out+self.fetch(tile,lo+offset,quantized=not self.training or self.frozen)*weight[:,None]
        if self.training and not self.frozen:out=out+(torch.rand_like(out)-.5)/256.
        return out

    @torch.no_grad()
    def materialize(self):
        if hasattr(self,'packed'):return self.packed.detach().cpu()
        if self.cached is not None:return self.cached.detach().cpu()
        parts=[]
        for i,sz in enumerate(self.sizes.tolist()):
            w,h,d=sz;idx=torch.arange(w*h*d,device=self.sizes.device)
            xyz=torch.stack((idx%w,idx//w%h,idx//(w*h)),-1);tid=torch.full_like(idx,i)
            parts.append(torch.round(self.fetch(tid,xyz)*255).to(torch.uint8).cpu())
        return torch.cat(parts)

    def freeze(self):
        self.cached=self.materialize().to(self.sizes.device);self.frozen=True
        self.requires_grad_(False)


class TileDecoder(nn.Module):
    def __init__(self,count,width=16):
        super().__init__();self.weights=nn.ParameterList();self.biases=nn.ParameterList()
        for a,b in ((16,width),(width,width),(width,6)):
            self.weights.append(nn.Parameter(torch.randn(count,a,b)/math.sqrt(a)))
            self.biases.append(nn.Parameter(torch.zeros(count,b)))
        nn.init.zeros_(self.weights[-1]);nn.init.zeros_(self.biases[-1])

    def forward(self,x,tile):
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            x=torch.bmm(x.unsqueeze(1),w[tile]).squeeze(1)+b[tile]
            if i<2:x=nn.functional.gelu(x)
        return x


class NDGIModel(nn.Module):
    def __init__(self,layout,width=16,block_simulation=True,packed=None):
        super().__init__();self.layout=layout;self.width=width;self.phase='joint'
        self.register_buffer('mapping_layout',torch.tensor(layout['maps'],dtype=torch.long),persistent=False)
        self.register_buffer('tile_extents',torch.tensor([[t['width'],t['height']] for t in layout['tiles']],dtype=torch.float32),persistent=False)
        self.fields=nn.ModuleDict({k:FeatureField(layout['shapes'][k],4 if k in ('uv','uvt') else 2,
                                block_simulation and k in ('uv','uvt'),None if packed is None else packed[k]) for k in layout['shapes']})
        self.decoder=TileDecoder(len(layout['tiles']),width)
        self.register_buffer('mean',torch.zeros(6));self.register_buffer('scale',torch.ones(6))

    def coordinates(self,mapping,pixel):
        info=self.mapping_layout[mapping];p=pixel-info[:,0];x=p%info[:,1];y=p//info[:,1];size=self.layout['tile_size']
        tile=info[:,2]+(y//size)*info[:,3]+x//size
        # Feature dimensions are padded to 4, but geometry spans the actual tile extent.
        uv=torch.stack((x%size+.5,y%size+.5),-1)/self.tile_extents[tile]
        return tile,uv

    def forward(self,mapping,uv,lighting,pixel):
        tile,uv=self.coordinates(mapping,pixel);t=lighting[:,0];zero=torch.zeros_like(t)
        # ut/vt store time along their second axis; convert t to texel-center coords.
        nt=self.fields['ut'].sizes[tile,1];tc=(t*(nt-1)+.5)/nt
        vectors=[self.fields['uv'].sample(tile,torch.stack((uv[:,0],uv[:,1],zero),-1)),
                 self.fields['ut'].sample(tile,torch.stack((uv[:,0],tc,zero),-1)),
                 self.fields['vt'].sample(tile,torch.stack((uv[:,1],tc,zero),-1)),
                 self.fields['uvt'].sample(tile,torch.stack((uv[:,0],uv[:,1],t),-1)),
                 torch.stack((torch.sin(math.pi*t),torch.cos(math.pi*t),torch.sin(2*math.pi*t),torch.cos(2*math.pi*t)),-1)]
        return self.mean+self.decoder(torch.cat(vectors,-1),tile)*self.scale

    def freeze_features(self):
        for field in self.fields.values():field.freeze()
        self.phase='decoder_finetune'

    @torch.no_grad()
    def packed_artifact(self):
        return {'format':'ndgi_uint8_features_v1','layout':self.layout,'width':self.width,
                'features':{k:f.materialize() for k,f in self.fields.items()},
                'decoder':{k:v.cpu() for k,v in self.decoder.state_dict().items()},
                'mean':self.mean.cpu(),'scale':self.scale.cpu(),
                'compression':'uint8 feature tables; block-simulated but NOT BC7 bitstreams'}

    @classmethod
    def from_artifact(cls,a):
        if a['format']!='ndgi_uint8_features_v1':raise ValueError('Unknown NDGI artifact')
        model=cls(a['layout'],a['width'],packed=a['features']);model.decoder.load_state_dict(a['decoder'])
        model.mean.copy_(a['mean']);model.scale.copy_(a['scale']);return model


def state_coordinates(count):
    return np.linspace(0,1,count,dtype=np.float32)[:,None]
