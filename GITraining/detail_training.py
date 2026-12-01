"""Training-only detail sampling, topology-safe gradients and local acceptance.

No learned parameters or inference operations are added to the NDGI artifact.
"""
import math
from pathlib import Path
import numpy as np
import torch
from data import read, write, check, md5, decode_raw, LUMA
from model import reconstruct
from runtime import progress


def triangle_owners(triangles, w, h, pad):
    """Conservative UV raster: edges and overlaps have no owner."""
    owner = np.full((h, w), -1, np.int32)
    hits = np.zeros((h, w), np.uint8)
    for ti, tri in enumerate(triangles.astype(np.float64)):
        p = tri[:, 12:14] * [w-2*pad, h-2*pad] + pad - .5
        ab, ac = p[1]-p[0], p[2]-p[0]
        det = ab[0]*ac[1]-ab[1]*ac[0]
        if abs(det) < 1e-12:
            continue
        lo = np.ceil(np.clip(p.min(0), [pad, pad], [w-pad-1, h-pad-1])).astype(int)
        hi = np.floor(np.clip(p.max(0), [pad, pad], [w-pad-1, h-pad-1])).astype(int)
        xx, yy = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
        dx, dy = xx-p[0, 0], yy-p[0, 1]
        b = (dx*ac[1]-dy*ac[0])/det
        c = (ab[0]*dy-ab[1]*dx)/det
        low = np.minimum(np.minimum(1-b-c, b), c)
        covered = low >= -1e-8
        xx, yy, low = xx[covered], yy[covered], low[covered]
        bad = (hits[yy, xx] != 0) | (low <= 1e-7)
        hits[yy, xx] = np.where(bad, 2, 1)
        owner[yy, xx] = np.where(bad, -1, ti)
    return owner


def topology_neighbors(owner, normals):
    h, w = owner.shape
    out = np.full((h*w, 4), -1, np.int32)
    grid = np.arange(h*w).reshape(h, w)
    for a, b, ai, bi in ((np.s_[:, :-1], np.s_[:, 1:], 0, 1),
                         (np.s_[:-1, :], np.s_[1:, :], 2, 3)):
        valid = (owner[a] >= 0) & (owner[a] == owner[b])
        valid &= (normals[a]*normals[b]).sum(-1) > .99
        p, q = grid[a][valid], grid[b][valid]
        out[p, ai] = q
        out[q, bi] = p
    return out


def late_learning_rate(step, joint_end, base, freeze_step=None):
    """Keep early optimization unchanged; cosine decay never increases at freeze."""
    start = max(1, int(joint_end*.2))
    t = np.clip((step-start)/max(joint_end-start, 1), 0., 1.)
    rate = base*(.05+.95*.5*(1+math.cos(math.pi*t)))
    if freeze_step is not None:
        at_freeze = late_learning_rate(freeze_step-1, joint_end, base)
        rate = min(rate, at_freeze*.5)
    return float(rate)


def gradient_loss(pred, target, normal, p, q, rgb_scale):
    if not len(p):
        return pred.sum()*0
    n = normal/torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp_min(1e-30)
    a = torch.log1p(reconstruct(pred, n).clamp_min(0)/rgb_scale)
    b = torch.log1p(reconstruct(target, n).clamp_min(0)/rgb_scale)
    # Match target differences; this is not a smoothing/total-variation penalty.
    return torch.nn.functional.smooth_l1_loss(a[p]-a[q], b[p]-b[q], beta=.02)


class DetailSampler:
    def __init__(self, data, states, pixels, layout, geometry, output, seed):
        self.data, self.states, self.pixels = data, states, pixels
        self.rng = np.random.default_rng(seed)
        self.output = Path(output); self.output.mkdir(parents=True, exist_ok=True)
        ds = read(Path(geometry)/'dataset.json')
        if len(ds['mappings']) != len(data.meta['mappings']):
            raise ValueError('Detail geometry mapping count mismatch')
        self.neighbors = np.full((data.meta['total_pixels'], 4), -1, np.int32)
        for m, g in zip(data.meta['mappings'], ds['mappings']):
            if m['key'] != g['stable_key'] or m['geometry_md5'] != g['geometry_md5']:
                raise ValueError('Detail geometry identity mismatch')
            file = Path(geometry)/g['directory']/'triangles.npy'
            check(file, g['array_md5']['triangles.npy'])
            w, h, off = m['width'], m['height'], m['offset']
            owner = triangle_owners(np.load(file), w, h, m['pad'])
            n = np.asarray(data.normals[off:off+m['size']]).reshape(h, w, 3)
            nei = topology_neighbors(owner, n)
            self.neighbors[off:off+m['size']] = np.where(nei >= 0, nei+off, -1)
        self.high, self.hard, self.tile_hard, self.pair_pools, self.local = {}, {}, {}, {}, {}
        self.tiles = []
        for t in layout['tiles']:
            m = data.meta['mappings'][t['mapping']]
            yy, xx = np.mgrid[t['y']:t['y']+t['height'], t['x']:t['x']+t['width']]
            self.tiles.append((m['offset']+yy*m['width']+xx).ravel())
        safe = np.maximum(self.neighbors, 0)
        normals = np.asarray(data.normals, np.float64)
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-30)
        self.normals = normals
        self.hard_refreshes = 0
        self.camera_pixels=None;self.camera_normals=None;self.camera_hard={};self.camera_extreme={}
        self.precision=0;self.dense_mappings={};self.precision_seed=seed
        self.screen_policy='legacy'
        for state in states:
            progress(states.index(state), len(states), f'Detail pools: state {state}')
            surface = np.asarray(data.surface[state], bool).copy()
            domain = np.zeros(len(surface), bool); domain[pixels[state]] = True; surface &= domain
            valid_pair = (self.neighbors >= 0) & surface[:, None] & surface[safe]
            # Every pool contains only usable training texels from this state.
            rgb = decode_raw(data.targets[state], normals)
            lum = rgb@LUMA
            gradient = np.max(np.where(valid_pair, abs(lum[:, None]-lum[safe]), 0), axis=1)
            pair_pixels = np.flatnonzero(valid_pair.any(1))
            self.pair_pools[state] = pair_pixels
            threshold = np.quantile(gradient[pair_pixels], .8) if len(pair_pixels) else 0
            self.high[state] = pair_pixels[gradient[pair_pixels] >= max(threshold, 1e-8)]
            if not len(self.high[state]): self.high[state] = pixels[state]
            self.hard[state] = self.high[state]
            rng = np.random.default_rng(seed+7000+state)
            checks = []
            for ti, ids in enumerate(self.tiles):
                ids = ids[np.asarray(data.valid[state,ids],bool)&domain[ids]]
                if not len(ids): continue
                uniform = rng.choice(ids, min(96, len(ids)), replace=False)
                order = ids[np.argsort(gradient[ids])[-min(32, len(ids)):]]
                chosen = np.unique(np.r_[uniform, order])
                # Deterministic neighbor choice only for geometrically safe pairs.
                pair_ok = valid_pair[chosen]
                partner = self.neighbors[chosen, pair_ok.argmax(1)]
                partner[~pair_ok.any(1)] = -1
                checks.append((ti, chosen, partner))
            self.local[state] = checks
            self.tile_hard[state] = np.array([p[np.argmax(gradient[p])] for _,p,_ in checks],np.int64)
        write(self.output/'sampling.json', dict(schema_version=1,
            source_geometry=str(geometry), source_manifest_md5=md5(Path(geometry)/'dataset.json'),
            mixture=dict(uniform=.5, high_gradient=.25, hard_error=.25),
            hard_policy='With cameras: thirds global error, per-tile worst, camera error (half top-8192, half top-64). Without cameras: halves global/per-tile. Mapped texels without geometric normals use all frozen directions for local error.',
            neighbor_policy='Same triangle, strict interior, no overlaps, normals dot > .99, both per-state surface masks valid',
            gradient_weight=.25, gradient_beta=.02,
            acceptance_scope='All states; each mapped tile: up to 96 fixed uniform plus 32 strongest-gradient texels, with safe neighbors. Unknown geometric normals checked over all frozen directions. Sampled local gate, not exhaustive certification.',
            pool_counts={str(s):dict(high=len(self.high[s]), pairs=len(self.pair_pools[s]), tiles=len(self.local[s])) for s in states}))

    def attach_camera(self,gate):
        self.camera_pixels=np.concatenate([s['pixel'].ravel() for s in gate.screens])
        self.camera_normals=np.concatenate([s['normal'].reshape(-1,3) for s in gate.screens]).astype(np.float32)
        self.camera_offsets=np.r_[0,np.cumsum([s['pixel'].size for s in gate.screens])]
        self.camera_by_view={s:{} for s in self.states}
        self.camera_uniform={s:{} for s in self.states}
        self.training_views=getattr(gate,'training_views',list(range(len(gate.screens))))
        for s in self.states:
            domain=np.zeros(self.data.meta['total_pixels'],bool);domain[self.pixels[s]]=True
            for v in self.training_views:
                pixels=gate.screens[v]['pixel'].ravel();safe=np.maximum(pixels,0)
                visible=gate.masks[s,v].ravel()&(pixels>=0)&domain[safe]
                ids=np.flatnonzero(visible)+self.camera_offsets[v]
                if len(ids):self.camera_uniform[s][v]=ids
            pools=list(self.camera_uniform[s].values())
            ids=np.concatenate(pools) if pools else np.empty(0,np.int64)
            self.camera_hard[s]=ids;self.camera_extreme[s]=ids

    def set_screen_policy(self,policy):
        if policy not in ('legacy','coverage','aligned'):raise ValueError('Unknown screen sampling policy')
        if policy!='legacy' and any(not self.camera_uniform[s] for s in self.states):
            raise ValueError('Screen coverage needs a training camera seeing the scoped training surfaces in every state')
        self.screen_policy=policy
        metadata=read(self.output/'sampling.json')
        metadata['screen_policy']=policy
        if policy!='legacy':
            metadata.update(mixture=dict(uniform_uv=.4,uniform_screen=.25,high_gradient=.25,hard=.1),
                hard_policy='Anchor quotas; equal training-camera probability, then uniform valid screen pixels. Hard anchors split global/tile/camera; extreme camera <=1% total batch. Validation cameras excluded.',
                neighbor_fraction=.25,training_views=self.training_views,
                camera_coverage={str(s):{str(v):len(ids) for v,ids in self.camera_uniform[s].items()} for s in self.states})
        write(self.output/'sampling.json',metadata)

    def set_precision(self,stage,previous=None,dense_mappings=None):
        """Keep uniform coverage; densify checks and fix full worst mappings once.

        Selection is checkpointed so resume cannot silently change acceptance.
        """
        if stage<=self.precision:return
        self.precision=stage
        if stage<2:return
        if dense_mappings is not None:self.dense_mappings={int(k):v for k,v in dense_mappings.items()}
        elif stage==3 and previous:
            for row in previous['states']:
                chosen=[]
                for t in row['worst_tiles']:
                    mapping=int(self.data.mapping_ids[self.tiles[t['tile']][0]])
                    if mapping not in chosen:chosen.append(mapping)
                    if len(chosen)==2:break
                self.dense_mappings[row['state_index']]=chosen
        for s in self.states:
            domain=np.zeros(self.data.meta['total_pixels'],bool);domain[self.pixels[s]]=True
            rng=np.random.default_rng(self.precision_seed+7000+s)
            checks=[]
            for ti,old,_ in self.local[s]:
                ids=self.tiles[ti];ids=ids[domain[ids]]
                full=stage==3 and int(self.data.mapping_ids[ids[0]]) in self.dense_mappings.get(s,[])
                p=ids if full else np.unique(np.r_[old,rng.choice(ids,min(512,len(ids)),replace=False)])
                ok=(self.neighbors[p]>=0)&np.asarray(self.data.surface[s,p],bool)[:,None]
                ok &= np.asarray(self.data.surface[s,np.maximum(self.neighbors[p],0)],bool)
                q=self.neighbors[p,ok.argmax(1)].copy();q[~ok.any(1)]=-1
                checks.append((ti,p,q))
            self.local[s]=checks
        write(self.output/'precision.json',dict(stage=stage,dense_mappings=self.dense_mappings,
            samples={str(s):sum(len(p) for _,p,_ in self.local[s]) for s in self.states},
            scope='512 uniform plus retained anchors per tile; full mapped texels in fixed worst mappings at final stage'))

    def restore_precision(self, stage, dense_mappings, history):
        """Replay visited stages: stage 3 retains stage-2 anchors, not just its seed.

        Full mappings skip RNG draws in stage 3. Direct 0->3 restoration would
        therefore lose stage-2 anchors in later tiles. Legacy runs that skipped
        16 directions deliberately retain their original 0->3 audit domain.
        """
        if stage>=3 and any(h.get('directions')==16 for h in history):
            self.set_precision(2)
        self.set_precision(stage,dense_mappings=dense_mappings)

    def observe_camera(self,state,view,reference,prediction,mask,limits):
        if state not in self.states or view not in self.training_views:return
        tol=limits['absolute']+limits['relative']*np.maximum(abs(reference@LUMA),limits['luminance_floor'])
        ratio=abs(reference-prediction).max(-1)/tol
        allowed=self.camera_uniform[state].get(view,np.empty(0,np.int64))-self.camera_offsets[view]
        ids=allowed[mask.ravel()[allowed]];order=ids[np.argsort(ratio.ravel()[ids])]
        self.camera_by_view[state][view]=(order[-8192:]+self.camera_offsets[view],order[-64:]+self.camera_offsets[view])
        self.camera_hard[state]=np.concatenate([x[0] for x in self.camera_by_view[state].values()])
        self.camera_extreme[state]=np.concatenate([x[1] for x in self.camera_by_view[state].values()])

    def batch(self, batch_size, state=None):
        rng = self.rng; s = int(rng.choice(self.states) if state is None else state); pairs = batch_size//4
        if s not in self.states:raise ValueError('Batch state outside training set')
        count = batch_size-pairs; counts = [count//2, count//4, count-count//2-count//4]
        uniform_cam=np.empty(0,np.int64);extreme_count=0
        if getattr(self,'screen_policy','legacy')!='legacy':
            counts=[int(count*.4),int(count*.25),0];uniform_count=int(count*.25)
            counts[2]=count-sum(counts)-uniform_count
            camera_count=counts[2]//3;global_hard=(counts[2]-camera_count)//2;tile_count=counts[2]-camera_count-global_hard
            pools=list(self.camera_uniform[s].values())
            # Equal view probability, uniform screen pixels within each view.
            allocated=rng.multinomial(uniform_count,np.full(len(pools),1/len(pools)))
            uniform_cam=np.concatenate([rng.choice(ids,n,replace=True) for ids,n in zip(pools,allocated)])
            extreme_count=min(batch_size//100,camera_count//2)
            hard_cam=rng.choice(self.camera_hard[s],camera_count-extreme_count,replace=True)
            extreme_cam=rng.choice(self.camera_extreme[s],extreme_count,replace=True)
            cam=np.r_[uniform_cam,hard_cam,extreme_cam].astype(np.int64)
            camera_count=len(cam)
        else:
            camera_count=counts[2]//3 if self.camera_pixels is not None and len(self.camera_hard[s]) and len(self.camera_extreme[s]) else 0
            global_hard=(counts[2]-camera_count)//2
            tile_count=counts[2]-camera_count-global_hard
            cam=np.r_[rng.choice(self.camera_hard[s],camera_count//2,replace=True),rng.choice(self.camera_extreme[s],camera_count-camera_count//2,replace=True)].astype(np.int64) if camera_count else np.empty(0,np.int64)
        base = np.concatenate([rng.choice(self.pixels[s],counts[0],replace=True),
                               rng.choice(self.high[s],counts[1],replace=True),
                               rng.choice(self.hard[s],global_hard,replace=True),
                               rng.choice(self.tile_hard[s],tile_count,replace=True),
                               self.camera_pixels[cam] if camera_count else np.empty(0,np.int64)])
        # Pair additions are explicit; the anchor mixture remains 50/25/25.
        safe = np.maximum(self.neighbors[base], 0)
        ok = (self.neighbors[base] >= 0) & np.asarray(self.data.surface[s, base], bool)[:, None]
        ok &= np.asarray(self.data.surface[s, safe], bool)
        if camera_count:ok[-camera_count:]=False
        candidates = np.flatnonzero(ok.any(1))
        if len(candidates):
            # Later checks need more distinct legal edges, not repeated copies
            # of the same difficult pair. Preserve the existing anchor mixture.
            if getattr(self,'precision',0)>=2:
                ap,side=np.nonzero(ok)
                take=rng.choice(len(ap),min(pairs,len(ap)),replace=False)
                pi=ap[take];partner=self.neighbors[base[pi],side[take]]
            else:
                pi = rng.choice(candidates, pairs, replace=True)
                choices = np.where(ok[pi], rng.random((pairs, 4)), -1).argmax(1)
                partner = self.neighbors[base[pi], choices]
        else:
            pi = np.empty(0, np.int64); partner = np.empty(0, np.int64)
        p = np.r_[base, partner].astype(np.int64)
        normals=np.asarray(self.data.normals[p]).copy();surface=np.asarray(self.data.surface[s,p],bool).copy()
        if camera_count:
            normals[len(base)-camera_count:len(base)]=self.camera_normals[cam]
            surface[len(base)-camera_count:len(base)]=True
        screen_uniform=np.zeros(len(p),bool)
        screen_uniform[len(base)-camera_count:len(base)-camera_count+len(uniform_cam)]=True
        return dict(state=s, pixel=torch.from_numpy(p), mapping=torch.from_numpy(np.asarray(self.data.mapping_ids[p], np.int64)),
                    uv=torch.from_numpy(np.asarray(self.data.uv[p])), target=torch.from_numpy(np.asarray(self.data.targets[s, p])),
                    normal=torch.from_numpy(normals), surface=torch.from_numpy(surface),
                    pair_p=torch.from_numpy(pi), pair_q=torch.arange(len(base), len(p)),screen_uniform=torch.from_numpy(screen_uniform),
                    sampling_counts=dict(uniform_uv=counts[0],high_gradient=counts[1],global_hard=global_hard,tile_hard=tile_count,
                        uniform_screen=len(uniform_cam),camera_hard=camera_count-len(uniform_cam),extreme_camera=extreme_count,neighbors=len(partner)))

    def check(self, model, features, predict, device, limits, step):
        rows = []; was_training = model.training; model.eval()
        try:
            for s in self.states:
                checks = self.local[s]
                if not checks: raise ValueError(f'No local acceptance coverage for state {s}')
                ids = np.unique(np.concatenate([np.r_[p, q[q >= 0]] for _, p, q in checks]))
                coeff = np.concatenate([predict(model, self.data, features, s, ids[i:i+32768], device) for i in range(0, len(ids), 32768)])
                a = decode_raw(self.data.targets[s, ids], self.normals[ids]); b = decode_raw(coeff, self.normals[ids])
                tol = limits['absolute']+limits['relative']*np.maximum(abs(a@LUMA), limits['luminance_floor'])
                ratio = abs(a-b).max(-1)/tol
                # Mapped texels without unique geometric normals are still visible.
                # Check all frozen directions instead of dropping them from hard pools.
                unknown=~np.asarray(self.data.surface[s,ids],bool)
                if unknown.any():
                    worst=np.zeros(int(unknown.sum()))
                    for normal in self.data.meta['fixed_normals']:
                        ar=decode_raw(self.data.targets[s,ids[unknown]],normal);br=decode_raw(coeff[unknown],normal)
                        tolerance=limits['absolute']+limits['relative']*np.maximum(abs(ar@LUMA),limits['luminance_floor'])
                        worst=np.maximum(worst,abs(ar-br).max(-1)/tolerance)
                    ratio[unknown]=worst
                # Fixed audit candidates provide a reproducible, model-dependent hard pool.
                self.hard[s] = ids[np.argsort(ratio)[-min(8192, len(ids)):]]
                tiles = []; tile_hard=[]
                for ti, p, q in checks:
                    ix = np.searchsorted(ids, p); r = ratio[ix]
                    tile_hard.append(p[np.argmax(r)])
                    valid = q >= 0; gradbad = 0.
                    if valid.any():
                        ip = ix[valid]; iq = np.searchsorted(ids, q[valid])
                        gr = abs((b[ip]-b[iq])-(a[ip]-a[iq])).max(-1)/(tol[ip]+tol[iq])
                        gradbad = float((gr > 1).mean())
                    bad = float((r > 1).mean()); peak = float(r.max())
                    severity = max(bad/max(limits['bad_fraction'],1e-12), peak/max(limits['peak_ratio'],1e-12), gradbad/max(limits['gradient_bad_fraction'],1e-12))
                    tiles.append(dict(tile=ti, samples=len(p), bad_fraction=bad, peak_ratio=peak, gradient_bad_fraction=gradbad, severity=severity))
                rows.append(dict(state_index=s, passed=all(t['severity'] <= 1 for t in tiles), severity=max(t['severity'] for t in tiles),
                                 checked_tiles=len(tiles), failed_tiles=sum(t['severity'] > 1 for t in tiles), worst_tiles=sorted(tiles, key=lambda t:-t['severity'])[:20]))
                self.tile_hard[s]=np.array(tile_hard,np.int64)
        finally: model.train(was_training)
        self.hard_refreshes += 1
        result=dict(step=step, passed=all(r['passed'] for r in rows), severity=max(r['severity'] for r in rows), states=rows, hard_refreshes=self.hard_refreshes)
        write(self.output/'latest.json', result)
        return result
