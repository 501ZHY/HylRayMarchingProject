"""Geometry and actual-light conditions for shared surface/space decoding.

Derived files never modify frozen captures. Coordinates are not lighting labels.
The original six-coefficient convention is preserved; no implicit E/pi conversion.
"""
from pathlib import Path
import numpy as np
from data import read, write, md5, check, raw_mapping
from runtime import progress

KINDS = ('Directional', 'Point', 'Spot', 'Rect', 'Sky')
TOKEN_NAMES = [*('kind_' + k for k in KINDS), 'position_x', 'position_y', 'position_z',
               'direction_x', 'direction_y', 'direction_z', 'log_intensity', 'indirect_scale',
               'linear_r', 'linear_g', 'linear_b', 'temperature', 'use_temperature', 'enabled']
PHYSICAL_TOKEN_NAMES = TOKEN_NAMES + ['native_indirect_r','native_indirect_g','native_indirect_b']
QUANTITY = 'UE_prequantization_coefficients_NOT_E_over_pi'


def coordinate_frame(pos, known):
    """Set a useful scene scale without letting a distant sky mesh collapse it.

    This is a normalization frame, not a truncation/coverage box. The model uses
    asinh coordinates and smooth contraction so every original point is retained.
    """
    indices=np.flatnonzero(known)
    if not len(indices):raise ValueError('No reliable surface geometry for coordinate normalization')
    indices=indices[np.linspace(0,len(indices)-1,min(len(indices),500000),dtype=int)]
    low,high=np.quantile(pos[indices],[.01,.99],axis=0)
    return (low+high)/2,np.maximum((high-low)/2,1.)


def positions(triangles, w, h, pad):
    """Rasterize the same lightmap UV centers as the frozen normal reference.

    Lightmass dilates some valid coefficients beyond triangle interiors. Those
    points receive nearest geometric coordinates for replay, never a space label.
    """
    out = np.zeros((h, w, 3), np.float32)
    hit = np.zeros((h, w), np.uint8)
    for tri in triangles.astype(np.float64):
        p = tri[:, 12:14] * [w - 2*pad, h - 2*pad] + pad - .5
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
        a = 1-b-c
        inside = np.minimum(np.minimum(a, b), c) >= -1e-8
        x, y = xx[inside], yy[inside]
        if not len(x):
            continue
        val = a[inside, None]*tri[0, :3]+b[inside, None]*tri[1, :3]+c[inside, None]*tri[2, :3]
        good = hit[y, x] == 0
        out[y[good], x[good]] = val[good]
        hit[y, x] = np.where(good, 1, 2)
    known = hit == 1
    if not known.any():
        # Keep replay possible for tiny/degenerate mappings but do not supervise
        # space there. The report makes this fallback explicit.
        if not len(triangles):
            raise ValueError('Mapping has no geometry')
        out[:] = triangles[:, :, :3].reshape(-1, 3).mean(0)
    elif not known.all():
        # Jump flooding fills only non-reference texels, with no scipy/runtime
        # dependency. Coverage remains false for every filled point.
        yy, xx = np.mgrid[:h, :w]
        iy = np.where(known, yy, -1); ix = np.where(known, xx, -1)
        distance = np.where(known, 0., np.inf)
        steps = [2**i for i in range(int(np.ceil(np.log2(max(w,h)))), -1, -1)]+[1,1]
        for step in steps:
            for dy in (-step, 0, step):
                for dx in (-step, 0, step):
                    if not dx and not dy:continue
                    sy=np.clip(yy+dy,0,h-1);sx=np.clip(xx+dx,0,w-1)
                    cy,cx=iy[sy,sx],ix[sy,sx]
                    d=(cy-yy)**2+(cx-xx)**2;take=(cy>=0)&(d<distance)
                    iy[take]=cy[take];ix[take]=cx[take];distance[take]=d[take]
        if (iy<0).any():raise ValueError('Failed to extend geometric coordinates')
        out[~known] = out[iy[~known], ix[~known]]
    return out, known


def light_tokens(state, ids, center, extent):
    lights = {x['lightId']: x for x in state['lighting_state']['lights']}
    if set(lights) != set(ids):
        raise ValueError('Bound light IDs changed; prepare a compatible dataset')
    result = []
    for ident in ids:
        x = lights[ident]; common = x['common']; kind = x['kind']
        if kind not in KINDS:
            raise ValueError('Unsupported light kind: ' + kind)
        q = x['worldTransform']['rotation']; qx, qy, qz, qw = [q[k] for k in 'xyzw']
        direction = [1-2*(qy*qy+qz*qz), 2*(qx*qy+qw*qz), 2*(qx*qz-qw*qy)]
        p = np.array([x['worldTransform']['translation'][k] for k in 'xyz'])
        p = (p-center)/extent if kind not in ('Directional', 'Sky') else np.zeros(3)
        color = np.array([common['lightColor'][k] for k in 'rgb'])/255.
        color = np.where(color <= .04045, color/12.92, ((color+.055)/1.055)**2.4)
        use_temperature = bool(x['light']['bUseTemperature']) and kind != 'Sky'
        v = [*[float(kind == k) for k in KINDS], *p, *direction,
             (np.log1p(common['intensity']) if common['intensity']>=0 else -np.log1p(-common['intensity'])), common['indirectLightingIntensity'], *color,
             x['light']['temperature']/10000 if use_temperature else 0.,
             float(use_temperature), float(common['bAffectsWorld'])]
        result.append(v)
    result = np.asarray(result, np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite actual light parameters')
    return result


def prepare_shared(data, output, native_input_file=None):
    output = Path(output)
    if (output/'shared.json').exists():
        existing=SharedInputs(data, output)
        if bool(native_input_file)!=(len(existing.meta['token_names'])==22):raise ValueError('Shared input profile changed; use a new shared-input directory')
        if native_input_file and md5(native_input_file)!=existing.meta.get('native_input_md5'):raise ValueError('Native input snapshot changed')
        return output
    output.mkdir(parents=True, exist_ok=True)
    n = data.meta['total_pixels']
    pos = np.lib.format.open_memmap(output/'positions.npy', mode='w+', dtype='float32', shape=(n, 3))
    known = np.lib.format.open_memmap(output/'position_valid.npy', mode='w+', dtype='bool', shape=(n,))
    first = data.meta['states'][0]; root = Path(first['capture_directory'])
    rows = {r['stable_key']: r for r in read(root/'correspondence.json')['mappings']}
    for m in data.meta['mappings']:
        progress(m['index'], len(data.meta['mappings']), 'Shared input: world coordinates for mapping '+str(m['index']))
        _, _, _, tri, _, meta = raw_mapping(root, rows[m['key']])
        if meta['geometry_md5'] != m['geometry_md5']:
            raise ValueError('Geometry no longer matches prepared data')
        p, mask = positions(tri, m['width'], m['height'], m['pad'])
        sl = slice(m['offset'], m['offset']+m['size'])
        pos[sl] = p.reshape(-1, 3); known[sl] = mask.ravel()
    pos.flush(); known.flush()
    low, high = pos.min(0).astype(float), pos.max(0).astype(float)
    center,extent=coordinate_frame(pos,known)
    tokens = []; provenance = []
    native_rows=None
    if native_input_file:
        native=read(native_input_file)
        if native.get('status')!='complete' or native.get('schema_version')!=1 or native.get('batch_md5')!=data.meta['batch_md5']:raise ValueError('Native light export belongs to another/incomplete batch')
        native_rows={s['state_id']:s for s in native['states']}
        if len(native_rows)!=len(data.meta['states']):raise ValueError('Native state coverage mismatch')
    for record in data.meta['states']:
        path = Path(record['capture_directory'])/'state.json'
        state = read(path)
        report = read(Path(record['baseline_directory'])/'report/report.json')
        check(path, report['state_md5'])
        token=light_tokens(state, data.meta['light_ids'], center, extent)
        if native_rows is not None:
            n=native_rows[record['state_id']]
            if n['state_md5']!=md5(path) or n['capture_id']!=record['capture_id']:raise ValueError('Native features do not match the frozen capture')
            by_id={l['light_id']:l for l in n['features']['lights']}
            if set(by_id)!=set(data.meta['light_ids']):raise ValueError('Native light bindings changed')
            emission=np.asarray([by_id[i]['indirect_emission_rgb'] for i in data.meta['light_ids']],np.float32)
            if emission.shape!=(len(token),3) or not np.isfinite(emission).all() or (emission<0).any():raise ValueError('Invalid native emitted RGB')
            token=np.concatenate((token,emission),axis=1)
        tokens.append(token)
        provenance.append(dict(state_id=record['state_id'], capture_id=record['capture_id'], state_md5=md5(path)))
    np.save(output/'lights.npy', np.stack(tokens), allow_pickle=False)
    manifest = dict(schema_version=2, status='complete', prepared_md5=md5(data.path/'prepared.json'),
                    quantity=QUANTITY, center=center.tolist(), extent=extent.tolist(), token_names=TOKEN_NAMES,
                    world_bounds=[low.tolist(),high.tolist()],coordinate_encoding='asinh_contract_v1',
                    normalization_policy='1/99-percentile known-geometry frame; asinh plus smooth contraction, no dropped exterior labels',
                    light_ids=data.meta['light_ids'], states=provenance,
                    arrays={p.name: md5(p) for p in output.glob('*.npy')},
                    geometry_texels=int(known.sum()), total_texels=n,
                    coordinate_fallback='Nearest geometric texel for dilated coefficients; never a free-space reference',
                    capabilities=dict(surface_actual_lighting=True, space_reference=False, geometry_change_reference=False,
                                      rsm_observations=False, runtime_inference=False))
    if native_input_file:
        import shutil
        shutil.copyfile(native_input_file,output/'native_inputs.json')
        manifest.update(schema_version=3,token_names=PHYSICAL_TOKEN_NAMES,native_input_md5=md5(output/'native_inputs.json'),
            input_profile='native_emission_and_relative_geometry_v1')
        manifest['arrays']['native_inputs.json']=manifest['native_input_md5']
    write(output/'shared.json', manifest)
    return output


class SharedInputs:
    def __init__(self, data, path):
        self.path = Path(path); self.meta = read(self.path/'shared.json')
        if self.meta.get('status') != 'complete' or self.meta.get('schema_version') not in (2,3):
            raise ValueError('Incomplete or old shared input dataset; regenerate shared inputs in a new workspace')
        if self.meta['schema_version']==3:check(self.path/'native_inputs.json',self.meta['native_input_md5'])
        if self.meta['prepared_md5'] != md5(data.path/'prepared.json') or self.meta['quantity'] != QUANTITY:
            raise ValueError('Shared inputs belong to another dataset or quantity')
        expected_names=PHYSICAL_TOKEN_NAMES if self.meta['schema_version']==3 else TOKEN_NAMES
        if self.meta['token_names'] != expected_names or self.meta['light_ids'] != data.meta['light_ids']:
            raise ValueError('Shared light schema mismatch')
        for file, digest in self.meta['arrays'].items():
            check(self.path/file, digest)
        for name in ('positions', 'position_valid', 'lights'):
            setattr(self, name, np.load(self.path/(name+'.npy'), mmap_mode='r'))
        if self.positions.shape != (data.meta['total_pixels'], 3) or self.lights.shape != (len(data.meta['states']), len(self.meta['light_ids']), len(expected_names)):
            raise ValueError('Shared input shape mismatch')

    def conditions(self, train_states, saved=None):
        # Preserve emitter geometry/types. Normalize each varying emission channel
        # using training states only, so a lamp's small variation is not drowned
        # by its large DC intensity or by unrelated brighter lights. This remains
        # a fixed-bound-light experiment; new emitters need their own calibration.
        raw = np.asarray(self.lights)
        names=PHYSICAL_TOKEN_NAMES if raw.shape[-1]==22 else TOKEN_NAMES
        if saved is None:
            scale = np.ones(raw.shape[1:], np.float32);mean=np.zeros_like(scale)
            for col in (11, 12, 16):
                scale[:,col] = max(float(np.max(abs(raw[train_states, :, col]))), 1.)
            for col in range(19,len(names)):scale[:,col]=np.maximum(np.max(abs(raw[train_states,:,col]),axis=0),1.)
            training=raw[train_states];std=training.std(0);average=training.mean(0)
            for col in (11,12,13,14,15,16)+tuple(range(19,len(names))):
                active=std[:,col]>1e-4
                scale[active,col]=std[active,col];mean[active,col]=average[active,col]
            saved = dict(scale=scale.tolist(),mean=mean.tolist(),normalization_states=list(train_states),token_names=names,
                         policy='Training-only per-bound-light emission standardization; fixed channels preserve original meaning')
        if saved['token_names'] != names:
            raise ValueError('Condition normalization schema mismatch')
        return ((raw-np.asarray(saved.get('mean',0.),np.float32))/np.asarray(saved['scale'], np.float32)).reshape(len(raw), -1), saved


def readiness(data, shared, output):
    raw = np.asarray(shared.lights); train = raw[data.train]
    lo, hi = train.min(0), train.max(0)
    outside = []
    for si in data.validation:
        over = (raw[si] < lo-1e-6) | (raw[si] > hi+1e-6)
        outside.append(dict(state_id=data.meta['states'][si]['state_id'], parameters_outside_training_range=int(over.sum())))
    varying = int((np.ptp(train, axis=0) > 1e-6).sum())
    coverage = []
    for li, ident in enumerate(shared.meta['light_ids']):
        t=train[:,li]; intensity=np.expm1(t[:,11])
        coverage.append(dict(light_id=ident, kind=KINDS[int(t[0,:5].argmax())],
            intensity_min=float(intensity.min()), intensity_max=float(intensity.max()),
            has_off_sample=bool(((intensity<1e-8)|(t[:,18]<.5)).any()),
            rgb_varies=bool((np.ptp(t[:,13:16],axis=0)>1e-6).any()),
            temperature_varies=bool(np.ptp(t[:,16])>1e-6),
            varying_parameters=[shared.meta['token_names'][i] for i in np.flatnonzero(np.ptp(t,axis=0)>1e-6)]))
    report = dict(status='ready_surface', architecture='shared_light_v1',
                  training_states=len(data.train), validation_states=len(data.validation), lights=raw.shape[1],
                  varying_parameters=varying, validation_range=outside, capabilities=shared.meta['capabilities'],
                  quantity=QUANTITY, conditions='Actual light parameters; archive index is not a network input',
                  light_coverage=coverage,
                  domain='Captured bound light set and fixed emitter profiles; new emitters, IES, cone/shape changes and transport edits are not certified',
                  coverage_note='Coordinate-wise validation ranges do not prove joint interpolation coverage. Missing off/RGB examples are not silently synthesized.',
                  editor_requirements=[
                      '固定几何/材质/UV，绑定全部参与变化的灯，并在采集前保存训练/验证划分。',
                      '在预测与回放页保存至少一个训练相机，建议另存留出验证相机及细节 ROI/接缝剖面。',
                      '当前表面档案不能认证自由空间受光；空间参考必须额外采集。',
                      'RSM 和建造修正需要同状态观测/几何配对；不得以旧表面目标冒充。'])
    write(output, report)
    return report
