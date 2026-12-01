"""Actual-light-conditioned shared world decoder with a static UV detail head.

The light set is encoded once per condition and reused by both query paths.
Output is the existing UE six-coefficient convention, NOT physical E/pi. The
nonlinear coefficient decoder does not claim exact physical light superposition.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ndgi import FeatureField
from model import reconstruct


def mlp(a, width, b):
    return nn.Sequential(nn.Linear(a, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, b))


class SharedLightModel(nn.Module):
    def __init__(self, layout, center, extent, token_dim=19, width=64, plane_size=48, channels=8, uv_channels=8,coordinate_encoding='linear_v0', relative_geometry=False,shared_trunk=False):
        super().__init__()
        self.layout = layout; self.token_dim = token_dim; self.width = width
        if coordinate_encoding not in ('linear_v0','asinh_contract_v1'):raise ValueError('Unknown world-coordinate encoding')
        self.coordinate_encoding=coordinate_encoding
        self.register_buffer('center', torch.tensor(center, dtype=torch.float32))
        self.register_buffer('extent', torch.tensor(extent, dtype=torch.float32))
        self.register_buffer('mapping_layout', torch.tensor(layout['maps'], dtype=torch.long), persistent=False)
        self.register_buffer('tile_extents', torch.tensor([[t['width'], t['height']] for t in layout['tiles']], dtype=torch.float32), persistent=False)
        self.register_buffer('query_positions', None, persistent=False)
        self.register_buffer('query_valid', None, persistent=False)
        self.planes = nn.Parameter(torch.randn(3, channels, plane_size, plane_size)*.02)
        self.surface_field = FeatureField(layout['shapes']['uv'], uv_channels, block=False)
        self.light_encoder = mlp(token_dim, width, width)
        self.key = nn.Linear(width, width, bias=False)
        spatial_dim = 3 + 3*channels + 18
        self.query = nn.Linear(spatial_dim, width, bias=False)
        if width < 1 or uv_channels < 1: raise ValueError('Invalid model capacity')
        self.world_decoder = mlp(spatial_dim+2*width, width, 6)
        self.surface_decoder = mlp(spatial_dim+2*width+uv_channels, width, 6)
        nn.init.zeros_(self.world_decoder[-1].weight); nn.init.zeros_(self.world_decoder[-1].bias)
        nn.init.zeros_(self.surface_decoder[-1].weight); nn.init.zeros_(self.surface_decoder[-1].bias)
        self.register_buffer('mean', torch.zeros(6)); self.register_buffer('scale', torch.ones(6))
        self.shared_trunk=shared_trunk
        if shared_trunk:
            self.trunk=nn.Sequential(nn.Linear(spatial_dim+2*width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
            self.world_decoder=nn.Linear(width,6)
            self.surface_decoder=nn.Sequential(nn.Linear(width+uv_channels,width),nn.SiLU(),nn.Linear(width,6))
            nn.init.zeros_(self.world_decoder.weight);nn.init.zeros_(self.world_decoder.bias)
            nn.init.zeros_(self.surface_decoder[-1].weight);nn.init.zeros_(self.surface_decoder[-1].bias)
        self.relative_geometry=relative_geometry
        if relative_geometry:
            # Geometry is derived for each receiver/emitter pair before pooling.
            # It is a learned hint, never a visibility gate or inverse-square GI.
            self.relative_encoder=mlp(10,16,width+1)
        self.phase = 'joint_shared_lighting'
        self.last_space_coefficients = None

    def attach_geometry(self, positions, valid=None):
        device = self.center.device
        self.query_positions = torch.as_tensor(np.asarray(positions).copy(), dtype=torch.float32, device=device)
        self.query_valid = torch.as_tensor(np.asarray(valid).copy(), dtype=torch.bool, device=device) if valid is not None else torch.ones(len(positions), dtype=torch.bool, device=device)

    def encode_lights(self, tokens):
        """Accept [N_lights, token_dim]; no learned IDs, ordering or state index."""
        if tokens.ndim != 2 or tokens.shape[-1] != self.token_dim or not len(tokens):
            raise ValueError('Expected a nonempty light set with the saved token schema')
        z = self.light_encoder(tokens)
        # Unnormalized sum retains information about light-set size, unlike a
        # normalized attention average alone. Both are learned features, not GI.
        return dict(value=z, key=self.key(z), total=z.sum(0), tokens=tokens)

    def spatial(self, positions):
        p = (positions-self.center)/self.extent
        p=torch.asinh(p) if self.coordinate_encoding=='asinh_contract_v1' else p
        grid_position=p/(1+p.abs()) if self.coordinate_encoding=='asinh_contract_v1' else p
        # Smooth contraction retains exterior coordinates; it does not certify
        # free-space predictions or replace large-world regional partitioning.
        pairs = ((0, 1), (0, 2), (1, 2))
        values = [p]
        for i, pair in enumerate(pairs):
            grid = grid_position[:, pair].reshape(1, 1, -1, 2)
            values.append(F.grid_sample(self.planes[i:i+1], grid, mode='bilinear', padding_mode='border', align_corners=True)[0, :, 0].T)
        for frequency in (1., 2., 4.):
            values.extend([(p*math.pi*frequency).sin(), (p*math.pi*frequency).cos()])
        return torch.cat(values, -1)

    def relative_features(self, positions, tokens):
        # Geometry columns are never condition-normalized. Distances are computed
        # in world coordinates (cm), then made dimensionless by one scene scale.
        local=tokens[:,1:4].sum(-1).clamp(0,1);sun=tokens[:,0].clamp(0,1)
        delta=(tokens[None,:,5:8]*self.extent+self.center-positions[:,None,:])*local[None,:,None]
        scale=self.extent.mean().clamp_min(1e-6)
        distance=torch.linalg.vector_norm(delta,dim=-1)
        direction=delta/distance[...,None].clamp_min(1e-6)
        emission=F.normalize(tokens[:,8:11],dim=-1,eps=1e-6)
        direction=direction-sun[None,:,None]*emission[None]
        facing=(-direction*emission[None]).sum(-1)*local[None]
        shape=distance.shape
        return torch.cat((torch.asinh(delta/scale),torch.log1p(distance/scale)[...,None],direction,facing[...,None],
            local.expand(shape)[...,None],sun.expand(shape)[...,None]),-1)

    def gather(self, positions, encoded):
        spatial = self.spatial(positions)
        logits=self.query(spatial) @ encoded['key'].T / math.sqrt(self.width)
        if self.relative_geometry:
            relation=self.relative_encoder(self.relative_features(positions,encoded['tokens']))
            weights=(logits+relation[...,-1]).softmax(-1)
            light=(weights[...,None]*encoded['value'][None]*(1+relation[...,:self.width].tanh())).sum(1)
        else:
            weights=logits.softmax(-1)
            light=weights @ encoded['value']
        return torch.cat((spatial, light, encoded['total'].expand(len(positions), -1)), -1)

    def space_coefficients(self, positions, encoded):
        h=self.gather(positions,encoded)
        if self.shared_trunk:h=self.trunk(h)
        return self.mean+self.world_decoder(h)*self.scale

    def query_space(self, positions, normals, encoded):
        """Numerical query API; coverage must be certified separately by space labels."""
        if positions.shape != normals.shape or positions.shape[-1] != 3:
            raise ValueError('Position and normal arrays must be Nx3')
        length = torch.linalg.vector_norm(normals, dim=-1, keepdim=True)
        if torch.any(length <= 1e-8):
            raise ValueError('Space queries require nonzero normals')
        c = self.space_coefficients(positions, encoded)
        return reconstruct(c, normals/length)

    def surface_coefficients(self, pixel, encoded):
        if self.query_positions is None:
            raise ValueError('Attach prepared surface geometry before surface decoding')
        # Pixel addresses are stable spatial addresses, never lighting-state IDs.
        return self._surface(pixel, encoded)

    def _surface(self, pixel, encoded, mapping=None):
        if mapping is None:
            offsets = self.mapping_layout[:, 0].contiguous()
            mapping = torch.searchsorted(offsets, pixel, right=True)-1
        info = self.mapping_layout[mapping]; local = pixel-info[:, 0]
        x, y = local % info[:, 1], local // info[:, 1]; size = self.layout['tile_size']
        tile = info[:, 2]+(y//size)*info[:, 3]+x//size
        uv = torch.stack((x % size+.5, y % size+.5), -1)/self.tile_extents[tile]
        detail = self.surface_field.sample(tile, torch.cat((uv, torch.zeros_like(uv[:, :1])), -1))
        gathered = self.gather(self.query_positions[pixel], encoded)
        if self.shared_trunk:
            h=self.trunk(gathered)
            self.last_space_coefficients=self.mean+self.world_decoder(h)*self.scale if self.training else None
            return self.mean+self.surface_decoder(torch.cat((h,detail),-1))*self.scale
        base = self.mean+self.world_decoder(gathered)*self.scale
        self.last_space_coefficients = base
        # Signed coefficient correction; reconstruct() is applied only afterwards.
        return base+self.surface_decoder(torch.cat((gathered, detail), -1))*self.scale

    def forward(self, mapping, uv, lighting, pixel):
        if lighting.ndim != 2 or lighting.shape[1] % self.token_dim:
            raise ValueError('Invalid shared-light condition layout')
        # Training/evaluation batches contain one condition. The caller expands a
        # single row without allocating per-texel copies. Mixed states must use
        # separate encode_lights() calls rather than silently ignoring rows.
        if lighting.shape[0] > 1 and lighting.stride(0) != 0:
            if not torch.equal(lighting, lighting[:1].expand_as(lighting)):
                raise ValueError('Shared-light forward requires one condition per batch')
        encoded = self.encode_lights(lighting[0].reshape(-1, self.token_dim))
        return self._surface(pixel, encoded, mapping)

    def exported(self, config):
        return dict(format='shared_light_v1', model_config=config, state_dict=self.state_dict(),
                    quantity='UE_prequantization_coefficients_NOT_E_over_pi',
                    geometry_attachment='Surface positions supplied by cache/geometry; not model weights',
                    space_certified=False, geometry_changes_certified=False)
