"""Training-only screen coverage, linear-light objectives and constrained selection."""
import math
import numpy as np
import torch
from data import LUMA
from model import reconstruct


def view_roles(plan):
    roles = [v.get('role', 'train') for v in plan['views']]
    if any(r not in ('train', 'validation') for r in roles):
        raise ValueError('Camera role must be train or validation')
    names = [v['name'] for v in plan['views']]
    if len(set(names)) != len(names):
        raise ValueError('Camera names must be unique')
    return roles


def linear_screen_loss(pred, target, normals, uniform_mask, scale):
    """Only unbiased screen samples enter this mean; hard samples must not bias it.

    One frozen scalar for every state/channel preserves linear MAE ordering.
    Camera normals select irradiance direction; camera position is not an input.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Screen loss scale must be positive and finite')
    if not uniform_mask.any():
        raise ValueError('Linear screen loss requires uniform training-camera samples')
    n = normals[uniform_mask]
    n = n / torch.linalg.vector_norm(n, dim=-1, keepdim=True).clamp_min(1e-30)
    error = reconstruct(pred[uniform_mask], n) - reconstruct(target[uniform_mask], n)
    rgb = error.abs().mean() / scale
    luminance = (error @ error.new_tensor(LUMA)).abs().mean() / scale
    return rgb + .25 * luminance, rgb, luminance


def screen_loss_scale(gate, states):
    values = []
    for state in states:
        for view in gate.training_views:
            mask = gate.masks[state, view]
            if not mask.any():
                raise ValueError(f'Training camera {view} has no valid pixels in state {state}')
            values.append(float(np.abs(gate.refs[state, view][mask]).mean()))
    if not values:
        raise ValueError('Save at least one training camera for screen supervision')
    return max(float(np.mean(values)), .005)


def detail_domain(reference, mask):
    """Fixed reference top 10% luminance-gradient screen edges, not predicted edges."""
    ids = np.arange(mask.size).reshape(mask.shape)
    p, q = [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        ok = mask[a] & mask[b]
        p.append(ids[a][ok]); q.append(ids[b][ok])
    p, q = np.concatenate(p), np.concatenate(q)
    if not len(p):
        return p, q
    lum = reference.reshape(-1, 3).astype(np.float64) @ LUMA
    count = max(1, int(math.ceil(len(p) * .1)))
    chosen = np.argsort(np.abs(lum[p] - lum[q]), kind='stable')[-count:]
    return p[chosen], q[chosen]


def detail_metrics(reference, prediction, domain, limits):
    p, q = domain
    if not len(p):
        return dict(passed=False, pair_count=0, reason='No valid screen neighbors')
    a = reference.reshape(-1, 3).astype(np.float64)
    b = prediction.reshape(-1, 3).astype(np.float64)
    from visual_quality import tolerance
    tol = tolerance(a, limits)
    error = np.abs(a - b)
    grad = np.abs((a[p] - a[q]) - (b[p] - b[q]))
    ratio = np.r_[error[p].max(-1)/tol[p], error[q].max(-1)/tol[q]]
    grad_ratio = grad.max(-1)/np.maximum(tol[p], tol[q])
    bad = float((ratio > 1).mean()); peak = float(ratio.max())
    grad_bad = float((grad_ratio > 1).mean()); grad_peak = float(grad_ratio.max())
    passed = (bad <= limits['bad_fraction'] and peak <= limits['peak_ratio']
              and grad_bad <= limits['gradient_bad_fraction'] and grad_peak <= limits['peak_ratio'])
    return dict(passed=passed, pair_count=len(p), rgb_mae=float((error[p].mean()+error[q].mean())*.5),
                gradient_mae=float(grad.mean()), bad_fraction=bad, peak_ratio=peak,
                gradient_bad_fraction=grad_bad, gradient_peak_ratio=grad_peak)


def camera_selection(report, protocol):
    """Mean camera MAE ranks candidates only inside the same constraint tier."""
    primary = report['cohorts']['known_reconstruction' if protocol == 'reconstruction' else 'validation']
    checks = primary['checks']
    guard = report.get('reference_guard', {'passed': True})
    constraints = (guard['passed'] and report.get('local_detail', {'passed': True})['passed']
                   and all(q['passed'] for q in checks))
    ready = report.get('supervision_ready', True)
    accepted = primary['passed'] and constraints and ready
    mae = float(np.mean([q['whole']['rgb_mae'] for q in checks]))
    worst = max(q['whole']['rgb_mae'] for q in checks)
    return dict(policy='camera_mae_under_per_state_view_detail_constraints_v1',
                eligible=bool(constraints and ready), passed=bool(accepted),
                camera_mae=mae, worst_camera_mae=worst,
                rank=[0 if accepted else 1 if constraints and ready else 2,
                      mae, worst, primary['severity']],
                scope='All configured views; validation-role cameras never supply samples or hard mining. No unseen-state claim.')


def combine_guards(*guards):
    failures = [dict(f, source=i) for i, g in enumerate(guards) for f in g['failures']]
    return dict(passed=not failures, worst_ratio=max(g['worst_ratio'] for g in guards),
                failed_metrics=len(failures), failures=failures,
                policy='Every reference independently enforced; no averaging across references',
                references=list(guards))
