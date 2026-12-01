"""Differentiable excess penalties with the unchanged image-acceptance units."""
import torch
from torch.nn import functional as F
from model import reconstruct


def acceptance_ratio(prediction,reference,limits):
    # Targets are fixed labels, never a learnable way to enlarge the tolerance.
    reference=reference.detach()
    luma=(reference*reference.new_tensor([.3,.59,.11])).sum(-1).abs()
    allowed=limits['absolute']+limits['relative']*luma.clamp_min(limits['luminance_floor'])
    return (prediction-reference).abs().amax(-1)/allowed


def excess_loss(prediction,reference,config):
    ratio=acceptance_ratio(prediction,reference,config['limits'])
    excess=(ratio-config['margin']).clamp_min(0)
    # Linear tail keeps a few extreme pixels from dominating the bad-pixel rate.
    return F.smooth_l1_loss(excess,torch.zeros_like(excess),beta=config['beta'])


def acceptance_surface_loss(pred,target,normal,surface,config):
    if not surface.any():return pred.sum()*0
    n=F.normalize(normal[surface],dim=-1,eps=1e-30)
    return excess_loss(reconstruct(pred[surface],n),reconstruct(target[surface],n),config)


def acceptance_change_loss(pred_a,pred_b,target_a,target_b,normal,surface,config):
    if not surface.any():return (pred_a.sum()+pred_b.sum())*0
    n=F.normalize(normal[surface],dim=-1,eps=1e-30)
    prediction=reconstruct(pred_b[surface],n)-reconstruct(pred_a[surface],n)
    reference=reconstruct(target_b[surface],n)-reconstruct(target_a[surface],n)
    return excess_loss(prediction,reference,config)
