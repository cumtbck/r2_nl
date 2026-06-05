"""Lightweight DM-style matching loss adapter.

This module provides a local implementation of the gradient-matching loss
originally found in DatasetCondensation so that `d2_nl` can use DM-style
matching without importing the external package.

Strategy:
- Compute a simple scalar objective from model outputs for real and synthetic
  batches (squared L2 norm of outputs).
- Backprop that scalar to obtain parameter gradients for the model; treat those
  parameter gradients as the gradient descriptors (gw_real, gw_syn).
- Compute DM-style distance between these gradient descriptors.

Notes:
- This adapter is a conservative, portable proxy. To precisely match original
  DM behaviour you may replace the scalar objectives with the original DM
  inner objectives (e.g. cross-entropy on labels) and/or extract features from
  a specific layer.
"""

from typing import Optional
import torch


def _distance_wb(gwr, gws):
    shape = gwr.shape
    if len(shape) == 4:  # conv, out*in*h*w
        gwr = gwr.reshape(shape[0], shape[1] * shape[2] * shape[3])
        gws = gws.reshape(shape[0], shape[1] * shape[2] * shape[3])
    elif len(shape) == 3:  # C*h*w
        gwr = gwr.reshape(shape[0], shape[1] * shape[2])
        gws = gws.reshape(shape[0], shape[1] * shape[2])
    elif len(shape) == 2:  # linear
        pass
    elif len(shape) == 1:
        gwr = gwr.reshape(1, shape[0])
        gws = gws.reshape(1, shape[0])
        return torch.tensor(0, dtype=torch.float, device=gwr.device)

    dis_weight = torch.sum(1 - torch.sum(gwr * gws, dim=-1) / (torch.norm(gwr, dim=-1) * torch.norm(gws, dim=-1) + 1e-6))
    return dis_weight


def _dm_match_loss(gw_syn, gw_real, args):
    device = getattr(args, 'device', torch.device('cpu'))
    dis = torch.tensor(0.0, device=device)

    dis_metric = getattr(args, 'dis_metric', 'ours')
    if dis_metric == 'ours':
        for ig in range(len(gw_real)):
            gwr = gw_real[ig]
            gws = gw_syn[ig]
            dis = dis + _distance_wb(gwr, gws)
    elif dis_metric == 'mse':
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape((-1)))
            gw_syn_vec.append(gw_syn[ig].reshape((-1)))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = torch.sum((gw_syn_vec - gw_real_vec) ** 2)
    elif dis_metric == 'cos':
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape((-1)))
            gw_syn_vec.append(gw_syn[ig].reshape((-1)))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = 1 - torch.sum(gw_real_vec * gw_syn_vec, dim=-1) / (torch.norm(gw_real_vec, dim=-1) * torch.norm(gw_syn_vec, dim=-1) + 1e-6)
    else:
        raise RuntimeError(f'unknown distance function: {dis_metric}')

    return dis


def _collect_param_grads(model, loss_scalar, retain_graph=False):
    # Deprecated: use _collect_param_grads_v2 instead
    model.zero_grad()
    loss_scalar.backward(retain_graph=retain_graph)
    grads = []
    for p in model.parameters():
        if p.grad is None:
            grads.append(torch.zeros_like(p).detach())
        else:
            grads.append(p.grad.detach().clone())
    model.zero_grad()
    return grads


def _select_params(model, scope: str = 'last', custom_keys: Optional[list] = None):
    named = list(model.named_parameters())
    if scope == 'all':
        return [p for n, p in named if p.requires_grad]
    if scope == 'last':
        # Pick last linear-like layer parameters (heuristic)
        for n, p in reversed(named):
            if any(k in n.lower() for k in ('fc', 'classifier', 'linear')):
                # collect this layer params and return
                base = n.rsplit('.', 1)[0]
                return [param for name, param in named if name.startswith(base) and param.requires_grad]
        # fallback: last two params
        params = [p for n, p in named if p.requires_grad]
        return params[-2:] if len(params) >= 2 else params
    if scope == 'custom' and custom_keys:
        return [p for n, p in named if any(k in n for k in custom_keys) and p.requires_grad]
    # default fallback
    return [p for n, p in named if p.requires_grad]


def _collect_param_grads_v2(params, loss_scalar, create_graph=False):
    # Use autograd.grad to avoid writing into p.grad and to control create_graph
    grads = torch.autograd.grad(loss_scalar, params, create_graph=create_graph, retain_graph=create_graph, allow_unused=True)
    # replace None with zeros
    grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]
    return grads


def _ensure_tensor_output(out, device):
    if torch.is_tensor(out):
        return out.to(device)
    try:
        return torch.as_tensor(out, device=device)
    except Exception:
        raise RuntimeError(f'Could not convert DM output of type {type(out)} to torch.Tensor')


def dm_match_adapter(img_real: torch.Tensor, img_syn: torch.Tensor, model, sampling_net, args_inner, class_id: Optional[int] = None):
    """Compute DM-style matching loss from model parameter gradients.

    Args:
        img_real, img_syn: tensors on the correct device
        model: feature extractor / network
        args_inner: args namespace (used for dis_metric and device)

    Returns:
        scalar torch.Tensor
    """
    device = img_real.device if torch.is_tensor(img_real) else torch.device('cpu')
    model = model.to(device)

    # optionally subsample inputs to save memory
    dm_subsample = getattr(args_inner, 'dm_subsample', None)
    if dm_subsample is not None and isinstance(dm_subsample, int) and dm_subsample > 0:
        img_real = img_real[:dm_subsample]
        img_syn = img_syn[:dm_subsample]

    # Forward pass
    out_real = model(img_real)
    out_syn = model(img_syn)

    # If model returns tuple/list (features, logits), pick the first tensor
    if isinstance(out_real, (tuple, list)):
        out_real = out_real[0]
    if isinstance(out_syn, (tuple, list)):
        out_syn = out_syn[0]

    # Simple scalar objectives: squared L2 norm of outputs
    loss_real = (out_real ** 2).sum()
    loss_syn = (out_syn ** 2).sum()

    # select params to compute grads on to reduce memory
    scope = getattr(args_inner, 'dm_param_scope', 'last')
    custom_keys = getattr(args_inner, 'dm_param_custom', None)
    params = _select_params(model, scope=scope, custom_keys=custom_keys)

    # compute grads for real (treated as constant): no create_graph
    gw_real = _collect_param_grads_v2(params, loss_real, create_graph=False)
    # detach real grads (they should not require grad)
    gw_real = [g.detach() for g in gw_real]

    # free intermediates to reduce peak memory
    try:
        del out_real, loss_real
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # compute grads for syn with create_graph=True so resulting DM loss is differentiable w.r.t img_syn
    gw_syn = _collect_param_grads_v2(params, loss_syn, create_graph=True)

    # compute DM-style distance (gw_syn may require grad)
    loss = _dm_match_loss(gw_syn, gw_real, args_inner)

    return loss

