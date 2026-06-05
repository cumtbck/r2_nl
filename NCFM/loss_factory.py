"""
Loss function factory for dataset condensation.
Supports single and combined matching losses with configurable weights.
"""

import torch
import torch.nn.functional as F
from .NCFM import match_loss, mutil_layer_match_loss
from .m3d_loss import m3d_match_loss, M3DLoss
from .hyperloss import hyperbolic_match_loss


def parse_dis_metrics(args):
    """
    Parse dis_metrics from args.
    
    Args:
        args: Arguments object
        
    Returns:
        list: List of loss type strings
    """
    dis_metrics = getattr(args, 'dis_metrics', 'NCFM')
    
    if isinstance(dis_metrics, str):
        return [dis_metrics]
    elif isinstance(dis_metrics, list):
        return dis_metrics
    else:
        raise ValueError(f"dis_metrics must be str or list, got {type(dis_metrics)}")


def parse_loss_weights(args, num_losses):
    """
    Parse loss weights from args.
    
    Args:
        args: Arguments object
        num_losses: Number of losses
        
    Returns:
        list: List of weights (floats)
    """
    loss_weights = getattr(args, 'loss_weights', None)
    
    if loss_weights is None:
        # Uniform weights
        return [1.0 / num_losses] * num_losses
    elif isinstance(loss_weights, list):
        if len(loss_weights) != num_losses:
            raise ValueError(f"loss_weights length ({len(loss_weights)}) must match number of losses ({num_losses})")
        # Normalize weights
        total = sum(loss_weights)
        return [w / total for w in loss_weights]
    else:
        raise ValueError(f"loss_weights must be None or list, got {type(loss_weights)}")


def get_single_loss_fn(loss_type, args):
    """
    Get a single loss function by type.
    
    Args:
        loss_type: Type of loss ('NCFM', 'M3D')
        args: Arguments object
        bary_manager: Not used
        
    Returns:
        callable: Loss function
    """
    loss_type_upper = loss_type.upper()
    
    if loss_type_upper == 'NCFM':
        # Use depth-based selection as before
        if getattr(args, 'depth', 0) <= 5:
            return lambda img_r, img_s, model, snet, a: {
                'loss': match_loss(img_r, img_s, model, snet, a),
                'name': 'NCFM'
            }
        else:
            return lambda img_r, img_s, model, snet, a: {
                'loss': mutil_layer_match_loss(img_r, img_s, model, snet, a),
                'name': 'NCFM-MultiLayer'
            }
    
    elif loss_type_upper == 'M3D':
        # 预实例化 M3DLoss，通过闭包缓存，避免每次 iter 重复构造
        _criterion = M3DLoss(
            kernel_type=getattr(args, 'm3d_kernel_type', 'gaussian'),
            n_kernels=getattr(args, 'm3d_n_kernels', 5),
            mul_factor=getattr(args, 'm3d_mul_factor', 2.0),
            bandwidth=getattr(args, 'm3d_bandwidth', None),
            poly_degree=getattr(args, 'm3d_poly_degree', 2),
            poly_constant=getattr(args, 'm3d_poly_constant', 1.0),
        )
        return lambda img_r, img_s, model, snet, a: \
            m3d_match_loss(img_r, img_s, model, snet, a, criterion=_criterion)

    elif loss_type_upper == 'HYPERBOLIC':
        # Hyperbolic matching loss adapter
        return lambda img_r, img_s, model, snet, a, class_id=None: \
            hyperbolic_match_loss(img_r, img_s, model, a, num_classes=getattr(a, 'nclass', None), device=getattr(a, 'device', None))
    elif loss_type_upper == 'DM':
        # Adapter for DatasetCondensation's match_loss implementations
        def _dm_wrapper(img_r, img_s, model, snet, a, class_id=None):
            try:
                from .dm_adapter import dm_match_adapter
            except Exception as e:
                raise RuntimeError(f"Failed to import dm_adapter: {e}")
            out = dm_match_adapter(img_r, img_s, model, snet, a, class_id=class_id)
            # Some DM implementations might return dict-like or numpy; normalize to Tensor
            if isinstance(out, dict):
                out = out.get('loss', None)
            if not torch.is_tensor(out):
                out = torch.as_tensor(out, device=(img_r.device if torch.is_tensor(img_r) else None))
            return {'loss': out, 'name': 'DM'}
        return _dm_wrapper
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}. Only NCFM and M3D are supported.")


def get_combined_loss_fn(args):
    """
    Get combined loss function that supports multiple weighted losses.
    
    Args:
        args: Arguments object
        bary_manager: WassersteinLossManager instance
        
    Returns:
        callable: Combined loss function
    """
    loss_types = parse_dis_metrics(args)
    num_losses = len(loss_types)
    weights = parse_loss_weights(args, num_losses)
    
    # Get individual loss functions
    loss_fns = []
    for loss_type in loss_types:
        loss_fns.append(get_single_loss_fn(loss_type, args))
    
    # Initialize loss breakdown storage
    if not hasattr(args, '_loss_breakdown'):
        args._loss_breakdown = {}
    
    def combined_loss(img_real, img_syn, model, sampling_net, args_inner, class_id=None):
        """
        Combined loss function supporting multiple loss types.
        
        Args:
            img_real: Real images [B x C x H x W]
            img_syn: Synthetic images [B x C x H x W]
            model: Feature extractor model
            sampling_net: Sampling network (optional)
            args_inner: Arguments object
            class_id: Current class ID (optional, for class-aware losses)
            
        Returns:
            torch.Tensor: Combined weighted loss scalar
        """
        total_loss = 0.0
        loss_breakdown = {}
        
        for loss_fn, weight, loss_type in zip(loss_fns, weights, loss_types):
            # Call loss function with class_id if available
            # Most loss functions ignore class_id unless they're class-aware (e.g., Wasserstein)
            try:
                # Try calling with class_id parameter (for class-aware losses)
                result = loss_fn(img_real, img_syn, model, sampling_net, args_inner, class_id=class_id)
            except TypeError:
                # Fall back to without class_id for compatibility
                result = loss_fn(img_real, img_syn, model, sampling_net, args_inner)
            
            # Handle dict or scalar return
            if isinstance(result, dict):
                loss_val = result['loss']
                loss_name = result.get('name', loss_type)
                loss_meta = {k: v for k, v in result.items() if k not in ['loss', 'name']}
            else:
                loss_val = result
                loss_name = loss_type
                loss_meta = {}
            
            # Weight the loss
            weighted_loss = weight * loss_val
            total_loss = total_loss + weighted_loss
            
            # Store breakdown
            loss_breakdown[loss_name] = {
                'value': loss_val.item() if isinstance(loss_val, torch.Tensor) else loss_val,
                'weight': weight,
                'weighted_value': weighted_loss.item() if isinstance(weighted_loss, torch.Tensor) else weighted_loss,
                'meta': loss_meta
            }
        
        # Store in args for logging
        args_inner._loss_breakdown = loss_breakdown
        
        return total_loss
    
    return combined_loss


def get_loss_config_summary(args):
    """
    Generate a human-readable summary of loss configuration.
    
    Args:
        args: Arguments object
        
    Returns:
        str: Configuration summary
    """
    loss_types = parse_dis_metrics(args)
    num_losses = len(loss_types)
    weights = parse_loss_weights(args, num_losses)
    
    lines = []
    lines.append("=" * 80)
    lines.append("Matching Loss Configuration:")
    lines.append("=" * 80)
    
    if num_losses == 1:
        lines.append(f"  Single Loss: {loss_types[0]}")
    else:
        lines.append(f"  Combined Loss: {len(loss_types)} components")
        for loss_type, weight in zip(loss_types, weights):
            lines.append(f"    - {loss_type}: weight={weight:.3f}")
    
    # Add specific parameters for each loss type
    for loss_type in loss_types:
        loss_type_upper = loss_type.upper()
        
        if loss_type_upper == 'NCFM':
            lines.append(f"\n  NCFM Parameters:")
            lines.append(f"    - num_freqs: {getattr(args, 'num_freqs', 4096)}")
            lines.append(f"    - alpha_for_loss: {getattr(args, 'alpha_for_loss', 0.5)}")
            lines.append(f"    - beta_for_loss: {getattr(args, 'beta_for_loss', 0.5)}")
            if getattr(args, 'depth', 0) > 5:
                lines.append(f"    - mode: Multi-Layer")
                lines.append(f"    - layer_index: {getattr(args, 'layer_index', [0, 1, 2])}")
        
        elif loss_type_upper == 'M3D':
            lines.append(f"\n  M3D Parameters:")
            lines.append(f"    - kernel_type: {getattr(args, 'm3d_kernel_type', 'gaussian')}")
            lines.append(f"    - auto_scale: {getattr(args, 'm3d_auto_scale', True)}")
            
            kernel_type = getattr(args, 'm3d_kernel_type', 'gaussian')
            if kernel_type == 'gaussian':
                lines.append(f"    - n_kernels: {getattr(args, 'm3d_n_kernels', 5)}")
                lines.append(f"    - mul_factor: {getattr(args, 'm3d_mul_factor', 2.0)}")
                lines.append(f"    - bandwidth: {getattr(args, 'm3d_bandwidth', 'auto')}")
            elif kernel_type == 'polinominal':
                lines.append(f"    - poly_degree: {getattr(args, 'm3d_poly_degree', 2)}")
                lines.append(f"    - poly_constant: {getattr(args, 'm3d_poly_constant', 1.0)}")
            
            lines.append(f"    - normalize_features: {getattr(args, 'm3d_normalize_features', True)}")
        
        elif loss_type_upper == 'HYPERBOLIC':
            lines.append(f"\n  Hyperbolic Parameters:")
            lines.append(f"    - hyp_curvature: {getattr(args, 'hyp_curvature', 2.4)}")
            lines.append(f"    - hyp_scale: {getattr(args, 'hyp_scale', 100.0)}")
            lines.append(f"    - hyp_normalize_features: {getattr(args, 'hyp_normalize_features', False)}")
    
    lines.append("\n  Logging:")
    lines.append(f"    - log_loss_breakdown: {getattr(args, 'log_loss_breakdown', True)}")
    lines.append("=" * 80)
    
    return "\n".join(lines)


def format_loss_breakdown(args, total_loss):
    """
    Format loss breakdown for logging.
    
    Args:
        args: Arguments object containing _loss_breakdown
        total_loss: Total loss value
        
    Returns:
        str: Formatted breakdown string
    """
    if not hasattr(args, '_loss_breakdown') or not getattr(args, 'log_loss_breakdown', True):
        return f"{total_loss:.2f}"
    
    breakdown = args._loss_breakdown
    
    if len(breakdown) == 1:
        # Single loss, no need for breakdown
        return f"{total_loss:.2f}"
    
    # Multi-loss breakdown
    parts = []
    for loss_name, info in breakdown.items():
        meta_str = ""
        if info['meta']:
            meta_parts = [f"{k}={v}" for k, v in info['meta'].items()]
            meta_str = f"-{','.join(meta_parts)}"
        
        parts.append(f"{loss_name}{meta_str}(w={info['weight']:.2f}):{info['weighted_value']:.2f}")
    
    return f"{total_loss:.2f} [{', '.join(parts)}]"
