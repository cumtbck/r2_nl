"""
Hyperbolic Matching Loss using Lorentz Manifold Geometry
Based on IDM (Information Distribution Matching) approach

This module implements matching loss computation in hyperbolic space using
differential geometry on the Lorentz manifold. Features are mapped to hyperbolic
space where centroids are computed, and geodesic distances measure distribution
differences.

Reference: ref/IDM_cifar10.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

# Lazy import for geoopt to avoid hard dependency
_geoopt_available = None
_Lorentz = None


def check_geoopt_available():
    """Check if geoopt library is available"""
    global _geoopt_available, _Lorentz
    
    if _geoopt_available is None:
        try:
            from geoopt.manifolds.lorentz import Lorentz
            _Lorentz = Lorentz
            _geoopt_available = True
        except ImportError:
            _geoopt_available = False
    
    return _geoopt_available


def lorentz_inner(x, y, keepdim=False):
    """
    Compute Lorentz inner product (Minkowski metric).
    Assumes time component is at index 0.
    <x, y> = -x0*y0 + x1*y1 + ... + xd*yd
    """
    xy = x * y
    res = -xy[..., 0:1] + xy[..., 1:].sum(dim=-1, keepdim=True)
    if not keepdim:
        res = res.squeeze(-1)
    return res


def hyperbolic_centroid(k0: float, x: torch.Tensor, w: Optional[torch.Tensor] = None, 
                        eps: float = 1e-8) -> torch.Tensor:
    """
    Compute centroid (mean) in hyperbolic space using the Lorentz manifold.
    
    This function computes the Fréchet mean on the Lorentz manifold, which is
    the point that minimizes the sum of squared geodesic distances to all points.
    
    Args:
        k0: Curvature parameter of the Lorentz manifold (typically 2.4)
        x: Points in hyperbolic space, shape (N, D) where D includes time dimension
        w: Optional weights for weighted centroid, shape (N,). If None, uniform weights used.
        eps: Small constant for numerical stability
        
    Returns:
        Centroid point in hyperbolic space, shape (D,)
    """
    if not check_geoopt_available():
        raise ImportError(
            "geoopt library is required for hyperbolic loss. "
            "Install with: pip install geoopt>=0.5.0"
        )
    
    # man = _Lorentz(k=k0) # Not strictly needed for this closed form but good for consistency check if needed
    
    if w is not None:
        avg = w.matmul(x)
    else:
        avg = x.mean(dim=-2)

    # Use Lorentz inner product for denominator calculation
    # denom = sqrt(-<avg, avg>_L)
    denom = (-lorentz_inner(avg, avg, keepdim=True))
    denom = denom.abs().clamp_min(eps).sqrt()
    
    # centroid = sqrt(k0) * avg / denom
    centroid = torch.sqrt(torch.tensor(k0, device=x.device, dtype=x.dtype)) * avg / denom
    
    return centroid


def get_origin(x: torch.Tensor, k0: float) -> torch.Tensor:
    """
    Constructs the origin of the Lorentz manifold (sqrt(k0), 0, ..., 0)
    Shape matches x, used for distance calculation
    """
    origin = torch.zeros_like(x)
    origin[..., 0] = torch.sqrt(torch.tensor(k0, device=x.device, dtype=x.dtype))
    return origin


def calculate_radial_weights(x: torch.Tensor, k0: float, manifold: Any, eps: float = 1e-8) -> torch.Tensor:
    """
    Implements formula (17): w(r) = (sqrt(K)*d) / sinh(sqrt(K)*d)
    
    Args:
        x: Points in hyperbolic space [N, D]
        k0: Curvature
        manifold: Lorentz manifold instance
        eps: Small constant
        
    Returns:
        weights: [1, N] normalized weights ready for matmul with x
    """
    # 1. Get origin
    origin = get_origin(x, k0)
    
    # 2. Calculate hyperbolic distance d
    # x: [N, D], origin: [N, D] -> d: [N, 1]
    d = manifold.dist(origin, x, keepdim=True)
    
    # 3. Calculate weights
    sqrt_k = torch.sqrt(torch.tensor(k0, device=x.device, dtype=x.dtype))
    arg = sqrt_k * d
    
    # Handle numerical stability
    denom = torch.sinh(arg)
    mask = denom.abs() < eps
    weights = arg / (denom + eps)
    weights[mask] = 1.0
    
    # Normalize weights to sum to 1
    weights = weights / weights.sum()
    
    # Transpose to [1, N] for matmul with [N, D]
    return weights.t()


class HyperbolicMatchingLoss(nn.Module):
    """
    Hyperbolic Matching Loss using Lorentz Manifold.
    
    This loss function:
    1. Extracts features from real and synthetic images using a model
    2. Maps features to hyperbolic space (Lorentz manifold with curvature k0)
    3. Computes centroids of real and synthetic distributions in hyperbolic space
    4. Measures geodesic distance between centroids as the matching loss
    
    Args:
        curvature: Curvature parameter k0 for Lorentz manifold (default: 2.4)
        scale: Scaling factor applied to final loss (default: 100.0)
        normalize_features: Whether to normalize features before mapping (default: False)
    """
    
    def __init__(self, curvature: float = 2.4, scale: float = 100.0, 
                 normalize_features: bool = False):
        super(HyperbolicMatchingLoss, self).__init__()
        
        if not check_geoopt_available():
            raise ImportError(
                "geoopt library is required for hyperbolic loss. "
                "Install with: pip install geoopt>=0.5.0"
            )
        
        self.curvature = curvature
        self.scale = scale
        self.normalize_features = normalize_features
        self.manifold = _Lorentz(k=curvature)
        
    def forward(self, features_real: torch.Tensor, features_syn: torch.Tensor) -> torch.Tensor:
        """
        Compute hyperbolic matching loss between real and synthetic features.
        
        Args:
            features_real: Real image features, shape (N_real, D)
            features_syn: Synthetic image features, shape (N_syn, D)
            
        Returns:
            Geodesic distance between centroids scaled by self.scale
        """
        # Normalize features if requested
        if self.normalize_features:
            features_real = F.normalize(features_real, p=2, dim=1)
            features_syn = F.normalize(features_syn, p=2, dim=1)
        
        # Convert to double precision for numerical stability
        features_real = features_real.double()
        features_syn = features_syn.double()
        
        # Map features to hyperbolic space by adding time dimension
        # Pad with zeros on the left (time dimension for Lorentz model)
        x = F.pad(features_real, pad=(1, 0))  # Shape: (N_real, D+1)
        y = F.pad(features_syn, pad=(1, 0))   # Shape: (N_syn, D+1)
        
        # Map to Lorentz manifold using exponential map from origin
        x = self.manifold.expmap0(x)
        x = self.manifold.projx(x)  # Ensure points lie on manifold
        
        y = self.manifold.expmap0(y)
        y = self.manifold.projx(y)
        
        # Calculate radial weights
        w_real = calculate_radial_weights(x, self.curvature, self.manifold)
        w_syn = calculate_radial_weights(y, self.curvature, self.manifold)
        
        # Compute centroids in hyperbolic space
        x_centroid = hyperbolic_centroid(self.curvature, x, w=w_real)
        y_centroid = hyperbolic_centroid(self.curvature, y, w=w_syn)
        
        # Compute geodesic distance between centroids
        loss = self.manifold.dist(x_centroid.unsqueeze(0), y_centroid.unsqueeze(0))
        
        # Apply scaling
        loss = loss * self.scale
        
        return loss.float()  # Convert back to float32


def hyperbolic_match_loss(
    img_real: torch.Tensor,
    img_syn: torch.Tensor,
    model: nn.Module,
    args: Any,
    num_classes: Optional[int] = None,
    device: Optional[torch.device] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Compute hyperbolic matching loss between real and synthetic images.
    
    This is the adapter function that matches the unified loss interface used by
    loss_factory. It extracts features from images and computes hyperbolic loss.
    
    Args:
        img_real: Real images, shape (N_real, C, H, W)
        img_syn: Synthetic images, shape (N_syn, C, H, W)
        model: Feature extraction model (typically EmbedNet or similar)
        args: Arguments object with hyperbolic parameters:
            - hyp_curvature: float (default 2.4)
            - hyp_scale: float (default 100.0)
            - hyp_normalize_features: bool (default False)
        num_classes: Number of classes (not used for hyperbolic loss)
        device: Device for computation
        **kwargs: Additional arguments (ignored)
        
    Returns:
        Dictionary with keys:
            - 'loss': torch.Tensor, the computed loss value
            - 'name': str, 'Hyperbolic'
            - 'curvature': float, manifold curvature used
            - 'scale': float, scaling factor used
    """
    if device is None:
        device = img_real.device
    
    # Get hyperbolic parameters from args
    curvature = getattr(args, 'hyp_curvature', 2.4)
    scale = getattr(args, 'hyp_scale', 100.0)
    normalize_features = getattr(args, 'hyp_normalize_features', False)
    
    # Create loss module
    loss_module = HyperbolicMatchingLoss(
        curvature=curvature,
        scale=scale,
        normalize_features=normalize_features
    ).to(device)
    
    # Extract features using model
    with torch.no_grad():
        if hasattr(model, 'embed'):
            features_real = model.embed(img_real)
        else:
            features_real = model(img_real)
            if isinstance(features_real, (tuple, list)):
                features_real = features_real[0]  # Take first output if multiple
    
    if hasattr(model, 'embed'):
        features_syn = model.embed(img_syn)
    else:
        features_syn = model(img_syn)
        if isinstance(features_syn, (tuple, list)):
            features_syn = features_syn[0]
    
    # Compute hyperbolic loss
    loss = loss_module(features_real, features_syn)
    
    return {
        'loss': loss,
        'name': 'Hyperbolic',
        'curvature': curvature,
        'scale': scale
    }
