import torch
from torch import nn
import torch.nn.functional as F


class RBF(nn.Module):
    """Radial Basis Function (Gaussian) kernel for M3D loss."""
    
    def __init__(self, n_kernels=5, mul_factor=2.0, bandwidth=None):
        super().__init__()
        self.bandwidth_multipliers = mul_factor ** (torch.arange(n_kernels) - n_kernels // 2)
        self.bandwidth = bandwidth

    def get_bandwidth(self, L2_distances):
        if self.bandwidth is None:
            n_samples = L2_distances.shape[0]
            return L2_distances.data.sum() / (n_samples ** 2 - n_samples)
        return self.bandwidth

    def forward(self, X):
        L2_distances = torch.cdist(X, X) ** 2
        bandwidth_multipliers = self.bandwidth_multipliers.to(X.device)
        return torch.exp(-L2_distances[None, ...] / (self.get_bandwidth(L2_distances) * bandwidth_multipliers)[:, None, None]).sum(dim=0)


class PoliKernel(nn.Module):
    """Polynomial kernel for M3D loss."""
    
    def __init__(self, constant_term=1, degree=2):
        super().__init__()
        self.constant_term = constant_term
        self.degree = degree

    def forward(self, X):
        K = (torch.matmul(X, X.t()) + self.constant_term) ** self.degree
        return K


class LinearKernel(nn.Module):
    """Linear kernel for M3D loss."""
    
    def __init__(self):
        super().__init__()

    def forward(self, X):
        K = torch.matmul(X, X.t())
        return K


class LaplaceKernel(nn.Module):
    """Laplace kernel for M3D loss."""
    
    def __init__(self):
        super().__init__()
        self.gammas = torch.FloatTensor([0.1, 1, 5])

    def forward(self, X):
        L2_distances = torch.cdist(X, X) ** 2
        gammas = self.gammas.to(X.device)
        return torch.exp(-L2_distances[None, ...] * gammas[:, None, None]).sum(dim=0)


class M3DLoss(nn.Module):
    """Maximum Mean Discrepancy (M3D) loss with various kernel options."""
    
    def __init__(self, kernel_type, n_kernels=5, mul_factor=2.0, bandwidth=None,
                 poly_degree=2, poly_constant=1.0):
        super().__init__()
        if kernel_type == 'gaussian':
            self.kernel = RBF(n_kernels=n_kernels, mul_factor=mul_factor, bandwidth=bandwidth)
        elif kernel_type == 'linear':
            self.kernel = LinearKernel()
        elif kernel_type == 'polinominal':
            self.kernel = PoliKernel(constant_term=poly_constant, degree=poly_degree)
        elif kernel_type == 'laplace':
            self.kernel = LaplaceKernel()
        else:
            raise ValueError(f"Unknown kernel type: {kernel_type}")
        
        self.kernel_type = kernel_type

    def forward(self, X, Y):
        """
        Calculate MMD between two feature distributions.
        
        Args:
            X: Features from real data [B1 x D]
            Y: Features from synthetic data [B2 x D]
            
        Returns:
            MMD loss scalar
        """
        K = self.kernel(torch.vstack([X, Y]))
        X_size = X.shape[0]
        XX = K[:X_size, :X_size].mean()
        XY = K[:X_size, X_size:].mean()
        YY = K[X_size:, X_size:].mean()
        return XX - 2 * XY + YY


def get_m3d_loss_scale(kernel_type):
    """
    Get automatic scale factor for M3D loss based on kernel type.
    These scales are empirically determined to bring loss values to similar ranges.
    
    Args:
        kernel_type (str): Type of kernel
        
    Returns:
        float: Scale factor
    """
    scale_map = {
        'gaussian': 1000.0,
        'linear': 100.0,
        'polinominal': 50.0,
        'laplace': 500.0
    }
    return scale_map.get(kernel_type, 1.0)


def m3d_match_loss(img_real, img_syn, model, sampling_net=None, args=None, criterion=None):
    """
    M3D matching loss function with configurable kernel.
    
    Args:
        img_real: Real images [B1 x C x H x W]
        img_syn: Synthetic images [B2 x C x H x W]
        model: Feature extractor model
        sampling_net: Not used for M3D, kept for interface compatibility
        args: Arguments containing M3D configuration
        criterion: Pre-built M3DLoss instance (optional).
                   When provided, skips instantiation on every call.
                   Pass via get_single_loss_fn closure for best performance.
        
    Returns:
        dict: Dictionary containing loss value and metadata
    """
    # Extract features
    with torch.no_grad():
        _, feat_real = model(img_real, return_features=True)
    _, feat_syn = model(img_syn, return_features=True)
    
    # Normalize features (optional, can be controlled by args)
    if getattr(args, 'm3d_normalize_features', True):
        feat_real = F.normalize(feat_real, dim=1)
        feat_syn = F.normalize(feat_syn, dim=1)
    
    kernel_type = getattr(args, 'm3d_kernel_type', 'gaussian')

    # 使用外部传入的缓存实例；若未提供则临时实例化（兜底兼容）
    if criterion is None:
        criterion = M3DLoss(
            kernel_type=kernel_type,
            n_kernels=getattr(args, 'm3d_n_kernels', 5),
            mul_factor=getattr(args, 'm3d_mul_factor', 2.0),
            bandwidth=getattr(args, 'm3d_bandwidth', None),
            poly_degree=getattr(args, 'm3d_poly_degree', 2),
            poly_constant=getattr(args, 'm3d_poly_constant', 1.0),
        )

    # 确保 criterion 在正确的设备上（首次调用时迁移，后续无开销）
    criterion = criterion.to(feat_real.device)
    
    # Compute M3D loss
    loss = criterion(feat_real, feat_syn)
    
    # Apply automatic scaling if enabled
    if getattr(args, 'm3d_auto_scale', True):
        scale = get_m3d_loss_scale(kernel_type)
        loss = loss * scale
    else:
        # Use manual scale if provided
        scale = getattr(args, 'm3d_loss_scale', 1.0)
        loss = loss * scale
    
    # Return loss with metadata for logging
    return {
        'loss': loss,
        'name': 'M3D',
        'kernel': kernel_type,
        'scale': scale if getattr(args, 'm3d_auto_scale', True) else getattr(args, 'm3d_loss_scale', 1.0)
    }
