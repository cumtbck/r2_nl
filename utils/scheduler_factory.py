"""
Learning Rate Scheduler Factory

Supports three types of schedulers:
1. MultiStepLR: Multiple milestones with fixed gamma decay
2. Manual: Single milestone with manual gamma decay (ref/eval.py style)
3. Preciser: Warmup + Cosine Annealing (ref/eval.py Preciser_Scheduler)


"""

import math
import torch
import torch.optim as optim
from typing import Tuple, Optional


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    args,
    logger=None
) -> Tuple[torch.optim.lr_scheduler._LRScheduler, str]:
    """
    Create learning rate scheduler based on configuration.
    
    Args:
        optimizer: PyTorch optimizer instance
        args: Configuration object with scheduler parameters
        logger: Optional logger function for warnings
    
    Returns:
        Tuple of (scheduler, info_string)
        - scheduler: PyTorch LR scheduler instance
        - info_string: Human-readable configuration summary
    
    Raises:
        ValueError: If scheduler_type is invalid or required parameters are missing
    
    Configuration Parameters:
        scheduler_type (str): 'multistep', 'manual', or 'preciser'
        
        For 'multistep':
            - multistep_milestones_ratio (list): Milestone ratios (e.g., [0.2, 0.4, 0.6, 0.8])
            - multistep_gamma (float): LR decay factor (default: 0.5)
            - evaluation_epochs (int): Total training epochs
        
        For 'manual':
            - manual_milestone_ratio (float): Single milestone ratio (e.g., 0.5)
            - manual_gamma (float): LR decay factor (default: 0.1)
            - evaluation_epochs (int): Total training epochs
        
        For 'preciser':
            - preciser_type (int): 0 (no warmup) or 1 (with warmup)
            - preciser_warmup_epochs (int): Warmup duration (default: 500)
            - preciser_lr_begin (float): Initial LR for warmup (default: 1e-10)
            - lr_net (float): Target learning rate
            - epoch_eval_train (int): Total training epochs
    """
    
    scheduler_type = getattr(args, 'scheduler_type', 'multistep').lower()
    
    # Validate scheduler type
    valid_types = ['multistep', 'manual', 'preciser']
    if scheduler_type not in valid_types:
        raise ValueError(
            f"Invalid scheduler_type '{scheduler_type}'. "
            f"Supported types: {valid_types}"
        )
    
    # Get total epochs (support both naming conventions)
    total_epochs_raw = getattr(args, 'epoch_eval_train',
                               getattr(args, 'evaluation_epochs', 2000))
    try:
        total_epochs = int(total_epochs_raw)
    except Exception:
        try:
            total_epochs = int(float(total_epochs_raw))
        except Exception:
            if isinstance(total_epochs_raw, (list, tuple)) and len(total_epochs_raw) > 0:
                try:
                    total_epochs = int(float(total_epochs_raw[0]))
                except Exception:
                    total_epochs = 2000
            else:
                total_epochs = 2000
    if total_epochs <= 0:
        total_epochs = 2000

    def _parse_float_list(val, default):
        if val is None:
            return list(default)
        if isinstance(val, str):
            s = val.strip()
            s = s.strip("[]()")
            if not s:
                return list(default)
            return [float(x.strip()) for x in s.split(",") if x.strip()]
        if isinstance(val, (list, tuple)):
            return [float(x) for x in val]
        return [float(val)]

    def _parse_float(val, default):
        if val is None:
            return float(default)
        if isinstance(val, str):
            return float(val.strip())
        return float(val)
    
    # ============================================================
    # MultiStepLR Scheduler (Current System Default)
    # ============================================================
    if scheduler_type == 'multistep':
        milestones_ratio = _parse_float_list(
            getattr(args, 'multistep_milestones_ratio', None),
            [0.2, 0.4, 0.6, 0.8]
        )
        gamma = _parse_float(getattr(args, 'multistep_gamma', None), 0.5)
        
        # Validate milestone ratios
        if not all(0 < r < 1 for r in milestones_ratio):
            raise ValueError(
                f"multistep_milestones_ratio must be in range (0, 1), "
                f"got {milestones_ratio}"
            )
        
        # Calculate absolute milestone epochs
        milestones = [int(total_epochs * r) for r in milestones_ratio]
        milestones = sorted(set(milestones))  # Remove duplicates and sort
        
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=gamma
        )
        
        info = (
            f"Scheduler: MultiStepLR | "
            f"Milestones: {milestones} (ratios: {milestones_ratio}) | "
            f"Gamma: {gamma} | "
            f"Total Epochs: {total_epochs}"
        )
        
        return scheduler, info
    
    # ============================================================
    # Manual Milestone Scheduler (ref/eval.py Style)
    # ============================================================
    elif scheduler_type == 'manual':
        milestone_ratio = _parse_float(getattr(args, 'manual_milestone_ratio', None), 0.5)
        gamma = _parse_float(getattr(args, 'manual_gamma', None), 0.1)
        
        # Validate milestone ratio
        if not 0 < milestone_ratio < 1:
            raise ValueError(
                f"manual_milestone_ratio must be in range (0, 1), "
                f"got {milestone_ratio}"
            )
        
        milestone_epoch = int(total_epochs * milestone_ratio) + 1
        
        # Create lambda function for manual decay
        def manual_lr_lambda(epoch):
            if epoch < milestone_epoch:
                return 1.0  # Keep original LR
            else:
                return gamma  # Decay to gamma * original_lr
        
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=manual_lr_lambda
        )
        
        info = (
            f"Scheduler: Manual Milestone | "
            f"Milestone: Epoch {milestone_epoch} (ratio: {milestone_ratio}) | "
            f"Gamma: {gamma} (LR *= {gamma} after milestone) | "
            f"Total Epochs: {total_epochs}"
        )
        
        return scheduler, info
    
    # ============================================================
    # Preciser Scheduler (Warmup + Cosine Annealing)
    # ============================================================
    elif scheduler_type == 'preciser':
        preciser_type = getattr(args, 'preciser_type', 1)
        warmup_epochs = getattr(args, 'preciser_warmup_epochs', 500)
        lr_begin = getattr(args, 'preciser_lr_begin', 1e-10)
        
        # Get target LR (prefer lr_net over other options)
        lr_net = getattr(args, 'lr_net', None)
        if lr_net is None:
            # Fallback to existing LR parameters
            if hasattr(args, 'adamw_lr') and hasattr(args, 'lr'):
                # Use AdamW LR if available, otherwise SGD LR
                lr_net = getattr(args, 'adamw_lr', args.lr)
            else:
                raise ValueError(
                    "preciser scheduler requires 'lr_net' parameter, "
                    "or 'adamw_lr'/'lr' as fallback"
                )
        
        # Determine warmup duration
        t_warmup = 0 if preciser_type == 0 else warmup_epochs
        T_total = total_epochs
        
        # Validate configuration
        if t_warmup >= T_total:
            raise ValueError(
                f"Warmup epochs ({t_warmup}) must be less than "
                f"total epochs ({T_total})"
            )
        
        # Create Preciser lambda function
        def preciser_lr_lambda(epoch):
            if epoch < t_warmup:
                # Warmup phase: linear increase from lr_begin to lr_net
                if t_warmup == 0:
                    return 1.0  # No warmup, start at lr_net
                return (lr_net - lr_begin) * epoch / t_warmup / lr_net
            else:
                # Cosine annealing phase: smooth decay from lr_net to 0
                cosine_factor = (1 + math.cos(
                    math.pi * (epoch - t_warmup) / (T_total - t_warmup)
                )) / 2.0
                return cosine_factor
        
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=preciser_lr_lambda
        )
        
        # Build info string
        if preciser_type == 0:
            warmup_info = "No warmup"
        else:
            warmup_info = f"Warmup: 0-{t_warmup} epochs ({lr_begin:.2e} → {lr_net})"
        
        info = (
            f"Scheduler: Preciser (Warmup + Cosine) | "
            f"{warmup_info} | "
            f"Cosine Annealing: {t_warmup}-{T_total} epochs | "
            f"Target LR: {lr_net} | "
            f"Total Epochs: {T_total}"
        )
        
        return scheduler, info
    
    else:
        # This should never happen due to earlier validation
        raise ValueError(f"Unexpected scheduler_type: {scheduler_type}")


def validate_scheduler_config(args, logger=None):
    """
    Validate scheduler configuration and log warnings if needed.
    
    Args:
        args: Configuration object
        logger: Optional logger function
    
    Returns:
        bool: True if configuration is valid
    
    Side Effects:
        - May log warnings for inconsistent configurations
        - May auto-correct certain parameters
    """
    scheduler_type = getattr(args, 'scheduler_type', 'multistep').lower()
    
    # Check if preciser requires Adam optimizer
    if scheduler_type == 'preciser':
        eval_optimizer = getattr(args, 'eval_optimizer', 'adamw').lower()
        
        # Preciser traditionally works with Adam (ref/eval.py uses Adam)
        if eval_optimizer not in ['adam', 'adamw']:
            if logger:
                logger(
                    f"WARNING: Preciser scheduler traditionally uses Adam optimizer, "
                    f"but eval_optimizer is set to '{eval_optimizer}'. "
                    f"Consider changing eval_optimizer to 'adam' or 'adamw' "
                    f"for best results."
                )
    
    # Validate milestone ratios for multistep
    if scheduler_type == 'multistep':
        milestones_ratio = getattr(args, 'multistep_milestones_ratio', None)
        if milestones_ratio is not None:
            invalid_ratios = [r for r in milestones_ratio if not (0 < r < 1)]
            if invalid_ratios and logger:
                logger(
                    f"WARNING: Invalid milestone ratios detected: {invalid_ratios}. "
                    f"All ratios must be in range (0, 1)."
                )
                return False
    
    # Validate manual milestone ratio
    if scheduler_type == 'manual':
        milestone_ratio = getattr(args, 'manual_milestone_ratio', None)
        if milestone_ratio is not None:
            if not (0 < milestone_ratio < 1):
                if logger:
                    logger(
                        f"WARNING: Invalid manual_milestone_ratio: {milestone_ratio}. "
                        f"Must be in range (0, 1)."
                    )
                return False
    
    return True


def get_current_lr(optimizer: torch.optim.Optimizer) -> float:
    """
    Get current learning rate from optimizer.
    
    Args:
        optimizer: PyTorch optimizer instance
    
    Returns:
        float: Current learning rate (from first parameter group)
    """
    return optimizer.param_groups[0]['lr']


def log_scheduler_info(scheduler, epoch, optimizer, logger=None, freq=100):
    """
    Log learning rate information periodically.
    
    Args:
        scheduler: PyTorch LR scheduler instance
        epoch: Current epoch number
        optimizer: PyTorch optimizer instance
        logger: Optional logger function
        freq: Logging frequency (default: every 100 epochs)
    """
    if logger and epoch % freq == 0:
        current_lr = get_current_lr(optimizer)
        logger(f"[Epoch {epoch}] Current Learning Rate: {current_lr:.6e}")
