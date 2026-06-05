import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from utils.experiment_tracker import get_time, confusion_matrix, calculate_macro_metrics
from utils.diffaug import DiffAug
from utils.utils import define_model
from utils.ddp import load_state_dict
import warnings
from utils.train_val import train_epoch, validate, train_epoch_softlabel, train_epoch_hybrid_label
from utils.plot_utils import plot_confusion_matrix
from utils.scheduler_factory import create_scheduler, validate_scheduler_config, get_current_lr

warnings.filterwarnings("ignore")
import torch.nn.functional as F
import torch.distributed as dist
from tqdm import tqdm



def SoftCrossEntropy(inputs, target, temperature=1.0, reduction="average"):
    input_log_likelihood = -F.log_softmax(inputs / temperature, dim=1)
    target_log_likelihood = F.softmax(target / temperature, dim=1)
    batch = inputs.shape[0]
    loss = torch.sum(torch.mul(input_log_likelihood, target_log_likelihood)) / batch
    return loss


# loss_function_kl = nn.KLDivLoss(reduction="batchmean")
def evaluate_syn_data(args, model, train_loader, val_loader,
                      seed: int = 42, save_path: str = None, logger=None):
    """Evaluate synthetic dataset by training a downstream classifier.

    Args:
        seed:       随机种子，保证可复现（与 exp-sys runner_downstream 一致）
        save_path:  若不为 None，将最终 state_dict 保存为 .pth 文件
                    （exp-sys Mode3 CAM/t-SNE 直接加载）
    """
    # 固定随机种子保证可复现（与 exp-sys set_seed 行为对齐）
    import numpy as _np

    def _set_eval_seed(seed_val: int):
        torch.manual_seed(seed_val)
        torch.cuda.manual_seed_all(seed_val)
        _np.random.seed(seed_val)
        random.seed(seed_val)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    _set_eval_seed(seed)

    if args.softlabel:
        # Support different teacher model architecture
        # If teacher_*_type parameters are not specified, use the same architecture as student
        teacher_net_type = getattr(args, 'teacher_net_type', args.net_type)
        teacher_depth = getattr(args, 'teacher_depth', args.depth)
        teacher_width = getattr(args, 'teacher_width', args.width)
        teacher_norm_type = getattr(args, 'teacher_norm_type', args.norm_type)
        
        teacher_model = define_model(
            args.dataset,
            teacher_norm_type,
            teacher_net_type,
            args.nch,
            teacher_depth,
            teacher_width,
            args.nclass,
            args.logger,
            args.size,
        ).to(args.device)

        # Select teacher model based on mode: 'random' or 'sequential'
        selection_mode = getattr(args, 'teacher_selection_mode', 'random')
        model_num = getattr(args, 'model_num', 1)
        
        if selection_mode == 'sequential':
            # Use current repeat index for sequential selection (1-indexed to 0-indexed)
            current_repeat = getattr(args, 'current_repeat', 1)
            teacher_id = (current_repeat - 1) % model_num
        elif selection_mode == 'random':
            # Default to random selection to avoid overfitting to a single model
            teacher_id = random.randint(0, model_num - 1)
        else:
            teacher_id = 0
        teacher_path = os.path.join(args.pretrain_dir, f"premodel{teacher_id}_trained.pth.tar")
        load_state_dict(teacher_path, teacher_model)
        if logger and dist.get_rank() == 0:
            logger(f"Using teacher model: premodel{teacher_id}_trained.pth.tar")
            logger(f"Teacher model architecture: {teacher_net_type} (depth={teacher_depth}, width={teacher_width}, norm={teacher_norm_type})")
            if (teacher_net_type != args.net_type or teacher_depth != args.depth or 
                teacher_width != args.width or teacher_norm_type != args.norm_type):
                logger(f"Student model architecture: {args.net_type} (depth={args.depth}, width={args.width}, norm={args.norm_type})")
                logger("Note: Using different architectures for teacher and student models")
        # Use higher temperature (default 3.0) for better soft label distillation
        temperature = getattr(args, "temperature", 3.0)
        train_criterion_sl = lambda inputs, target: SoftCrossEntropy(inputs, target, temperature=temperature)
        if logger and dist.get_rank() == 0:
            logger(f"Soft label training with temperature: {temperature}")

    train_criterion = nn.CrossEntropyLoss().cuda()
    val_criterion = nn.CrossEntropyLoss().cuda()
    
    # ============================================================
    # Optimizer Configuration with Parameter Alias Support
    # ============================================================
    # Support unified parameter naming (lr_net/epoch_eval_train) while maintaining
    # backward compatibility with existing parameters (lr/adamw_lr/evaluation_epochs)
    
    # Get weight decay (now properly applied to all optimizers)
    weight_decay = getattr(args, 'weight_decay', 5e-4)
    
    # Determine optimizer type and learning rate
    optimizer_type = getattr(args, 'eval_optimizer', 'adamw').lower()
    scheduler_type = getattr(args, 'scheduler_type', 'multistep').lower()
    
    # For Preciser scheduler, prefer Adam optimizer (ref/eval.py behavior)
    if scheduler_type == 'preciser':
        # Check if user specified non-Adam optimizer
        if optimizer_type not in ['adam', 'adamw']:
            if logger and dist.get_rank() == 0:
                logger(f"WARNING: Preciser scheduler works best with Adam/AdamW optimizer.")
                logger(f"Current optimizer: {optimizer_type}. Consider using 'adam' or 'adamw'.")
        
        # Get learning rate (prefer lr_net for Preciser)
        lr = getattr(args, 'lr_net', getattr(args, 'adamw_lr', args.lr))
        
        # Use Adam if not specified (ref/eval.py default for Preciser)
        if not hasattr(args, 'eval_optimizer'):
            optimizer_type = 'adam'
            if logger and dist.get_rank() == 0:
                logger("Preciser scheduler: Using Adam optimizer (default)")
    else:
        # For other schedulers, use optimizer-specific LR
        if optimizer_type == 'adamw':
            lr = getattr(args, 'lr_net', args.adamw_lr)
        elif optimizer_type == 'sgd':
            lr = getattr(args, 'lr_net', args.lr)
        elif optimizer_type == 'adam':
            lr = getattr(args, 'lr_net', getattr(args, 'adamw_lr', args.lr))
        else:
            lr = getattr(args, 'lr_net', args.lr)
    
    # Create optimizer with weight_decay
    if optimizer_type == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=lr,
            weight_decay=weight_decay
        )
        if logger and dist.get_rank() == 0:
            logger(f"Optimizer: AdamW | LR: {lr} | Weight Decay: {weight_decay}")
    elif optimizer_type == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        if logger and dist.get_rank() == 0:
            logger(f"Optimizer: Adam | LR: {lr} | Weight Decay: {weight_decay}")
    elif optimizer_type == "sgd":
        momentum = getattr(args, 'momentum', 0.9)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
        if logger and dist.get_rank() == 0:
            logger(f"Optimizer: SGD | LR: {lr} | Momentum: {momentum} | Weight Decay: {weight_decay}")
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")
    
    # ============================================================
    # Learning Rate Scheduler Configuration
    # ============================================================
    # Validate scheduler configuration
    validate_scheduler_config(args, logger if dist.get_rank() == 0 else None)
    
    # Create scheduler using factory
    scheduler, scheduler_info = create_scheduler(optimizer, args, logger)
    
    if logger and dist.get_rank() == 0:
        logger("=" * 80)
        logger(scheduler_info)
        logger("=" * 80)

    best_acc1, best_acc3 = 0, 0
    acc1, acc3 = 0, 0
    final_state = None  # 保存最终 state_dict（与 exp-sys 下游评估保存口径一致）
    
    model = model.cuda()
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[args.rank], output_device=args.rank
    )
    # DDP 的 broadcast_parameters 会同步各 rank 模型参数并消耗随机状态，
    # 重新固定种子确保后续训练中 dropout/augmentation 等随机操作可复现
    _set_eval_seed(seed)

    if args.dsa:
        aug = DiffAug(strategy=args.dsa_strategy, batch=False)
        if args.rank == 0:
            logger(f"Start training with DSA and {args.mixup} mixup")
    else:
        aug = None
        if args.rank == 0:
            logger(f"Start training with base augmentation and {args.mixup} mixup")
    
    try:
        eval_epochs = int(args.evaluation_epochs)
    except Exception:
        try:
            eval_epochs = int(float(args.evaluation_epochs))
        except Exception:
            eval_epochs = 2000
    if eval_epochs <= 0:
        eval_epochs = 2000
    args.evaluation_epochs = eval_epochs
    pbar = tqdm(range(1, eval_epochs + 1))
    for epoch in range(1, args.evaluation_epochs + 1):
        train_loader.sampler.set_epoch(epoch)
        if hasattr(val_loader, 'sampler') and hasattr(val_loader.sampler, 'set_epoch'):
            val_loader.sampler.set_epoch(epoch)
        
        # Choose training mode based on soft label settings
        if args.softlabel:
            # Use hybrid training mode for smooth transition
            use_hybrid = getattr(args, 'soft_hard_hybrid', True)
            
            if use_hybrid:
                # Hybrid mode: smooth transition between soft and hard labels
                acc1_tr, acc3_tr, loss_tr = train_epoch_hybrid_label(
                    args,
                    train_loader,
                    model,
                    teacher_model,
                    train_criterion_sl,
                    train_criterion,
                    optimizer,
                    epoch,
                    aug,
                    mixup=args.mixup,
                )
            else:
                # Legacy mode: hard switch (for backward compatibility)
                if epoch < (args.evaluation_epochs - args.epoch_eval_interval):
                    acc1_tr, acc3_tr, loss_tr = train_epoch_softlabel(
                        args,
                        train_loader,
                        model,
                        teacher_model,
                        train_criterion_sl,
                        optimizer,
                        epoch,
                        aug,
                        mixup=args.mixup,
                    )
                else:
                    acc1_tr, acc3_tr, loss_tr = train_epoch(
                        args,
                        train_loader,
                        model,
                        train_criterion,
                        optimizer,
                        epoch,
                        aug,
                        mixup=args.mixup,
                    )
        else:
            # No soft label: use standard hard label training
            acc1_tr, acc3_tr, loss_tr = train_epoch(
                args,
                train_loader,
                model,
                train_criterion,
                optimizer,
                epoch,
                aug,
                mixup=args.mixup,
            )
        if args.rank == 0:
            pbar.set_description(
                f"[Epoch {epoch}/{args.evaluation_epochs}] (Train) Top1 {acc1_tr:.1f}  Top3 {acc3_tr:.1f} Lr {optimizer.param_groups[0]['lr']} Loss {loss_tr:.3f}"
            )
            pbar.update(1)
            if (epoch % args.epoch_print_freq == 0) and (logger is not None):
                current_lr = get_current_lr(optimizer)
                logger(
                    "(Train) [Epoch {0}/{1}] {2} Top1 {top1:.1f}  Top3 {top3:.1f}  Loss {loss:.3f}  LR {lr:.6e}".format(
                        epoch,
                        args.evaluation_epochs,
                        get_time(),
                        top1=acc1_tr,
                        top3=acc3_tr,
                        loss=loss_tr,
                        lr=current_lr,
                    )
                )

        if (
            epoch % args.epoch_eval_interval == 0
            or epoch == args.evaluation_epochs
        ):
            acc1, acc3, loss_val = validate(val_loader, model, val_criterion)
            
            is_best = acc1 > best_acc1
            if is_best:
                best_acc1 = acc1
                best_acc3 = acc3
            if logger is not None and args.rank == 0:
                logger(
                    "-------Eval Training Epoch [{} / {}] INFO--------".format(
                        epoch, args.evaluation_epochs
                    )
                )
                logger(
                    f"Current accuracy (top-1 and 3): {acc1:.1f} {acc3:.1f}, loss: {loss_val:.3f}"
                )
                logger(
                    f"Best    accuracy (top-1 and 3): {best_acc1:.1f} {best_acc3:.1f}"
                )

        scheduler.step()

    # ── 评估指标（支持 acc_only）──────────────────────────────────────────
    metrics_mode = str(getattr(args, 'eval_metrics', 'full')).lower()
    if metrics_mode in ('acc_only', 'accuracy', 'acc'):
        _eval_metrics = {
            'accuracy': float(best_acc1) / 100.0,
        }
    else:
        # 全量 4 项指标（与 exp-sys Evaluator 对齐）
        # 利用 sklearn 做最终一次推理，得到 accuracy / sensitivity / specificity / f1
        import numpy as _np_m
        _eval_metrics = {
            'accuracy':    float(best_acc1) / 100.0,
            'sensitivity': 0.0,
            'specificity': 0.0,
            'f1_score':    0.0,
        }
        try:
            from sklearn.metrics import (
                accuracy_score as _acc_score,
                precision_recall_fscore_support as _prf,
                confusion_matrix as _sk_cm,
            )
            model.eval()
            _preds_all, _tgts_all = [], []
            with torch.no_grad():
                for _vbatch in val_loader:
                    _vimgs, _vlabels = _vbatch[0], _vbatch[1]
                    _vimgs = _vimgs.cuda()
                    _vout  = model(_vimgs)
                    _preds_all.extend(_vout.argmax(dim=1).cpu().numpy().tolist())
                    _tgts_all.extend(_vlabels.cpu().numpy().tolist())
            _pa  = _np_m.array(_preds_all)
            _ta  = _np_m.array(_tgts_all)
            _nc  = getattr(args, 'nclass', int(_ta.max()) + 1)
            _ll  = list(range(_nc))
            _acc = _acc_score(_ta, _pa)
            _, _recall, _f1, _ = _prf(_ta, _pa, average='macro', labels=_ll, zero_division=0)
            _cm  = _sk_cm(_ta, _pa, labels=_ll)
            _specs = []
            for _c in range(_nc):
                _tn = float(_np_m.sum(_cm) - _np_m.sum(_cm[_c, :]) - _np_m.sum(_cm[:, _c]) + _cm[_c, _c])
                _fp = float(_np_m.sum(_cm[:, _c]) - _cm[_c, _c])
                _specs.append(_tn / (_tn + _fp) if (_tn + _fp) > 0 else 0.0)
            _eval_metrics = {
                'accuracy':    float(_acc),
                'sensitivity': float(_recall),
                'specificity': float(_np_m.mean(_specs)) if _specs else 0.0,
                'f1_score':    float(_f1),
            }
        except Exception:
            pass  # sklearn 不可用时退回只有 accuracy 的近似字典

    # ── 保存最终模型（纯 state_dict，与 exp-sys CAM _load_model 格式兼容）──────
    import torch.distributed as _dist
    if save_path is not None:
        try:
            rank = _dist.get_rank() if _dist.is_available() and _dist.is_initialized() else 0
        except Exception:
            rank = 0
        if rank == 0:
            # 取最终 state_dict（去掉 DDP module. 前缀）
            raw_sd = model.state_dict()
            final_state = {
                k.replace('module.', '', 1): v
                for k, v in raw_sd.items()
            }
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(final_state, save_path)

    return best_acc1, acc1, _eval_metrics
