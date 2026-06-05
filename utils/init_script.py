import os
import warnings
import json
import numpy as np
import torch
import datetime
from .experiment_tracker import Logger
from .diffaug import remove_aug
import torch.distributed as dist
import datetime
from datetime import timedelta
from torch.backends import cudnn
from .ddp import initialize_distribution_training


def init_script(args):
    warnings.filterwarnings(
        "ignore",
        message="The given buffer is not writable",
    )
    warnings.filterwarnings(
        "ignore",
        message="Grad strides do not match bucket view strides",
    )
    # Align exp-sys naming: prefer noise_rate if provided, otherwise fall back to noise_level.
    if hasattr(args, "noise_rate") and getattr(args, "noise_rate", None) is not None:
        if not hasattr(args, "noise_level") or getattr(args, "noise_level", None) in (None, 0.0) and float(getattr(args, "noise_rate")) != 0.0:
            args.noise_level = getattr(args, "noise_rate")
    if not hasattr(args, "noise_rate") or getattr(args, "noise_rate", None) is None:
        args.noise_rate = getattr(args, "noise_level", 0.0)

    cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32

    rank, world_size, local_rank, local_world_size, device = (
        initialize_distribution_training(args.backend, args.init_method)
    )

    iter_save_interval = getattr(args, "iter_save_interval", 1000)
    args.it_save, args.it_log = set_iteration_parameters(
        args.niter, args.debug, iter_save_interval
    )

    args.pretrain_dir = set_Pretrain_Directory(
        args.pretrain_dir, args.dataset, args.depth
    )

    args.exp_name, args.save_dir, args.lr_img = set_experiment_name_and_save_Dir(
        args.run_mode,
        args.dataset,
        args.pretrain_dir,
        args.save_dir,
        args.lr_img,
        args.lr_scale_adam,
        args.ipc,
        args.optimizer,
        args.load_path,
        args.factor,
        args.lr,
        args.num_freqs,
        method=getattr(args, "method", None),
        noise_type=getattr(args, "noise_type", None),
        noise_rate=getattr(args, "noise_rate", None),
        use_expsys_format=getattr(args, "align_expsys_save_dir", True),
        lr_enabled=bool(getattr(args, "LR", False)),
    )

    set_random_seeds(args.seed)

    args.mixup, args.dsa_strategy, args.dsa, args.augment = (
        adjust_augmentation_strategy(args.mixup, args.dsa_strategy, args.dsa)
    )

    args.logger = setup_logging_and_directories(args, args.run_mode, args.save_dir)
    args.rank, args.world_size, args.local_rank, args.local_world_size, args.device = (
        rank,
        world_size,
        local_rank,
        local_world_size,
        device,
    )
    if torch.cuda.is_available():
        visible_gpus = torch.cuda.device_count()
        if visible_gpus > 0:
            requested = int(getattr(args, "n_gpus", visible_gpus) or visible_gpus)
            args.n_gpus = min(requested, visible_gpus)
    if args.rank == 0:
        args.logger("TF32 is enabled") if args.tf32 else print("TF32 is disabled")
        args.logger(
            f"=> creating model {args.net_type}-{args.depth}, norm: {args.norm_type}"
        )


def set_iteration_parameters(niter, debug, iter_save_interval=1000):

    try:
        interval = int(iter_save_interval)
    except Exception:
        interval = 1000

    if interval <= 0:
        it_save = []
    else:
        it_save = np.arange(0, niter + 1, interval).tolist()
    it_log = 1 if debug else 20
    return it_save, it_log


def set_Pretrain_Directory(pretrain_dir, dataset, depth):

    if dataset.lower() == "imagenet":
        pretrain_dir = f"./{pretrain_dir}/{dataset}/ResNet-{depth}"
    else:
        pretrain_dir = f"./{pretrain_dir}/{dataset}"
    return pretrain_dir


def set_experiment_name_and_save_Dir(
    run_mode,
    dataset,
    pretrain_dir,
    save_dir,
    lr_img,
    lr_scale_adam,
    ipc,
    optimizer,
    load_path,
    factor,
    lr,
    num_freqs,
    method=None,
    noise_type=None,
    noise_rate=None,
    use_expsys_format=False,
    lr_enabled=None,
):
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    # Set the base save directory path according to the run_mode
    if run_mode == "Condense":
        assert ipc > 0, "IPC must be greater than 0"
        if optimizer.lower() == "sgd":
            lr_img = lr_img
        else:
            lr_img = lr_img * lr_scale_adam

        if use_expsys_format:
            noise_type = noise_type or "none"
            noise_rate = 0.0 if noise_rate is None else noise_rate
            noise_tag = "clean" if noise_type in ("none", "clean") else f"{noise_type}_{noise_rate}"
            method = method or "D2NL"
            lr_tag = None
            if lr_enabled is not None:
                lr_tag = "LR" if lr_enabled else "noLR"
            expected_suffix = os.path.join(
                method,
                dataset,
                noise_tag,
                lr_tag if lr_tag is not None else "",
                f"ipc{ipc}",
            )
            expected_suffix = os.path.normpath(expected_suffix)
            norm_save_dir = os.path.normpath(save_dir)
            if norm_save_dir.endswith(expected_suffix):
                exp_name = norm_save_dir
                save_dir = norm_save_dir
            else:
                save_dir = os.path.join(save_dir, expected_suffix)
                exp_name = save_dir
        else:
            # Generate experiment name
            lr_tag = None
            if lr_enabled is not None:
                lr_tag = "LR" if lr_enabled else "noLR"
            lr_prefix = f"{lr_tag}/" if lr_tag is not None else ""
            exp_name = f"./condense/{dataset}/{lr_prefix}ipc{ipc}/{optimizer}_lr_img_{lr_img:.4f}_numr_reqs{num_freqs}_factor{factor}_{timestamp}"
            if load_path:
                exp_name += f"Reload_SynData_Path_{load_path}"
            save_dir = os.path.join(save_dir, exp_name)

    elif run_mode == "Evaluation":
        assert ipc > 0, "IPC must be greater than 0"
        if use_expsys_format:
            noise_type = noise_type or "none"
            noise_rate = 0.0 if noise_rate is None else noise_rate
            noise_tag = "clean" if noise_type in ("none", "clean") else f"{noise_type}_{noise_rate}"
            method = method or "D2NL"
            lr_tag = None
            if lr_enabled is not None:
                lr_tag = "LR" if lr_enabled else "noLR"
            expected_suffix = os.path.join(
                method,
                dataset,
                noise_tag,
                lr_tag if lr_tag is not None else "",
                f"ipc{ipc}",
            )
            expected_suffix = os.path.normpath(expected_suffix)
            norm_save_dir = os.path.normpath(save_dir)
            if norm_save_dir.endswith(expected_suffix):
                exp_name = norm_save_dir
                save_dir = norm_save_dir
            else:
                save_dir = os.path.join(save_dir, expected_suffix)
                exp_name = save_dir
        else:
            lr_tag = None
            if lr_enabled is not None:
                lr_tag = "LR" if lr_enabled else "noLR"
            lr_prefix = f"{lr_tag}/" if lr_tag is not None else ""
            exp_name = (
                f"./evaluate/{dataset}/{lr_prefix}ipc{ipc}/_lr{lr:.4f}__factor{factor}_{timestamp}"
            )
            save_dir = os.path.join(save_dir, exp_name)
    elif run_mode == "Pretrain":
        save_dir = pretrain_dir
        exp_name = pretrain_dir
    else:
        raise ValueError(
            "Invalid run_mode. Choose 'Condense', 'Evaluation' or 'Pretrain'."
        )

    # Create save directory if the rank is 0
    if dist.get_rank() == 0:
        os.makedirs(save_dir, exist_ok=True)

    return exp_name, save_dir, lr_img


def set_random_seeds(seed):

    if seed > 0:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        if dist.get_rank() == 0:
            print(f"Set Random Seed as {seed}")


def setup_logging_and_directories(args, run_mode, save_dir):
    if dist.get_rank() == 0:
        if run_mode == "Condense":
            subdirs = ["images", "distilled_data"]
            for subdir in subdirs:
                os.makedirs(os.path.join(save_dir, subdir), exist_ok=True)
        args_log_path = os.path.join(save_dir, "args.log")
        with open(args_log_path, "w") as f:
            json.dump(vars(args), f, indent=3)
    if dist.is_initialized() and dist.get_backend() == "nccl":
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()
    logger = Logger(args.save_dir)
    if dist.is_initialized() and dist.get_backend() == "nccl":
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()
    if dist.get_rank() == 0:
        logger(f"Save dir: {args.save_dir}")

    return logger


def adjust_augmentation_strategy(mixup, dsa_strategy, dsa):

    if mixup == "cut":
        dsa_strategy = remove_aug(dsa_strategy, "cutout")

    if dsa:
        augment = False
        if dist.get_rank() == 0:
            print(
                "DSA strategy: ",
                dsa_strategy,
            )
    else:
        augment = True
    return mixup, dsa_strategy, dsa, augment
