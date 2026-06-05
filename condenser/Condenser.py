import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import time
from utils.utils import update_feature_extractor, get_expsys_save_dir, resolve_expsys_arch_name
from utils.ddp import gather_save_visualize, sync_distributed_metric, gather_syn_data_tensors
from NCFM.NCFM import match_loss, cailb_loss, mutil_layer_match_loss, CFLossFunc
from NCFM.SampleNet import SampleNet
from NCFM import loss_factory
from utils.experiment_tracker import TimingTracker, get_time, TimeHook, MemoryTracker
from data.dataset import TensorDataset
from utils.utils import define_model, build_eval_model
from .evaluate import evaluate_syn_data
from torch.utils.data import DistributedSampler, DataLoader
from .decode import decode
from .subsample import subsample
from .condense_transfom import get_train_transform
from .compute_loss import compute_match_loss, compute_calib_loss
from data.dataloader import MultiEpochsDataLoader
import torch.optim as optim
from data.dataloader import AsyncLoader
from tqdm import tqdm
import random
import os
import json
import pickle

class Condenser:
    def __init__(self, args, nclass_list, nchannel, hs, ws, device="cuda"):
        self.timing_tracker = TimingTracker(args.logger)
        self.args = args
        self.logger = args.logger
        self.ipc = args.ipc
        self.nclass_list = nclass_list
        self.nchannel = nchannel
        self.size = (hs, ws)
        self.device = device
        self.nclass = len(nclass_list)
        self.data = torch.randn(
            size=(self.nclass * self.ipc, self.nchannel, hs, ws),
            dtype=torch.float,
            requires_grad=True,
            device=self.device,
        )
        self.data.data = torch.clamp(self.data.data / 4 + 0.5, min=0.0, max=1.0)
        self.targets = torch.tensor(
            [np.ones(self.ipc) * c for c in self.nclass_list],
            dtype=torch.long,
            requires_grad=False,
            device=self.device,
        ).view(-1)
        self.cls_idx = [[] for _ in range(self.nclass)]
        for i in range(self.data.shape[0]):
            self.cls_idx[self.nclass_list.index(self.targets[i].item())].append(i)
        self.factor = max(1, args.factor)
        self.decode_type = args.decode_type
        self.resize = nn.Upsample(size=self.size, mode="bilinear")
        self.match_loss_fn = None  # lazy initialization in condense()

        if dist.get_rank() == 0:
            self.logger(f"Factor: {self.factor} ({self.decode_type})")

    def load_condensed_data(self, loader, init_type="noise", load_path=None):
        if init_type == "random":
            if dist.get_rank() == 0:
                self.logger(
                    "===================Random initialize condensed==================="
                )
            for c in self.nclass_list:
                img, _ = loader.class_sample(c, self.ipc)
                self.data.data[
                    self.ipc
                    * self.nclass_list.index(c) : self.ipc
                    * (self.nclass_list.index(c) + 1)
                ] = img.data.to(self.device)
        elif init_type == "mix":
            if dist.get_rank() == 0:
                self.logger(
                    "===================Mixed initialize condensed==================="
                )
            for c in self.nclass_list:
                img, _ = loader.class_sample(c, self.ipc * self.factor**2)
                img = img.data.to(self.device)
                s = self.size[0] // self.factor
                remained = self.size[0] % self.factor
                k = 0
                n = self.ipc
                h_loc = 0
                for i in range(self.factor):
                    h_r = s + 1 if i < remained else s
                    w_loc = 0
                    for j in range(self.factor):
                        w_r = s + 1 if j < remained else s
                        img_part = F.interpolate(
                            img[k * n : (k + 1) * n], size=(h_r, w_r)
                        )
                        self.data.data[
                            n
                            * self.nclass_list.index(c) : n
                            * (self.nclass_list.index(c) + 1),
                            :,
                            h_loc : h_loc + h_r,
                            w_loc : w_loc + w_r,
                        ] = img_part
                        w_loc += w_r
                        k += 1
                    h_loc += h_r

        elif init_type == "noise":
            if dist.get_rank() == 0:
                self.logger(
                    "===================Noise initialize condensed dataset==================="
                )
            pass
        elif init_type == "load":
            if load_path is None:
                raise ValueError(
                    "===================Please provide the path of the initialization data==================="
                )
            if dist.get_rank() == 0:
                self.logger(
                    "==================designed path initialize condense dataset ==================="
                )
            payload = torch.load(load_path)
            if isinstance(payload, dict):
                if "image_syn" in payload and "label_syn" in payload:
                    data = payload["image_syn"]
                    target = payload["label_syn"]
                elif "images" in payload and "labels" in payload:
                    data = payload["images"]
                    target = payload["labels"]
                elif "data" in payload and "target" in payload:
                    data = payload["data"]
                    target = payload["target"]
                else:
                    raise ValueError(
                        f"Unsupported synset dict keys: {list(payload.keys())}"
                    )
            elif isinstance(payload, (list, tuple)) and len(payload) == 2:
                data, target = payload
            else:
                raise ValueError(
                    f"Unsupported synset format: {type(payload)}"
                )

            if not torch.is_tensor(data):
                data = torch.as_tensor(data)
            if not torch.is_tensor(target):
                target = torch.as_tensor(target)
            if target.dim() > 1:
                if target.size(-1) == 1:
                    target = target.view(-1)
                else:
                    target = target.argmax(dim=1)
            target = target.to(torch.long)

            data_selected = []
            target_selected = []
            for c in self.nclass_list:
                indices = torch.where(target == c)[0]  # indices for current class
                data_selected.append(data[indices])
                target_selected.append(target[indices])
            # Concatenate all selected data and targets
            self.data.data = torch.cat(data_selected, dim=0).to(self.device)
            self.targets = torch.cat(target_selected, dim=0).to(self.device)

    def parameters(self):
        parameter_list = [self.data]
        return parameter_list

    def class_sample(self, c, max_size=10000):
        target_mask = self.targets == c
        data = self.data[target_mask]
        target = self.targets[target_mask]
        data, target = decode(
            self.decode_type, self.size, data, target, self.factor, bound=max_size
        )
        data, target = subsample(data, target, max_size=max_size)
        return data, target

    def get_syndataLoader(self, args, augment=True):
        train_transform, _ = get_train_transform(
            args.dataset,
            augment=augment,
            size=getattr(args, 'size', 28),
        )
        data_dec = []
        target_dec = []
        for c in self.nclass_list:
            target_mask = self.targets == c
            data = self.data[target_mask].detach()
            target = self.targets[target_mask].detach()
            # data, target = self.decode(data, target)
            data, target = decode(
                self.decode_type, self.size, data, target, self.factor, bound=10000
            )

            data_dec.append(data)
            target_dec.append(target)

        data_dec = torch.cat(data_dec)
        target_dec = torch.cat(target_dec)
        if args.rank == 0:
            print("Decode condensed data: ", data_dec.shape)
        train_dataset = TensorDataset(data_dec, target_dec, train_transform)
        nw = 0 if not augment else args.workers
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=True
        )
        # train_loader = DataLoader(train_dataset,batch_size=int(args.batch_size/args.world_size),sampler=train_sampler,num_workers=nw)
        train_loader = MultiEpochsDataLoader(
            train_dataset,
            batch_size=int(args.batch_size / args.world_size),
            sampler=train_sampler,
            num_workers=nw,
        )
        return train_loader

    def condense(
        self,
        args,
        plotter,
        loader_real,
        aug,
        optim_img,
        model_init,
        model_interval,
        model_final,
        sampling_net=None,
        optim_sampling_net=None,
    ):
        base_loader_real = loader_real
        loader_syn = AsyncLoader(self, args.class_list, 100000, args.device)
        args.cf_loss_func = CFLossFunc(
            alpha_for_loss=args.alpha_for_loss, beta_for_loss=args.beta_for_loss
        )

        # Lazy initialization of loss function (only once)
        if self.match_loss_fn is None:
            self._initialize_loss_function(args, base_loader_real, model_interval)

        # ── 监控工具初始化（严格计时/显存 + 固定周期快照）──────────────────
        enable_eff_stats = bool(getattr(args, "enable_efficiency_stats", True))
        strict_timing = bool(enable_eff_stats and getattr(args, "strict_timing_stats", True))

        def _cuda_sync():
            if not (strict_timing and torch.cuda.is_available()):
                return
            try:
                torch.cuda.synchronize(args.device)
            except Exception:
                torch.cuda.synchronize()

        def _dist_barrier():
            if not (dist.is_available() and dist.is_initialized()):
                return
            if dist.get_backend() == "nccl":
                dist.barrier(device_ids=[int(getattr(args, "local_rank", 0))])
            else:
                dist.barrier()

        control_device = (
            args.device
            if (dist.is_available() and dist.is_initialized() and dist.get_backend() == "nccl" and torch.cuda.is_available())
            else torch.device("cpu")
        )

        memory_tracker = MemoryTracker()
        if enable_eff_stats:
            memory_tracker.reset(args.device, sync=strict_timing)
        _cuda_sync()
        condense_start_time = time.time()

        # 定时保存工具（固定周期，d2_nl 原始目录 + exp-sys 兼容目录双写）
        time_snapshot_format = str(getattr(args, "time_snapshot_format", "both")).lower()
        time_interval_min = float(getattr(args, "time_save_interval_min", 15))
        if time_snapshot_format == "none":
            time_interval_min = 0
        expsys_dir = get_expsys_save_dir(args)  # None 则不双写
        time_hook_kwargs = dict(
            interval_min=time_interval_min,
            save_dir=args.save_dir if args.rank == 0 else None,
            expsys_save_dir=expsys_dir if args.rank == 0 else None,
            logger=args.logger if hasattr(args, "logger") else None,
            device=args.device,
            strict_timing=strict_timing,
            method=getattr(args, "method", "D2NL"),
            ipc=getattr(args, "ipc", None),
            seed=getattr(args, "seed", None),
            config_path=getattr(args, "config_path", None),
            snapshot_format=time_snapshot_format,
        )
        try:
            time_hook = TimeHook(**time_hook_kwargs)
        except TypeError:
            time_hook_kwargs.pop("snapshot_format", None)
            time_hook = TimeHook(**time_hook_kwargs)

        def _save_due_snapshots(iteration):
            due_minutes = time_hook.pop_due_minutes() if args.rank == 0 else []

            if dist.is_available() and dist.is_initialized():
                due_count = torch.tensor([len(due_minutes)], dtype=torch.int32, device=control_device)
                dist.broadcast(due_count, src=0)
                num_due = int(due_count.item())

                for idx in range(num_due):
                    trigger_min = int(due_minutes[idx]) if args.rank == 0 else 0
                    trigger_tensor = torch.tensor([trigger_min], dtype=torch.int32, device=control_device)
                    dist.broadcast(trigger_tensor, src=0)
                    trigger_min = int(trigger_tensor.item())
                    tag = time_hook.build_time_tag(trigger_min, iteration=iteration)

                    snap_data, snap_targets = gather_syn_data_tensors(
                        self.data, self.targets, args, save_iteration=tag
                    )
                    if args.rank == 0:
                        time_hook.save_snapshot(snap_data, snap_targets, tag, iteration=iteration)
            else:
                for trigger_min in due_minutes:
                    tag = time_hook.build_time_tag(trigger_min, iteration=iteration)
                    snap_data, snap_targets = gather_syn_data_tensors(
                        self.data, self.targets, args, save_iteration=tag
                    )
                    if args.rank == 0:
                        time_hook.save_snapshot(snap_data, snap_targets, tag, iteration=iteration)

        # 保存初始合成数据（exp-sys distillation_efficiency t=0 基准点，DDP 全量）
        initial_data, initial_targets = gather_syn_data_tensors(
            self.data, self.targets, args, save_iteration="initial"
        )
        if args.rank == 0:
            time_hook.save_initial(initial_data, initial_targets, iteration=0)

        if args.sampling_net:
            scheduler_sampling_net = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optim_sampling_net, mode="max", factor=0.5, patience=500
            )
        else:
            scheduler_sampling_net = None
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim_img, mode="min", factor=0.5, patience=500
        )
        enable_iter_snapshots = bool(getattr(args, "it_save", []))
        if enable_iter_snapshots:
            gather_save_visualize(self, args)
        if args.local_rank == 0:
            pbar = tqdm(range(1, args.niter))
        for it in range(args.niter):
            model_init, model_final, model_interval = update_feature_extractor(
                args, model_init, model_final, model_interval, a=0, b=1
            )

            self.data.data = torch.clamp(self.data.data, min=0.0, max=1.0)
            match_loss_total, match_grad_mean, calib_loss_total, calib_grad_mean = (
                0,
                0,
                0,
                0,
            )
            match_loss_total, match_grad_mean = compute_match_loss(
                args,
                loader_real=base_loader_real,
                sample_fn=loader_syn.class_sample,
                aug_fn=aug,
                inner_loss_fn=self.match_loss_fn,
                optim_img=optim_img,
                class_list=self.args.class_list,
                timing_tracker=self.timing_tracker,
                model_interval=model_interval,
                data_grad=self.data.grad,
                optim_sampling_net=optim_sampling_net,
                sampling_net =sampling_net
            )
            if args.iter_calib > 0:
                calib_loss_total, calib_grad_mean = compute_calib_loss(
                    sample_fn=loader_syn.class_sample,
                    aug_fn=aug,
                    inter_loss_fn=cailb_loss,
                    optim_img=optim_img,
                    iter_calib=args.iter_calib,
                    class_list=self.args.class_list,
                    timing_tracker=self.timing_tracker,
                    model_final=model_final,
                    calib_weight=args.calib_weight,
                    data_grad=self.data.grad,
                )
            calib_loss_total, match_loss_total, match_grad_mean, calib_grad_mean = (
                sync_distributed_metric(
                    [
                        calib_loss_total,
                        match_loss_total,
                        match_grad_mean,
                        calib_grad_mean,
                    ]
                )
            )
            total_grad_mean = (
                match_grad_mean + calib_grad_mean
                if args.iter_calib > 0
                else match_grad_mean
            )
            current_loss = (
                (match_loss_total + calib_loss_total) / args.nclass
                if args.iter_calib > 0
                else (match_loss_total) / args.nclass
            )
            plotter.update_match_loss(match_loss_total / args.nclass)
            if args.iter_calib > 0:
                plotter.update_calib_loss(calib_loss_total / args.nclass)
            if it % args.it_log == 0:
                dist.barrier()
            if args.local_rank == 0:
                pbar.set_description(f"[Niter {it+1}/{args.niter+1}]")
                pbar.update(1)
            if it % args.it_log == 0 and args.rank == 0:
                timing_stats = self.timing_tracker.report(reset=True)
                current_lr = optim_img.param_groups[0]["lr"]
                plotter.plot_and_save_loss_curve()
                
                # Format match loss with breakdown if enabled
                match_loss_str = loss_factory.format_loss_breakdown(args, match_loss_total / args.nclass)
                
                if args.iter_calib > 0:
                    args.logger(
                        f"\n{get_time()} (Iter {it:3d}) "
                        f"LR: {current_lr:.10f} "
                        f"inter-loss: {calib_loss_total / args.nclass / args.iter_calib:.2f} "
                        f"inner-loss: {match_loss_str} "
                        f"grad-norm: {total_grad_mean / args.nclass:.7f} "
                        f"Timing Stats: {timing_stats}"
                    )
                else:
                    args.logger(
                        f"\n{get_time()} (Iter {it:3d}) "
                        f"LR: {current_lr:.10f} "
                        f"inner-loss: {match_loss_str} "
                        f"grad-norm: {total_grad_mean / args.nclass:.7f} "
                        f"Timing Stats: {timing_stats}"
                    )
            if enable_iter_snapshots and (it + 1) in args.it_save:
                gather_save_visualize(self, args, iteration=it)
            # 定时壁钟快照（固定周期，DDP 全量聚合后仅 rank-0 执行文件 I/O）
            _save_due_snapshots(iteration=it + 1)
            scheduler.step(current_loss)
            if scheduler_sampling_net is not None:
                # Sampling net should monitor the match loss only (maximize it)
                sampling_metric = match_loss_total / args.nclass
                scheduler_sampling_net.step(sampling_metric)

        # ── 蒸馏完成：保存最终产物 + 输出统计 ─────────────────────────────────
        _save_due_snapshots(iteration=args.niter)
        _dist_barrier()
        _cuda_sync()
        total_condense_sec = time.time() - condense_start_time
        peak_memory_mb = (
            memory_tracker.get_peak_mb(args.device, sync=strict_timing)
            if enable_eff_stats
            else 0.0
        )
        total_min = total_condense_sec / 60

        final_data, final_targets = gather_syn_data_tensors(
            self.data, self.targets, args, save_iteration="final"
        )

        if args.rank == 0:
            time_hook.save_final(final_data, final_targets, iteration=args.niter)
            args.logger(
                f"\n{get_time()} [Condenser] Distillation completed."
                f" Total time: {total_min:.1f} min ({total_condense_sec:.1f} s)"
                f" | Peak GPU memory: {peak_memory_mb:.1f} MB"
                f" | strict_timing={strict_timing}"
            )
            # ── 写 stats JSON（与 exp-sys save_results() 格式一致）──────────
            method    = getattr(args, 'method', 'D2NL')
            noise_t   = getattr(args, 'noise_type', 'none')
            noise_r   = getattr(args, 'noise_level', 0.0)
            ipc       = getattr(args, 'ipc', 1)
            lrt_min   = getattr(args, 'lrt_time_min', 0.0)
            stats = {
                "method":          method,
                "dataset":         getattr(args, 'dataset', 'unknown'),
                "noise_type":      noise_t,
                "noise_level":     float(noise_r),
                "noise_rate":      float(noise_r),
                "ipc":             ipc,
                "total_time":      round(float(total_condense_sec), 3),
                "total_time_min":  round(total_min, 3),
                "peak_memory_mb":  round(peak_memory_mb, 1),
                "lrt_time_min":    round(lrt_min, 3),
                "condense_time_min": round(total_min, 3),
                "efficiency_stats_enabled": enable_eff_stats,
                "strict_timing_stats_enabled": strict_timing,
                "timing_mode": "cuda_synchronize_strict" if strict_timing else "wall_clock",
            }
            if strict_timing:
                stats.update(
                    {
                        "time_seconds_strict": round(float(total_condense_sec), 4),
                        "time_hours_strict": round(float(total_condense_sec) / 3600.0, 6),
                        "peak_vram_mb_strict": round(float(peak_memory_mb), 1),
                    }
                )
            rate_str = f"{float(noise_r):.1f}" if float(noise_r) == int(float(noise_r)) else str(float(noise_r))
            noise_tag = "clean" if str(noise_t).lower() in ("none", "clean") else f"{noise_t}_r{rate_str}"
            json_name = f"stats_{method}_{noise_tag}_ipc{ipc}.json"
            # 写本地目录
            os.makedirs(args.save_dir, exist_ok=True)
            with open(os.path.join(args.save_dir, json_name), "w") as fp:
                json.dump(stats, fp, indent=2)
            # 双写 exp-sys 兼容目录
            expsys_dir_stats = get_expsys_save_dir(args)
            if expsys_dir_stats:
                os.makedirs(expsys_dir_stats, exist_ok=True)
                with open(os.path.join(expsys_dir_stats, json_name), "w") as fp:
                    json.dump(stats, fp, indent=2)


    def _initialize_loss_function(self, args, loader_real, model):
        """
        Initialize loss function with lazy initialization for Wasserstein.
        Only rank 0 prints configuration.
        """
        if dist.get_rank() == 0:
            self.logger("\n" + "=" * 80)
            self.logger("Initializing Matching Loss Function...")
        
        # Check if Wasserstein is in loss types
        loss_types = loss_factory.parse_dis_metrics(args)

        # Get combined loss function
        self.match_loss_fn = loss_factory.get_combined_loss_fn(args)
        
        # Print loss configuration summary
        if dist.get_rank() == 0:
            config_summary = loss_factory.get_loss_config_summary(args)
            self.logger(config_summary)
        
        # Synchronize all ranks after loss function initialization
        if dist.is_initialized():
            print(f"[Rank {dist.get_rank()}] Loss function initialized, waiting at barrier", flush=True)
            dist.barrier()
            print(f"[Rank {dist.get_rank()}] All ranks completed loss function initialization", flush=True)

    def evaluate(self, args, syndataloader, val_loader):
        """评估合成数据集，与 exp-sys runner_downstream 输出格式完全一致。

        使用固定种子列表（args.eval_seeds，默认 "42,1024,2048,3407,8888"）
        替代原 val_repeat，每个种子保存一个 .pth 模型（Mode3 CAM/t-SNE 使用）。
        """
        _eval_mem = MemoryTracker()
        _eval_mem.reset(args.device)
        _eval_start = time.time()

        if args.rank == 0:
            args.logger("======================Start Evaluation ======================")

        # 解析种子列表（与 exp-sys runner_downstream 默认值一致）
        raw_seeds = getattr(args, 'eval_seeds', '42,1024,2048,3407,8888')
        if isinstance(raw_seeds, str):
            seeds = [int(s.strip().strip("'\"")) for s in raw_seeds.split(',') if s.strip()]
        elif isinstance(raw_seeds, (list, tuple)):
            seeds = [int(s) for s in raw_seeds]
        else:
            seeds = [int(raw_seeds)]

        # 与 exp-sys 参数名对齐：若传入 eval_epochs，则覆盖 evaluation_epochs
        if getattr(args, 'eval_epochs', None) is not None:
            try:
                args.evaluation_epochs = int(getattr(args, 'eval_epochs'))
            except Exception:
                pass

        # 确定评估架构（支持逗号分隔多架构）
        arch_raw = getattr(args, 'eval_arch', getattr(args, 'net_type', 'convnet'))
        arch_list = [a.strip() for a in str(arch_raw).split(',') if a.strip()]
        metrics_mode = str(getattr(args, 'eval_metrics', 'full')).lower()
        if metrics_mode in ('accuracy', 'acc'):
            metrics_mode = 'acc_only'
        if metrics_mode not in ('full', 'acc_only'):
            metrics_mode = 'full'
        save_weights = bool(getattr(args, 'eval_save_weights', True))

        expsys_dir = get_expsys_save_dir(args)

        for arch_name in arch_list:
            export_arch_name = resolve_expsys_arch_name(arch_name)
            pth_arch_name = export_arch_name or arch_name
            results = []
            metrics_keys = ('accuracy',) if metrics_mode == 'acc_only' else ('accuracy', 'sensitivity', 'specificity', 'f1_score')
            metrics_all = {k: [] for k in metrics_keys}
            all_best_acc = -1.0
            best_model_path_local = None
            best_model_path_expsys = None

            if args.rank == 0:
                args.logger(f"\n{'='*60}\n[Evaluate] Architecture: {arch_name}  Seeds: {seeds}\n{'='*60}")
                if export_arch_name is None:
                    args.logger(
                        f"[WARN] Architecture '{arch_name}' is not exp-sys canonical; "
                        "the generated .pth files will keep the local name and cannot be "
                        "loaded by exp-sys CAM without a manual adapter."
                    )
                elif export_arch_name != arch_name:
                    args.logger(f"[Evaluate] Normalized export arch name: {arch_name} -> {export_arch_name}")

            # 评估时临时替换 net_type 为当前架构
            orig_net_type = getattr(args, 'net_type', arch_name)
            args.net_type = arch_name

            # 本地 eval 目录
            eval_dir_local = os.path.join(args.save_dir, "eval")
            os.makedirs(eval_dir_local, exist_ok=True)
            eval_dir_expsys = os.path.join(expsys_dir, "eval") if expsys_dir else None
            if eval_dir_expsys:
                os.makedirs(eval_dir_expsys, exist_ok=True)

            for i, seed in enumerate(seeds):
                if args.rank == 0:
                    args.logger(
                        f"=== Seed {seed} ({i+1}/{len(seeds)}) — arch={arch_name} ==="
                    )

                # 在模型初始化之前设置随机种子，确保不同 seed 产生不同的初始权重
                import random as _random
                import numpy as _np
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                _np.random.seed(seed)
                _random.seed(seed)

                model = build_eval_model(
                    arch_name,
                    args.nch,
                    args.nclass,
                    args.size,
                    norm_type=args.norm_type,
                    depth=args.depth,
                    width=args.width,
                    dataset=args.dataset,
                    logger=args.logger,
                ).to(args.device)

                # .pth 保存路径（双写）
                pth_name  = f"model_{pth_arch_name}_seed{seed}.pth"
                save_path = os.path.join(eval_dir_local, pth_name) if save_weights else None
                save_path_expsys = os.path.join(eval_dir_expsys, pth_name) if (eval_dir_expsys and save_weights) else None

                best_acc, acc, seed_metrics = evaluate_syn_data(
                    args, model, syndataloader, val_loader,
                    seed=seed, save_path=save_path, logger=args.logger,
                )

                # 双写 .pth 到 exp-sys 目录（若启用 expsys_results_dir）
                if save_path_expsys and save_path:
                    try:
                        import shutil as _shutil
                        _shutil.copy2(save_path, save_path_expsys)
                    except Exception:
                        pass

                seed_acc = float(seed_metrics.get('accuracy', float(best_acc) / 100.0))
                results.append(seed_acc)
                for _mk in metrics_all:
                    metrics_all[_mk].append(float(seed_metrics.get(_mk, seed_acc)))

                if seed_acc > all_best_acc:
                    all_best_acc = seed_acc
                    best_model_path_local = save_path
                    best_model_path_expsys = save_path_expsys or save_path

                if args.rank == 0:
                    args.logger(
                        f"Seed {seed} => Best Acc: {best_acc:.1f}, Last Acc: {acc:.1f}\n"
                    )

            # 恢复原 net_type
            args.net_type = orig_net_type

            mean_result = np.mean(results)
            std_result  = np.std(results)
            if args.rank == 0:
                args.logger("=" * 50)
                args.logger(f"[{arch_name}] Evaluation Complete:")
                args.logger(f"  Mean Accuracy : {mean_result:.3f}")
                args.logger(f"  Std Deviation : {std_result:.3f}")
                args.logger(f"  Per-seed      : {[f'{x:.3f}' for x in results]}")
                for _mk in metrics_all:
                    if metrics_all[_mk]:
                        args.logger(f"  {_mk.capitalize()} mean : {np.mean(metrics_all[_mk]):.4f}")
                args.logger("=" * 50)

                # ── 构建所有 4-metric 的 mean/std/all ──
                _metrics_summary = {}
                for _mk in metrics_keys:
                    _vals = metrics_all.get(_mk, [])
                    _metrics_summary[_mk] = {
                        "mean": float(np.mean(_vals)) if _vals else 0.0,
                        "std":  float(np.std(_vals))  if _vals else 0.0,
                    }
                # accuracy 强制与 results 列表一致（0-1 scale）
                _metrics_summary["accuracy"] = {
                    "mean": float(mean_result),
                    "std":  float(std_result),
                }

                # ── 保存 eval_summary_{arch}.json（canonical 架构会同步使用 exp-sys 命名）──
                eval_summary = {
                    "arch":    arch_name,
                    "cam_export_arch": export_arch_name,
                    "epochs":  getattr(args, 'evaluation_epochs', 0),
                    "seeds":   seeds,
                    "fast_mode": metrics_mode == 'acc_only',
                    "metrics": _metrics_summary,
                    "best_accuracy": float(all_best_acc if all_best_acc >= 0 else mean_result),
                    "best_model_path": best_model_path_local if save_weights else None,
                    "metrics_mode": metrics_mode,
                    "save_weights": save_weights,
                }
                json_name = f"eval_summary_{pth_arch_name}.json"

                with open(os.path.join(eval_dir_local, json_name), "w") as fp:
                    json.dump(eval_summary, fp, indent=2)

                if eval_dir_expsys:
                    eval_summary_expsys = dict(eval_summary)
                    eval_summary_expsys["best_model_path"] = best_model_path_expsys if save_weights else None
                    with open(os.path.join(eval_dir_expsys, json_name), "w") as fp:
                        json.dump(eval_summary_expsys, fp, indent=2)
                    args.logger(
                        f"{get_time()} [Evaluate] eval_summary JSON dual-written to {eval_dir_expsys}/"
                    )

        # ── 写入评估阶段整体 time/memory 统计（arch 维度汇总）──
        if args.rank == 0:
            _eval_total_sec = time.time() - _eval_start
            _eval_peak_mb   = _eval_mem.get_peak(args.device)
            args.logger(
                f"{get_time()} [Evaluate] Total time: {_eval_total_sec/60:.2f} min  "
                f"Peak GPU memory: {_eval_peak_mb:.1f} MB"
            )
            _method    = getattr(args, 'method', 'unknown')
            _noise_t   = getattr(args, 'noise_type', 'none')
            _rate      = getattr(args, 'noise_rate', 0)
            _ipc       = getattr(args, 'ipc', 0)
            _arch_tag  = '_'.join(arch_list)
            stats_eval = {
                "method":         _method,
                "phase":          "evaluate",
                "dataset":        getattr(args, 'dataset', ''),
                "noise_type":     _noise_t,
                "noise_level":    _rate,
                "ipc":            _ipc,
                "archs":          arch_list,
                "metrics_mode":   metrics_mode,
                "save_weights":   save_weights,
                "total_time_min": round(_eval_total_sec / 60, 4),
                "peak_memory_mb": round(_eval_peak_mb, 2),
            }
            _stats_path = os.path.join(
                args.save_dir,
                f"stats_eval_{_method}_{_noise_t}_r{_rate}_{_arch_tag}.json"
            )
            with open(_stats_path, "w") as _fp:
                json.dump(stats_eval, _fp, indent=2)
            args.logger(f"{get_time()} [Evaluate] Stats saved → {_stats_path}")
    

    def continue_learning(self, args, syndataloader, val_loader):
        if args.rank == 0:
            args.logger("Start Continue Learning ......... :D ")
        mean_result_list = []
        std_result_list = []
        results = []
        all_best_acc = 0
        step_classes = len(self.nclass_list) // args.steps

        all_classes = list(range(self.nclass))
        for current_step in range(1, args.step + 1):
            classes_seen = random.sample(all_classes, current_step * step_classes)
            def get_loader_step(classes_seen, val_loader):
                val_data, val_targets = [], []

                for data, target in val_loader:
                    mask = torch.tensor(
                        [t.item() in classes_seen for t in target], device=target.device
                    )
                    val_data.append(data[mask])
                    val_targets.append(target[mask])

                val_data = torch.cat(val_data)
                val_targets = torch.cat(val_targets)

                val_dataset_step = TensorDataset(val_data, val_targets)
                val_loader_step = DataLoader(val_dataset_step, batch_size=128, shuffle=False)
                return val_loader_step

            val_loader_step = get_loader_step(classes_seen, val_loader)
            syndataloader = get_loader_step(classes_seen, syndataloader)
            for i in range(args.val_repeat):
                args.logger(
                    f"======================Repeat {i+1}/{args.val_repeat} Starting =================================================================="
                )
                model = define_model(
                    args.dataset,
                    args.norm_type,
                    args.net_type,
                    args.nch,
                    args.depth,
                    args.width,
                    args.nclass,
                    args.logger,
                    args.size,
                ).to(args.device)
                best_acc, acc, _ = evaluate_syn_data(
                    args, model, syndataloader, val_loader_step, logger=args.logger
                )
                if all_best_acc < best_acc:
                    all_best_acc = best_acc
                results.append(best_acc)
                if args.rank == 0:
                    args.logger(
                        f"Step {current_step},Repeat {i+1}/{args.val_repeat} => The Best Evaluation Acc: {all_best_acc:.1f} The Last Evaluation Acc :{acc:.1f} \n"
                    )
            mean_result = np.mean(results)
            std_result = np.std(results)
            mean_result_list.append(mean_result)
            std_result_list.append(std_result)
        if args.rank == 0:
            args.logger("=" * 50)
            args.logger(
                f"All result: {[f'Step {i} Acc: {x:.3f}' for i, x in enumerate(mean_result_list)]}"
            )
            args.logger("=" * 50)
