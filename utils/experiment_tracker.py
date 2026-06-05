import copy
import torch
import numpy as np
import os
import time
import json
from datetime import datetime
import matplotlib

import torch.distributed as dist

matplotlib.use("Agg")
__all__ = ["Compose", "Lighting", "ColorJitter", "TimeHook", "MemoryTracker"]
import matplotlib.pyplot as plt


class TimingTracker:
    def __init__(self, logger):
        self.print = logger
        self.timing_stats = {"data": 0, "aug": 0, "loss": 0, "backward": 0}

    def start_step(self):
        self.step_start_time = time.time()

    def record(self, phase):
        current_time = time.time()
        self.timing_stats[phase] += current_time - self.step_start_time
        self.step_start_time = current_time

    def report(self, reset=True):
        total_time = sum(self.timing_stats.values())
        summary = ", ".join(
            f"{key}:{value:.2f}s({value / total_time * 100:.1f}%)"
            for key, value in self.timing_stats.items()
        )
        if reset:
            self.reset_stats()
        return summary

    def reset_stats(self):
        self.timing_stats = {key: 0 for key in self.timing_stats}


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))

    return res


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Logger:
    def __init__(self, path):
        self.logger = open(os.path.abspath(os.path.join(path, "print.log")), "w")

    def __call__(self, string, end="\n", print_=True):
        if print_:
            print("{}".format(string), end=end)
            if end == "\n":
                self.logger.write("{}\n".format(string))
            else:
                self.logger.write("{} ".format(string))
            self.logger.flush()


def get_time():
    return str(time.strftime("[%Y-%m-%d %H:%M:%S]", time.localtime()))


class LossPlotter:
    def __init__(
        self,
        save_path,
        filename_pattern,
        dataset,
        ipc,
        dis_metrics,
        optimizer_info,
        ncfd_distribution="gussian",
    ):
        """
        Initializes the LossPlotter with paths, dataset details, and optimizer settings.
        """
        self.save_path = save_path
        self.filename_pattern = filename_pattern
        self.dataset = dataset
        self.ipc = ipc
        self.dis_metrics = dis_metrics
        self.ncfd_distribution = ncfd_distribution
        self.optimizer_info = optimizer_info

        # Initialize tracking lists for sigma values and loss/accuracy data
        self.sigma_history = []
        self.loss_match_data = []
        self.loss_calib_data = []
        self.acc_data = {}

        # Create the save directory if it doesn't exist
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

    def _get_optimizer_str(self):
        """Generates a string representing the optimizer information."""
        opt_type = self.optimizer_info["type"].upper()
        lr = self.optimizer_info["lr"]
        if opt_type in ["ADAM", "ADAMW"]:
            return f"{opt_type}(lr={lr:.4f}, wd={self.optimizer_info['weight_decay']})"
        return f"{opt_type}(lr={lr:.4f})"

    def update_sigma(self, sigma):
        """
        Updates the sigma history with the new sigma value.

        Parameters:
        sigma : np.ndarray or torch.Tensor
            The sigma value for the current iteration.
        """
        self.sigma_history.append(sigma)

    def update_match_loss(self, loss):
        """
        Updates the match loss data.

        Parameters:
        loss : torch.Tensor
            The loss value for the current iteration.
        """
        self.loss_match_data.append(loss)

    def update_calib_loss(self, loss):
        """
        Updates the calibration loss data.

        Parameters:
        loss : torch.Tensor
            The calibration loss value for the current iteration.
        """
        self.loss_calib_data.append(loss)

    def plot_and_save_loss_curve(self):
        """
        Plots and saves the loss and accuracy trends.
        """
        # Check if there is any data to plot
        has_loss_data = len(self.loss_match_data) > 0
        has_calib_data = len(self.loss_calib_data) > 0
        has_acc_data = len(self.acc_data) > 0

        if not has_loss_data and not has_acc_data and not has_calib_data:
            print("No loss or accuracy data to plot.")
            return

        # Create a figure and axis for plotting
        fig, ax1 = plt.subplots(figsize=(8, 5))

        # Plot the match loss if available
        if has_loss_data:
            color = "tab:red"
            ax1.set_xlabel("Iteration")
            ax1.set_ylabel("Loss (Match)", color=color)
            ax1.plot(
                range(len(self.loss_match_data)),
                self.loss_match_data,
                linestyle="-",
                color=color,
            )
            ax1.tick_params(axis="y", labelcolor=color)

        # Plot the calibration loss if available
        if has_calib_data:
            color = "tab:green"
            if has_loss_data:
                # If match loss is plotted, use a second y-axis
                ax2 = ax1.twinx()
                ax2.set_ylabel("Loss (Calib)", color=color)
                ax2.plot(
                    range(len(self.loss_calib_data)),
                    self.loss_calib_data,
                    linestyle="-",
                    color=color,
                )
                ax2.tick_params(axis="y", labelcolor=color)
            else:
                # If no match loss, plot calibration loss on the first axis
                ax1.set_ylabel("Loss (Calib)", color=color)
                ax1.plot(
                    range(len(self.loss_calib_data)),
                    self.loss_calib_data,
                    linestyle="-",
                    color=color,
                )
                ax1.tick_params(axis="y", labelcolor=color)

        # Plot the accuracy if available
        if has_acc_data:
            iters = sorted(self.acc_data.keys())
            acc_values = [self.acc_data[it] for it in iters]

            if has_loss_data or has_calib_data:
                # Create a second y-axis for accuracy if loss is also plotted
                ax2 = ax1.twinx()
                color = "tab:blue"
                ax2.set_ylabel("Validation Mean Accuracy", color=color)
                ax2.plot(iters, acc_values, linestyle="--", color=color)
                ax2.tick_params(axis="y", labelcolor=color)
            else:
                # If no loss data, plot accuracy on the first axis
                color = "tab:blue"
                ax1.set_ylabel("Validation Mean Accuracy", color=color)
                ax1.plot(iters, acc_values, linestyle="--", color=color)
                ax1.tick_params(axis="y", labelcolor=color)

        # Set the title of the plot with dataset and optimizer information
        plt.title(
            f"{self.dataset} - IPC {self.ipc} - {self.dis_metrics}\n"
            f"{self.ncfd_distribution.capitalize()} - {self._get_optimizer_str()}"
        )

        fig.tight_layout()

        # Save the plot as a PNG file
        file_name = os.path.join(
            self.save_path, f"{self.filename_pattern}_loss_acc.png"
        )
        plt.savefig(file_name)
        plt.close()


def confusion_matrix(preds, labels, num_classes):
    """
    计算混淆矩阵。
    
    Args:
        preds (np.ndarray or torch.Tensor): 模型预测结果，形状为 (N,).
        labels (np.ndarray or torch.Tensor): 真实标签，形状为 (N,).
        num_classes (int): 类别总数。
        
    Returns:
        np.ndarray: 形状为 (num_classes, num_classes) 的混淆矩阵。
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    # 确保标签在有效范围内
    mask = (labels >= 0) & (labels < num_classes)
    
    # 使用bincount高效计算混淆矩阵
    cm = np.bincount(
        num_classes * labels[mask].astype(int) + preds[mask].astype(int),
        minlength=num_classes**2
    ).reshape(num_classes, num_classes)
    
    return cm


def calculate_macro_metrics(cm):
    """
    根据混淆矩阵计算宏平均精确率、召回率和F1分数。
    
    Args:
        cm (np.ndarray): 混淆矩阵。
        
    Returns:
        dict: 包含宏平均指标的字典。
    """
    # 每类的真正例 (TP) 是对角线上的元素
    tp = np.diag(cm)

    
    # 每类的假正例 (FP) 是该列所有元素之和减去TP
    fp = np.sum(cm, axis=0) - tp
    
    # 每类的假负例 (FN) 是该行所有元素之和减去TP
    fn = np.sum(cm, axis=1) - tp
    
    # 每类的真负例 (TN)
    tn = np.sum(cm) - (tp + fp + fn)

    # 计算每类的精确率和召回率，处理分母为0的情况
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn, dtype=float), where=(tn + fp) != 0)
    
    # 计算每类的F1分数，处理分母为0的情况
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision, dtype=float), where=(precision + recall) != 0)

    # 计算宏平均值
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    macro_specificity = np.mean(specificity)
    
    return {
        'macro_precision': macro_precision * 100,
        'macro_recall': macro_recall * 100,
        'macro_f1': macro_f1 * 100,
        'macro_specificity': macro_specificity * 100
    }


# ──────────────────────────────────────────────────────────────────────────────
# TimeHook — 定时壁钟保存合成数据集（与 exp-sys TimeHook 逻辑对齐）
# ──────────────────────────────────────────────────────────────────────────────

class TimeHook:
    """按固定时间周期快照合成数据，并在蒸馏结束时保存最终版本。

    行为与 exp-sys/core/utils.py 的壁钟触发逻辑对齐：
      - 每经过固定 interval_min 分钟自动触发快照
      - 文件名: synth_data_T{N}min_iter{it}.pt（N 为触发分钟数）
      - 最终产物: synth_data_final.pt
      - 快照格式: [image_syn (CPU Tensor), label_syn (CPU Tensor)]

    支持双写（d2_nl 原目录 + exp-sys 兼容目录），均为 None 时静默跳过。
    """

    def __init__(
        self,
        interval_min=15,
        save_dir=None,
        expsys_save_dir=None,
        logger=None,
        device=None,
        strict_timing=False,
        method=None,
        ipc=None,
        seed=None,
        config_path=None,
        snapshot_format="both",
        **_kwargs,
    ):
        """
        Args:
            interval_min:      固定触发周期（分钟），<=0 时禁用周期快照
            save_dir:          d2_nl 原始保存目录（可 None）
            expsys_save_dir:   exp-sys 兼容目录（可 None）
            logger:            日志函数，签名 logger(str)（可 None）
        """
        self.interval_min = float(interval_min) if interval_min is not None else 15.0
        self.interval_sec = max(0.0, self.interval_min * 60.0)
        self.save_dir = save_dir
        self.expsys_save_dir = expsys_save_dir
        self.logger = logger
        self.device = device
        self.strict_timing = bool(strict_timing and torch.cuda.is_available())
        self.method = method
        self.ipc = ipc
        self.seed = seed
        self.config_path = config_path
        self.world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        fmt = str(snapshot_format or "both").lower()
        if fmt in ("d2", "d2nl", "d2_nl"):
            fmt = "d2nl"
        elif fmt in ("exp", "expsys", "exp_sys"):
            fmt = "expsys"
        elif fmt not in ("both", "d2nl", "expsys", "none"):
            fmt = "both"
        self._snapshot_format = fmt
        self._snapshot_index = 1
        self.start_time = time.time()
        self.next_trigger_sec = self.interval_sec if self.interval_sec > 0 else None

        for d in [save_dir, expsys_save_dir]:
            if d:
                os.makedirs(d, exist_ok=True)

    def reset_timer(self):
        """重置计时器（调用 condense() 前使用）。"""
        self.start_time = time.time()
        self.next_trigger_sec = self.interval_sec if self.interval_sec > 0 else None
        self._snapshot_index = 1

    def pop_due_minutes(self):
        """取出当前已到期的所有触发分钟点（会推进内部指针）。"""
        if self.next_trigger_sec is None:
            return []
        elapsed = time.time() - self.start_time
        due_minutes = []
        while self.next_trigger_sec is not None and elapsed >= self.next_trigger_sec:
            due_minutes.append(int(round(self.next_trigger_sec / 60.0)))
            self.next_trigger_sec += self.interval_sec
        return due_minutes

    @staticmethod
    def build_time_tag(trigger_min, iteration=None):
        """根据触发分钟和迭代号构建快照标签。"""
        return f"T{int(trigger_min)}min" + (
            f"_iter{iteration}" if iteration is not None else ""
        )

    def save_snapshot(self, image_syn, label_syn, tag, iteration=None):
        """按指定标签保存一次快照。"""
        exp_tag = f"t{self._snapshot_index}"
        self._save_snapshot(image_syn, label_syn, tag, iteration=iteration, exp_tag=exp_tag)
        self._snapshot_index += 1

    def check_and_save(self, image_syn, label_syn, iteration=None):
        """兼容接口：检查是否超过触发点，若是则保存快照。

        Args:
            image_syn:  合成图像 Tensor（任意设备，保存时自动 .cpu()）
            label_syn:  合成标签 Tensor（任意设备）
            iteration:  当前蒸馏迭代次数（用于文件名）
        """
        for trigger_min in self.pop_due_minutes():
            tag = self.build_time_tag(trigger_min, iteration=iteration)
            exp_tag = f"t{self._snapshot_index}"
            self._save_snapshot(image_syn, label_syn, tag, iteration=iteration, exp_tag=exp_tag)
            self._snapshot_index += 1

    def save_initial(self, image_syn, label_syn, iteration=None):
        """保存初始合成数据集 synth_data_initial.pt（exp-sys distillation_efficiency t=0 基准）。"""
        self._save_snapshot(image_syn, label_syn, "initial", iteration=iteration)

    def _sync_if_needed(self):
        if not self.strict_timing:
            return
        try:
            torch.cuda.synchronize(self.device) if self.device is not None else torch.cuda.synchronize()
        except Exception:
            torch.cuda.synchronize()

    def _elapsed(self, sync=False):
        if sync:
            self._sync_if_needed()
        return time.time() - self.start_time

    def _build_metadata(self, label_syn, iteration=None, elapsed_override=None):
        elapsed = float(elapsed_override if elapsed_override is not None else self._elapsed(sync=False))
        n_samples = int(label_syn.numel()) if isinstance(label_syn, torch.Tensor) else len(label_syn)
        return {
            'timestamp': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
            'elapsed_wall_time': elapsed,
            'cumulative_gpu_hours': elapsed * float(self.world_size) / 3600.0,
            'step': None if iteration is None else int(iteration),
            'seed': self.seed,
            'n_samples': n_samples,
            'method': self.method,
            'ipc': self.ipc,
            'config_path': self.config_path,
            'timing_mode': 'cuda_synchronize_strict' if self.strict_timing else 'wall_clock',
        }

    def _write_metadata(self, path, metadata):
        try:
            with open(path, 'w') as f:
                json.dump(metadata, f, indent=2)
        except Exception:
            pass

    def _save_snapshot(self, image_syn, label_syn, tag, iteration=None, exp_tag=None):
        # 深拷贝防止 in-place 修改污染已保存快照（与 exp-sys TimeHook 行为一致）
        payload = {
            'image_syn': copy.deepcopy(image_syn.detach().cpu()),
            'label_syn': copy.deepcopy(label_syn.detach().cpu()),
        }
        elapsed_min = self._elapsed(sync=False) / 60.0
        meta = self._build_metadata(label_syn, iteration=iteration, elapsed_override=self._elapsed(sync=self.strict_timing))
        save_d2nl = self._snapshot_format in ("both", "d2nl") or tag in ("initial", "final")
        save_expsys = self._snapshot_format in ("both", "expsys")
        saved_names = []

        # 原始命名（d2_nl 风格）
        if save_d2nl:
            filename = f"synth_data_{tag}.pt"
            meta_name = f"synth_data_{tag}.json"
            for d in [self.save_dir, self.expsys_save_dir]:
                if d:
                    path = os.path.join(d, filename)
                    torch.save(payload, path)
                    self._write_metadata(os.path.join(d, meta_name), meta)
            saved_names.append(filename)

        # exp-sys 命名（t{k} 快照），优先写入 expsys_save_dir；未提供则写入 save_dir
        if save_expsys and exp_tag:
            exp_targets = [self.expsys_save_dir] if self.expsys_save_dir else [self.save_dir]
            exp_filename = f"synth_data_{exp_tag}.pt"
            exp_meta = f"synth_data_{exp_tag}.json"
            for d in exp_targets:
                if d:
                    path = os.path.join(d, exp_filename)
                    torch.save(payload, path)
                    self._write_metadata(os.path.join(d, exp_meta), meta)
            saved_names.append(exp_filename)

        if not saved_names:
            return
        msg = f"{get_time()} [TimeHook] Snapshot saved: {', '.join(saved_names)} (elapsed {elapsed_min:.1f} min)"
        if self.logger:
            self.logger(msg)
        else:
            print(msg)

    def save_final(self, image_syn, label_syn, iteration=None):
        """保存最终合成数据集 synth_data_final.pt（与 exp-sys Mode 4 兼容格式）。"""
        self._save_snapshot(image_syn, label_syn, "final", iteration=iteration)
        total_min = self._elapsed(sync=self.strict_timing) / 60.0

        msg = (
            f"{get_time()} [TimeHook] Final synset saved: synth_data_final.pt "
            f"(total {total_min:.1f} min)"
        )
        if self.logger:
            self.logger(msg)
        else:
            print(msg)


# ──────────────────────────────────────────────────────────────────────────────
# MemoryTracker — DDP-aware 显存峰值统计（与 exp-sys MemoryTracker 逻辑对齐）
# ──────────────────────────────────────────────────────────────────────────────

class MemoryTracker:
    """记录蒸馏过程的 GPU 显存峰值，支持 DDP 全局汇总。

    用法::

        tracker = MemoryTracker()
        tracker.reset(device)          # 蒸馏循环开始前
        # ... 蒸馏 ...
        peak_mb = tracker.get_peak_mb(device)   # 蒸馏结束后
    """

    def __init__(self):
        self._base_mb: float = 0.0

    def reset(self, device=None, sync=False):
        """记录基准显存并重置峰值计数器。

        Args:
            device: torch.device 或字符串，None 时使用当前 CUDA 设备
            sync:   True 时在边界执行 cuda synchronize
        """
        if not torch.cuda.is_available():
            self._base_mb = 0.0
            return
        dev = torch.device(device) if device else torch.device("cuda")
        if sync:
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                torch.cuda.synchronize()
        self._base_mb = torch.cuda.memory_allocated(dev) / 1024 / 1024
        torch.cuda.reset_peak_memory_stats(dev)

    def get_peak_mb(self, device=None, ddp_aware=True, sync=False) -> float:
        """返回蒸馏阶段峰值显存（MB）。

        数值与 exp-sys get_global_peak_memory() 等价：
            global = SUM(base_mb across ranks) + MAX(overhead across ranks)
        在单机单卡时返回本卡 peak。

        Args:
            device:     torch.device 或字符串
            ddp_aware:  True 时通过 all_reduce 汇总各 rank 峰值
            sync:       True 时在读取前执行 cuda synchronize
        Returns:
            单卡等价峰值显存（MB）
        """
        if not torch.cuda.is_available():
            return 0.0
        dev = torch.device(device) if device else torch.device("cuda")
        if sync:
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(dev) / 1024 / 1024
        overhead = max(0.0, peak - self._base_mb)

        if ddp_aware:
            try:
                import torch.distributed as _dist
                if _dist.is_available() and _dist.is_initialized() and _dist.get_world_size() > 1:
                    # SUM(base_mb) + MAX(overhead) — 与 exp-sys 公式一致
                    base_tensor = torch.tensor(self._base_mb, dtype=torch.float32, device=dev)
                    overhead_tensor = torch.tensor(overhead, dtype=torch.float32, device=dev)
                    _dist.all_reduce(base_tensor, op=_dist.ReduceOp.SUM)
                    _dist.all_reduce(overhead_tensor, op=_dist.ReduceOp.MAX)
                    return base_tensor.item() + overhead_tensor.item()
            except Exception:
                pass  # 非 DDP 环境静默降级

        return peak

