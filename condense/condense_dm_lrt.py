"""
condense_dm_lrt.py — 噪声鲁棒数据集蒸馏（LRT 标签修复 + Distribution Matching）

移植自 DatasetCondensation/main_DM_LRT.py，完全基于 d2_nl 框架重写。
整体流程与 condense_script.py 保持一致（数据加载、LRT 修复、初始化、保存均复用
d2_nl 基础设施），仅蒸馏阶段替换为特征均值匹配（Distribution Matching），
取代 condense_script.py 使用的 NCFM+M3D 方法。

保存格式：[data_tensor, targets_tensor]（与 gather_save_visualize 完全一致），
最终文件 data_final.pt 可直接通过 evaluation_script.py 的 --load_path 加载。

4-GPU 用法:
    torchrun --nproc_per_node=4 condense/condense_dm_lrt.py \\
        --config_path config/ipc10/covid.yaml \\
        --gpu 0,1,2,3 -i 10 \\
        --noise_type asymmetric --noise_level 0.4 --LR \\
        --n_epochs 180 --every_n_epoch 10

单卡调试:
    python condense/condense_dm_lrt.py \\
        --config_path config/ipc1/covid.yaml \\
        --gpu 0 -i 1 \\
        --noise_type uniform --noise_level 0.2 --LR \\
        --n_epochs 5 --every_n_epoch 5

评估（格式与 evaluation_script.py 完全兼容）:
    torchrun --nproc_per_node=2 evaluation/evaluation_script.py \\
        --config_path config/ipc1/covid.yaml \\
        --load_path <save_dir>/distilled_data/data_final.pt \\
        --gpu 0,1 -i 1
"""

import sys
import os
import time
import shutil
import numpy as np
import torch

# ── d2_nl 根目录加入搜索路径 ──────────────────────────────────────────────────
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch.distributed as dist

from utils.diffaug import diffaug
from utils.ddp import distribute_class, gather_save_visualize
from utils.utils import get_plotter, get_optimizer, get_loader, get_feature_extractor, define_model
from utils.init_script import init_script
import argparse
from argsprocessor.args import ArgsProcessor
from condenser.Condenser import Condenser


# ─────────────────────────────────────────────────────────────────────────────
# 工具：最终合成数据集保存（data_final.pt）
# ─────────────────────────────────────────────────────────────────────────────

def _save_final(condenser, args):
    """在所有 rank 间汇总合成数据，由 rank 0 保存为 data_final.pt。

    格式与 gather_save_visualize 完全一致：
        torch.save([data_tensor, targets_tensor], path)
    可直接通过 evaluation_script.py 的 --load_path 参数加载。
    """
    temp_dir = os.path.join(args.save_dir, 'temp_final_data')
    os.makedirs(temp_dir, exist_ok=True)

    # 每个 rank 落盘自己负责的合成数据
    torch.save(
        [condenser.data.detach().cpu(), condenser.targets.cpu()],
        os.path.join(temp_dir, f'temp_rank_{args.rank}_final.pt'),
    )

    # 同步所有 rank
    if dist.is_initialized() and dist.get_backend() == 'nccl':
        dist.barrier(device_ids=[args.local_rank])
    else:
        dist.barrier()

    if args.rank == 0:
        all_data, all_targets = [], []
        for r in range(args.world_size):
            d, t = torch.load(os.path.join(temp_dir, f'temp_rank_{r}_final.pt'))
            all_data.append(d)
            all_targets.append(t)

        all_data    = torch.cat(all_data,    dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        data_dir  = os.path.join(args.save_dir, 'distilled_data')
        os.makedirs(data_dir, exist_ok=True)
        save_path = os.path.join(data_dir, 'data_final.pt')
        torch.save([all_data, all_targets], save_path)

        args.logger(f'[DM] 最终合成数据集已保存至 {save_path}')
        args.logger(f'[DM] data.shape={all_data.shape}  targets.shape={all_targets.shape}')

        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
# 蒸馏阶段：Distribution Matching（特征均值匹配）
# ─────────────────────────────────────────────────────────────────────────────

def run_dm_stage(args, condenser, loader_real, aug,
                 optim_img, model_init, model_interval, model_final):
    """Distribution Matching 蒸馏（class-parallel）。

    每轮随机初始化特征提取网络（DM 假设），对本 rank 负责的类别提取真实/合成
    特征均值并最小化其 L2 距离，梯度仅传入 condenser.data。

    中间检查点通过 gather_save_visualize 保存为 data_{it+1}.pt；
    循环结束后调用 _save_final 保存 data_final.pt（与 evaluation_script.py 兼容）。
    """
    ipc        = args.ipc
    device     = args.device
    my_classes = args.class_list      # distribute_class 已分配给本 rank
    it_save_set = set(args.it_save)   # init_script 根据 iter_save_interval 生成

    # BN 架构需拼接所有类后统一 forward 以保证 BN 统计正确
    use_bn = 'batch' in getattr(args, 'norm_type', '').lower()

    loss_log = []

    if args.rank == 0:
        args.logger(
            f'[DM] 蒸馏开始  ipc={ipc}  niter={args.niter}  '
            f'net={args.net_type}-{args.depth}  '
            f'norm={args.norm_type}  rank_classes={my_classes}'
        )

    for it in range(args.niter + 1):

        # ── 中间检查点保存（不含最后一轮，最后一轮用 _save_final）────────────
        if it in it_save_set and it < args.niter:
            gather_save_visualize(condenser, args, iteration=it)

        if it == args.niter:
            break

        # ── 每轮随机初始化特征提取网络（DM 核心：消除对特定网络的偏好）──────
        net = define_model(
            args.dataset, args.norm_type, args.net_type,
            args.nch, args.depth, args.width, args.nclass,
            args.logger, args.size,
        ).to(device)
        net.eval()
        for p in net.parameters():
            p.requires_grad = False
        embed_fn = net.module.embed if hasattr(net, 'module') else net.embed

        loss = torch.tensor(0.0, device=device)

        if use_bn:
            # BN 网络：拼接所有类后统一 forward，保证 BN batch-statistics 准确
            real_parts, syn_parts = [], []
            for local_c_idx, c in enumerate(my_classes):
                img_real, _ = loader_real.class_sample(c, args.batch_real)
                img_syn     = condenser.data[local_c_idx * ipc:(local_c_idx + 1) * ipc]
                real_parts.append(img_real)
                syn_parts.append(img_syn)

            real_cat = torch.cat(real_parts, dim=0)
            syn_cat  = torch.cat(syn_parts,  dim=0)

            if args.dsa:
                seed = int(time.time() * 1000) % 100000
                real_cat = aug(real_cat.detach(), seed=seed)
                syn_cat  = aug(syn_cat,           seed=seed)

            feat_real = embed_fn(real_cat).detach()
            feat_syn  = embed_fn(syn_cat)

            for local_c_idx in range(len(my_classes)):
                fr = feat_real[local_c_idx * args.batch_real:(local_c_idx + 1) * args.batch_real]
                fs = feat_syn [local_c_idx * ipc            :(local_c_idx + 1) * ipc]
                loss += torch.sum((fr.mean(0) - fs.mean(0)) ** 2)

        else:
            # 非 BN（instance/layer/group/none）：逐类独立 forward
            for local_c_idx, c in enumerate(my_classes):
                img_real, _ = loader_real.class_sample(c, args.batch_real)
                img_syn     = condenser.data[local_c_idx * ipc:(local_c_idx + 1) * ipc]

                if args.dsa:
                    seed = int(time.time() * 1000) % 100000
                    img_real = aug(img_real.detach(), seed=seed)
                    img_syn  = aug(img_syn,           seed=seed)

                feat_real = embed_fn(img_real).detach()
                feat_syn  = embed_fn(img_syn)
                loss += torch.sum((feat_real.mean(0) - feat_syn.mean(0)) ** 2)

        optim_img.zero_grad()
        loss.backward()
        optim_img.step()
        loss_log.append(loss.item())

        if it % args.it_log == 0 and args.rank == 0:
            window = loss_log[-args.it_log:] if len(loss_log) >= args.it_log else loss_log
            args.logger(f'[DM] iter={it:05d}  loss={np.mean(window):.6f}')

    # ── 最终保存 data_final.pt（兼容 evaluation_script.py）──────────────────
    _save_final(condenser, args)


# ─────────────────────────────────────────────────────────────────────────────
# 主流程（结构与 condense_script.py 保持一致，仅蒸馏阶段不同）
# ─────────────────────────────────────────────────────────────────────────────

def main_worker(args):
    import time as _time

    args.class_list = distribute_class(args.nclass, args.debug)

    plotter = get_plotter(args)

    # 记录 LRT 标签修复的等效时间（包含数据加载 + LR 标签修复）
    _lrt_start = _time.time()
    loader_real, _ = get_loader(args)
    args.lrt_time_min = (_time.time() - _lrt_start) / 60

    aug, _ = diffaug(args)

    condenser = Condenser(
        args,
        nclass_list=args.class_list,
        nchannel=args.nch,
        hs=args.size,
        ws=args.size,
        device='cuda',
    )
    for local_rank in range(args.local_world_size):
        if args.local_rank == local_rank:
            condenser.load_condensed_data(
                loader_real, init_type=args.init, load_path=args.load_path
            )
            print(
                f"============RANK:{dist.get_rank()}====LOCAL_RANK {local_rank} "
                f"Loaded Condensed Data=========================="
            )
        dist.barrier()

    optim_img = get_optimizer(
        optimizer=args.optimizer,
        parameters=condenser.parameters(),
        lr=args.lr_img,
        mom_img=args.mom_img,
        weight_decay=args.weight_decay,
        logger=args.logger,
    )

    model_init, model_interval, model_final = get_feature_extractor(args)

    # ── DM 蒸馏阶段（取代 condenser.condense() 中的 NCFM+M3D）──────────────
    run_dm_stage(
        args, condenser, loader_real, aug,
        optim_img, model_init, model_interval, model_final,
    )

    dist.destroy_process_group()


# ─────────────────────────────────────────────────────────────────────────────
# 入口：CLI 参数与 condense_script.py 完全一致（--debug 至 --every_n_epoch）
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Configuration parser')
    parser.add_argument('--debug', dest='debug', action='store_true',
                        help='When dataset is very large , you should get it')
    parser.add_argument('--config_path', type=str, required=True,
                        help='Path to the YAML configuration file')
    parser.add_argument('--run_mode', type=str,
                        choices=['Condense', 'Evaluation', 'Pretrain'],
                        default='Condense', help='Condense or Evaluation')
    parser.add_argument('-a', '--aug_type', type=str, default='color_crop_cutout',
                        help='augmentation strategy for condensation matching objective')
    parser.add_argument('--init', type=str, default='mix',
                        choices=['random', 'noise', 'mix', 'load'],
                        help='condensed data initialization type')
    parser.add_argument('--load_path', type=str, default=None,
                        help='Path to load the synset')
    parser.add_argument('--gpu', type=str, default='0', required=True,
                        help='GPUs to use, e.g., "0,1,2,3"')
    parser.add_argument('-i', '--ipc', type=int, default=1, required=True,
                        help='number of condensed data per class')
    parser.add_argument('--tf32', action='store_true', default=True,
                        help='Enable TF32')
    parser.add_argument('--sampling_net', action='store_true', default=False,
                        help='Enable sampling_net')
    parser.add_argument('--n_gpus', default=4, help='num of GPUS to use', type=int)
    parser.add_argument('--network', default='toynet',
                        help='network architecture', type=str)
    parser.add_argument('--noise_type', default='none',
                        help='noisy type', type=str)
    parser.add_argument('--noise_level', default=0.0,
                        help='noisy level', type=float)
    parser.add_argument('--noise_csv', type=str, default=None,
                        help='Use external noisy/cleaned labels CSV (exp-sys cleaned/adjusted).')
    parser.add_argument('--noise_csv_key_col', type=str, default='sample_key',
                        help='CSV key column for alignment (default: sample_key).')
    parser.add_argument('--noise_csv_label_col', type=str, default='label_noisy',
                        help='CSV label column (default: label_noisy).')
    parser.add_argument('--LR', action=argparse.BooleanOptionalAction, default=False,
                        help='whether to label refurbishment (use --LR / --no-LR)')
    parser.add_argument('--n_epochs', default=180,
                        help='training epoch', type=int)
    parser.add_argument('--epoch_start', default=25,
                        help='epoch start to introduce l_r', type=int)
    parser.add_argument('--epoch_update', default=15,
                        help='epoch start to update labels', type=int)
    parser.add_argument('--epoch_interval', default=10,
                        help='interval for updating A', type=int)
    parser.add_argument('--every_n_epoch', default=10,
                        help='rolling window for estimating f(x)_t', type=int)
    parser.add_argument('--time_save_interval_min', type=int, default=15,
                        help='固定周期保存合成数据集的时间间隔（分钟），<=0 表示禁用周期快照')
    parser.add_argument('--time_snapshot_format', type=str, default='both',
                        choices=['both', 'd2nl', 'expsys', 'none'],
                        help='时间快照命名格式：both=双写(T* 与 t*)，d2nl=仅 T*，expsys=仅 t*，none=禁用时间快照')
    parser.add_argument('--iter_save_interval', type=int, default=1000,
                        help='按迭代保存 data_{it}.pt 的间隔；<=0 表示禁用该类保存')
    parser.add_argument('--save_syn_images', dest='save_syn_images', action='store_true', default=True,
                        help='保存合成图像到 images/（默认开启）')
    parser.add_argument('--no_save_syn_images', dest='save_syn_images', action='store_false',
                        help='不保存合成图像')

    args = parser.parse_args()
    args_processor = ArgsProcessor(args.config_path)
    args = args_processor.add_args_from_yaml(args)

    # ── COVID-19 固定字段（YAML 未覆盖时的回退值）────────────────────────────
    args.dataset  = getattr(args, 'dataset',  'covid')
    args.nclass   = getattr(args, 'nclass',   4)
    args.nch      = getattr(args, 'nch',      1)
    args.size     = getattr(args, 'size',     112)
    args.run_mode = 'Condense'
    # ClassSpecificLRTCorrector 读取 args.lr；YAML 中对应 train.lr（=0.01）
    if not hasattr(args, 'lr'):
        args.lr = 1e-3

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    init_script(args)

    main_worker(args)
