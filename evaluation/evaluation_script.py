import torch
import os
import torch.multiprocessing as mp

def setup_cuda_environment():
    """设置CUDA环境"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def main_work(args):
    # 在开始时设置CUDA环境
    setup_cuda_environment()

    _, val_loader = get_loader(args)
    
    synset = Condenser(
        args,
        nclass_list=list(range(0, args.nclass)),
        nchannel=args.nch,
        hs=args.size,
        ws=args.size,
        device="cuda",
    )

    for rank in range(args.world_size):
        if rank == args.rank:
            synset.load_condensed_data(
                loader=None, init_type="load", load_path=args.load_path
            )
        dist.barrier()

    syndataloader = synset.get_syndataLoader(args)

    synset.evaluate(args, syndataloader, val_loader)
    dist.destroy_process_group()


if __name__ == "__main__":
    import os
    import sys

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from utils.utils import get_loader
    from utils.init_script import init_script
    import argparse
    from argsprocessor.args import ArgsProcessor
    from condenser.Condenser import Condenser
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description="Configuration parser")
    parser.add_argument(
        "--debug",
        dest="debug",
        action="store_true",
        help="When dataset is very large , you should get it",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--run_mode",
        type=str,
        choices=["Condense", "Evaluation", "Pretrain"],
        default="Evaluation",
        help="Condense or Evaluation",
    )
    parser.add_argument(
        "--init",
        type=str,
        default="load",
        choices=["random", "noise", "mix", "load"],
        help="condensed data initialization type",
    )
    parser.add_argument(
        "--load_path", type=str, required=True, help="Path to load the synset"
    )
    parser.add_argument(
        "--val_repeat",
        type=int,
        default=3,
        help="The times of validation on syn_dataset Imagenet only 3 times",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        required=True,
        help='GPUs to use, e.g., "0,1,2,3"',
    )
    parser.add_argument(
        "-i", "--ipc", type=int, default=1, help="number of condensed data per class"
    )
    parser.add_argument("--tf32", action="store_true", default=True, help="Enable TF32")
    parser.add_argument(
        "--softlabel",
        dest="softlabel",
        action="store_true",
        help="Use the softlabel to evaluate the dataset",
    )
    parser.add_argument(
        "--kldiv",
        dest="kldiv",
        action="store_true",
        help="Use the kldiv loss to evaluate the dataset",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="The temperature for KLdiv"
    )
    parser.add_argument('--n_gpus', default=2, help="num of GPUS to use", type=int)
    parser.add_argument('--network', default='toynet', help="network architecture", type=str)
    parser.add_argument('--noise_type', default='none', help='noisy type', type=str)
    parser.add_argument('--noise_level', default=0.0, help='noisy level', type=float)
    parser.add_argument('--noise_csv', type=str, default=None,
                        help='Path to CSV with noisy labels (used to align noisy labels and splits)')
    parser.add_argument('--noise_csv_key_col', type=str, default='sample_key',
                        help='CSV key column name for noise_csv (default: sample_key)')
    parser.add_argument('--noise_csv_label_col', type=str, default='label_noisy',
                        help='CSV label column name for noise_csv (default: label_noisy)')
    parser.add_argument(
        '--LR',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='whether to label refurbishment (use --LR / --no-LR)'
    )
    parser.add_argument('--n_epochs', default=180, help="training epoch", type=int)
    parser.add_argument('--epoch_start', default=25, help='epoch start to introduce l_r', type=int)
    parser.add_argument('--epoch_update', default=15, help='epoch start to update labels', type=int)
    parser.add_argument('--epoch_interval', default=10, help="interval for updating A", type=int)
    parser.add_argument('--every_n_epoch', default=10, help='rolling window for estimating f(x)_t', type=int)
    parser.add_argument('--expsys_results_dir', type=str, default=None,
                        help='exp-sys 结果根目录，设置后评估结果会双写')
    parser.add_argument('--method', type=str, default='D2NL',
                        help='exp-sys 目录结构中使用的方法名称')
    parser.add_argument('--eval_seeds', type=str, default='42,1024,2048,3407,8888',
                        help='评估随机种子列表（逗号分隔），与 exp-sys runner_downstream 默认值一致')
    parser.add_argument('--eval_arch', type=str, default='ConvNet',
                        help='评估网络架构（逗号分隔多个）；exp-sys 精确名称可直接生成 CAM 兼容文件名，d2nl 本地别名仅保留本地命名')
    parser.add_argument('--eval_metrics', type=str, default='full',
                        help='评估指标模式：full / acc_only（仅准确率）')
    parser.add_argument('--eval_save_weights', dest='eval_save_weights', action='store_true', default=False,
                        help='评估阶段保存每个 seed 的模型权重（默认开启）')
    parser.add_argument('--no_eval_save_weights', dest='eval_save_weights', action='store_false',
                        help='评估阶段不保存模型权重')
    parser.add_argument('--data_root', type=str, default=None,
                        help='Dataset root directory (absolute path)')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Alias for data_root (maintained for compatibility)')
    args = parser.parse_args()
    # preserve CLI-provided values so they are not overwritten by YAML
    cli_args = argparse.Namespace(**vars(args))
    args_processor = ArgsProcessor(args.config_path)

    args = args_processor.add_args_from_yaml(args)

    # Fields that should respect CLI over YAML
    restore_keys = [
        'ipc',
        'gpu',
        'eval_arch',
        'eval_metrics',
        'data_root',
        'data_path',
        'noise_level',
        'noise_type',
        'noise_csv',
        'noise_csv_key_col',
        'noise_csv_label_col',
        'LR',
    ]
    for k in restore_keys:
        if hasattr(cli_args, k):
            setattr(args, k, getattr(cli_args, k))

    # map legacy data_path to data_root if provided via CLI and not present in YAML
    if getattr(args, 'data_path', None) and not getattr(args, 'data_root', None):
        args.data_root = args.data_path

    # map data_root to data_dir expected by get_loader
    if getattr(args, 'data_root', None) and not getattr(args, 'data_dir', None):
        args.data_dir = args.data_root

    # normalize aliases: "clean" should behave as no synthetic noise
    if str(getattr(args, 'noise_type', 'none')).lower() == 'clean':
        args.noise_type = 'none'
        args.noise_level = 0.0

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    init_script(args)

    main_work(args)
