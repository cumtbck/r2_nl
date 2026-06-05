def main_worker(args):
    import time as _time
    args.class_list = distribute_class(args.nclass,args.debug)

    plotter = get_plotter(args)

    # 记录 LRT 标签修复的等效时间（包含数据加载 + LR 标签修复）
    _lrt_start = _time.time()
    loader_real,_ = get_loader(args)
    args.lrt_time_min = (_time.time() - _lrt_start) / 60


    aug, _ = diffaug(args)
    
    condenser = Condenser(args, nclass_list=args.class_list, nchannel=args.nch, hs=args.size, ws=args.size, device='cuda')
    for local_rank in range(args.local_world_size):
        if  args.local_rank == local_rank:
            condenser.load_condensed_data(loader_real, init_type=args.init,load_path=args.load_path)
            print(f"============RANK:{dist.get_rank()}====LOCAL_RANK {local_rank} Loaded Condensed Data==========================")
        dist.barrier()

    optim_img = get_optimizer(optimizer=args.optimizer, parameters=condenser.parameters(),lr=args.lr_img, mom_img=args.mom_img,weight_decay=args.weight_decay,logger=args.logger)

    # 先构建特征提取器以推断实际的特征维度
    model_init, model_interval, model_final = get_feature_extractor(args)
    if args.sampling_net:
        net_name = getattr(args, 'net_type', None) or getattr(args, 'network', '')
        net_name = net_name.lower() if isinstance(net_name, str) else ''
        depth = getattr(args, 'depth', None)
        width = getattr(args, 'width', None)

        feature_dim = 2048  # safe fallback
        try:
            if 'convnet' in net_name:
                # ConvNet: 通常内部基宽 = 128 * width (与模型构造保持一致)
                w = float(width) if width is not None else 1.0
                feature_dim = int(128 * w)
            elif net_name.startswith('resnet_ap') or (net_name.startswith('resnet') and 'ap' in net_name):
                d = int(depth) if depth is not None else 50
                feature_dim = 2048 if d >= 50 else 512
            elif net_name.startswith('resnet'):
                d = int(depth) if depth is not None else 50
                feature_dim = 2048 if d >= 50 else 512
            elif 'densenet' in net_name:
                feature_dim = 1024  # DenseNet121 默认输出
            elif 'efficient' in net_name:
                feature_dim = 1280  # EfficientNet-B0 输出维度
        except Exception as e:
            print(f"[WARN] feature_dim 推断异常 {e}，使用回退值 2048")


        if dist.get_rank() == 0:
            print(f"[INFO] SamplingNet config: net_type(YAML)={getattr(args,'net_type', None)}, args.network={getattr(args,'network', None)}, depth={depth}, width={width}, feature_dim={feature_dim}")

        print(f"[INFO] Initializing SampleNet with feature_dim={feature_dim} for network='{net_name}'")
        sampling_net = SampleNet(t_batchsize=args.num_freqs, feature_dim=feature_dim).to(args.device)
        optim_sampling_net = get_optimizer(optimizer="adamw", parameters=sampling_net.parameters(),lr=args.lr_sampling_net, mom_img=args.mom_img,weight_decay=args.weight_decay,logger=args.logger)
    else:
        sampling_net = None
        optim_sampling_net = None
    condenser.condense(args,plotter,loader_real,aug,optim_img,model_init,model_interval,model_final,sampling_net,optim_sampling_net)

    dist.destroy_process_group()



if __name__ == '__main__':
    import sys
    import os
    import torch
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from utils.diffaug import diffaug
    import torch.distributed as dist
    from  utils.ddp import distribute_class
    from  utils.utils import get_plotter,get_optimizer,get_loader,get_feature_extractor
    from utils.init_script import init_script
    import argparse
    from argsprocessor.args import ArgsProcessor
    from condenser.Condenser import Condenser
    from NCFM.SampleNet import SampleNet

    parser = argparse.ArgumentParser(description='Configuration parser')
    parser.add_argument('--debug',dest='debug',action='store_true',help='When dataset is very large , you should get it')
    parser.add_argument('--config_path', type=str, required=True, help='Path to the YAML configuration file')
    parser.add_argument('--run_mode',type=str,choices=['Condense', 'Evaluation',"Pretrain"],default='Condense',help='Condense or Evaluation')
    parser.add_argument('-a','--aug_type',type=str,default='color_crop_cutout',help='augmentation strategy for condensation matching objective')
    parser.add_argument('--init',type=str,default='mix',choices=['random', 'noise', 'mix', 'load'],help='condensed data initialization type')
    parser.add_argument('--load_path',type=str,default=None,help="Path to load the synset")
    parser.add_argument('--gpu', type=str, default = "0",required=True, help='GPUs to use, e.g., "0,1,2,3"') 
    parser.add_argument('-i', '--ipc', type=int, default=1,required=True, help='number of condensed data per class')
    parser.add_argument('--tf32', action='store_true',default=True,help='Enable TF32')
    parser.add_argument('--sampling_net', action='store_true',default=False,help='Enable sampling_net')
    parser.add_argument('--n_gpus', default=1, help="num of GPUS to use", type=int)
    parser.add_argument('--network', default='ensemble_robust', help="network architecture", type=str)
    parser.add_argument('--noise_type', default='none', help='noisy type', type=str)
    parser.add_argument('--noise_level', default=0.0, help='noisy level', type=float)
    parser.add_argument('--noise_csv', type=str, default=None,
                        help='Use external noisy/cleaned labels CSV (exp-sys cleaned/adjusted).')
    parser.add_argument('--noise_csv_key_col', type=str, default='sample_key',
                        help='CSV key column for alignment (default: sample_key).')
    parser.add_argument('--noise_csv_label_col', type=str, default='label_noisy',
                        help='CSV label column (default: label_noisy).')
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
                        help='exp-sys 结果根目录，设置后 d2_nl 产物会同时双写到该目录下（exp-sys Mode 4 可直接加载）')
    parser.add_argument('--time_save_interval_min', type=int, default=0,
                        help='固定周期保存合成数据集的时间间隔（分钟），<=0 表示禁用周期快照')
    parser.add_argument('--time_snapshot_format', type=str, default='both',
                        choices=['both', 'd2nl', 'expsys', 'none'],
                        help='时间快照命名格式：both=双写(T* 与 t*)，d2nl=仅 T*，expsys=仅 t*，none=禁用时间快照')
    parser.add_argument('--iter_save_interval', type=int, default=0,
                        help='按迭代保存 data_{it}.pt 的间隔；<=0 表示禁用该类保存')
    parser.add_argument('--save_syn_images', dest='save_syn_images', action='store_true', default=False,
                        help='保存合成图像到 images/（默认开启）')
    parser.add_argument('--no_save_syn_images', dest='save_syn_images', action='store_false',
                        help='不保存合成图像')
    parser.add_argument('--enable_efficiency_stats', dest='enable_efficiency_stats', action='store_true', default=False,
                        help='启用时间/显存统计')
    parser.add_argument('--disable_efficiency_stats', dest='enable_efficiency_stats', action='store_false',
                        help='禁用时间/显存统计')
    parser.add_argument('--enable_strict_timing_stats', dest='strict_timing_stats', action='store_true', default=False,
                        help='启用严格统计（计时边界 cuda synchronize）')
    parser.add_argument('--disable_strict_timing_stats', dest='strict_timing_stats', action='store_false',
                        help='禁用严格统计，退化为 wall-clock')
    parser.add_argument('--method', type=str, default='D2NL',
                        help='exp-sys 目录结构中使用的方法名称')
    parser.add_argument('--eval_seeds', type=str, default='42,1024,2048,3407,8888',
                        help='评估随机种子列表（逗号分隔），与 exp-sys runner_downstream 默认值一致')
    parser.add_argument('--eval_arch', type=str, default='ConvNet',
                        help='评估网络架构（逗号分隔多个）；exp-sys 精确名称（ConvNet/ConvIN/SimpleCNN/AlexNet/VGG11/ResNet18）可直接生成 CAM 兼容文件名，d2nl 本地别名仅保留本地命名')
    parser.add_argument('--eval_metrics', type=str, default='full',
                        help='评估指标模式：full / acc_only（仅准确率）')
    parser.add_argument('--eval_save_weights', dest='eval_save_weights', action='store_true', default=True,
                        help='评估阶段保存每个 seed 的模型权重（默认开启）')
    parser.add_argument('--no_eval_save_weights', dest='eval_save_weights', action='store_false',
                        help='评估阶段不保存模型权重')
    args = parser.parse_args()
    args_processor = ArgsProcessor(args.config_path)

    args = args_processor.add_args_from_yaml(args)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    init_script(args)

    main_worker(args)
