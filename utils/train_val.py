import time
import torch
import numpy as np
from utils.experiment_tracker import AverageMeter, accuracy
from utils.mix_cut_up import random_indices, rand_bbox
from utils.ddp import sync_distributed_metric
import torch.nn.functional as F


def train_epoch(
    args, train_loader, model, criterion, optimizer, epoch, aug=None, mixup="cut"
):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top3 = AverageMeter()
    model.train()
    end = time.time()
    for i, data in enumerate(train_loader):
        # 确保我们获取正确的图像和标签，无论数据加载器返回什么
        if isinstance(data, (list, tuple)):
            if len(data) == 4:  # COVID19数据集返回4个值 (img, target, softlabel, index)
                input, target = data[0], data[1]
            elif len(data) == 2:  # 标准数据集返回2个值 (img, target)
                input, target = data
            else:
                print(f"警告: 数据加载器返回了意外数量的值: {len(data)}")
                continue
        else:
            print(f"警告: 数据加载器返回了意外的数据类型: {type(data)}")
            continue
        
        # 确保数据类型正确，并移动到GPU
        input = input.float().cuda(non_blocking=True)
        target = target.long().cuda(non_blocking=True)

        data_time.update(time.time() - end)

        if aug is not None:
            with torch.no_grad():
                input = aug(input)
        r = np.random.rand(1)
        if r < args.mix_p and mixup == "cut":
            lam = np.random.beta(args.beta, args.beta)
            rand_index = random_indices(target, nclass=args.nclass)
            target_b = target[rand_index]
            bbx1, bby1, bbx2, bby2 = rand_bbox(input.size(), lam)
            input[:, :, bbx1:bbx2, bby1:bby2] = input[
                rand_index, :, bbx1:bbx2, bby1:bby2
            ] # N*C*H*W
            ratio = 1 - (
                (bbx2 - bbx1) * (bby2 - bby1) / (input.size()[-1] * input.size()[-2])
            )
            output = model(input)
            loss = criterion(output, target) * ratio + criterion(output, target_b) * (
                1.0 - ratio
            )
        else:
            output = model(input)
            loss = criterion(output, target)
        acc1, acc3 = accuracy(output.data, target, topk=(1, 3))

        losses.update(loss.item(), input.size(0))
        top1.update(acc1.item(), input.size(0))
        top3.update(acc3.item(), input.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

    return sync_distributed_metric([top1.avg, top3.avg, losses.avg])


def get_softlabel(img, teacher_model, target=None):
    # Get the soft labels
    softlabel = teacher_model(img).detach()  # [n, class]

    # If target is None, directly return the soft labels
    if target is None:
        return softlabel

    # Get the predicted class for each sample in the soft labels
    predicted = torch.argmax(softlabel, dim=1)  # [n]

    # Find the indices of misclassified samples
    incorrect_indices = predicted != target  # [n], True indicates misclassified samples

    # Replace the misclassified parts with the correct labels
    # Initialize the soft labels to all zeros
    corrected_softlabel = softlabel.clone()
    corrected_softlabel[incorrect_indices] = (
        0  # Set all class probabilities to 0 for misclassified samples
    )
    corrected_softlabel[incorrect_indices, target[incorrect_indices]] = (
        1  # Set the correct class probability to 1
    )

    return corrected_softlabel


def train_epoch_softlabel(
    args,
    train_loader,
    model,
    teacher_model,
    criterion,
    optimizer,
    epoch,
    aug=None,
    mixup="cut",
):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top3 = AverageMeter()
    model.train()
    end = time.time()
    teacher_model.eval()
    model.train()
    for i, data in enumerate(train_loader):
        # 确保我们获取正确的图像和标签，无论数据加载器返回什么
        if isinstance(data, (list, tuple)):
            if len(data) == 4:  # COVID19数据集返回4个值 (img, target, softlabel, index)
                input, target = data[0], data[1]
            elif len(data) == 2:  # 标准数据集返回2个值 (img, target)
                input, target = data
            else:
                print(f"警告: 数据加载器返回了意外数量的值: {len(data)}")
                continue
        else:
            print(f"警告: 数据加载器返回了意外的数据类型: {type(data)}")
            continue
        
        # 确保数据类型正确，并移动到GPU
        input = input.float().cuda(non_blocking=True)
        target = target.long().cuda(non_blocking=True)
        with torch.no_grad():
            soft_label = get_softlabel(input, teacher_model, target).detach()
        data_time.update(time.time() - end)

        if aug is not None:
            with torch.no_grad():
                input = aug(input)
        r = np.random.rand(1)
        if r < args.mix_p and mixup == "cut":
            lam = np.random.beta(args.beta, args.beta)
            rand_index = random_indices(target, nclass=args.nclass)
            target_b = target[rand_index]
            bbx1, bby1, bbx2, bby2 = rand_bbox(input.size(), lam)
            input[:, :, bbx1:bbx2, bby1:bby2] = input[
                rand_index, :, bbx1:bbx2, bby1:bby2
            ]
            ratio = 1 - (
                (bbx2 - bbx1) * (bby2 - bby1) / (input.size()[-1] * input.size()[-2])
            )
            output = model(input)
            loss = criterion(output, soft_label) * ratio + criterion(
                output, soft_label[rand_index, :]
            ) * (1.0 - ratio)
        else:
            output = model(input)
            loss = criterion(output, soft_label)
        acc1, acc3 = accuracy(output.data, target, topk=(1, 3))
        losses.update(loss.item(), input.size(0))
        top1.update(acc1.item(), input.size(0))
        top3.update(acc3.item(), input.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

    return sync_distributed_metric([top1.avg, top3.avg, losses.avg])


def train_epoch_hybrid_label(
    args,
    train_loader,
    model,
    teacher_model,
    criterion_soft,
    criterion_hard,
    optimizer,
    epoch,
    aug=None,
    mixup="cut",
):
    """
    Hybrid training with smooth transition between soft and hard labels.
    Uses weighted combination: L = alpha * L_soft + (1-alpha) * L_hard
    where alpha decays from 1.0 to soft_hard_mix_weight over epochs.
    """
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top3 = AverageMeter()
    model.train()
    end = time.time()
    teacher_model.eval()
    
    # Calculate soft/hard loss mixing weight with transition
    total_epochs = args.evaluation_epochs
    target_weight = getattr(args, 'soft_hard_mix_weight', 0.5)
    
    # Linear decay: alpha goes from 1.0 to target_weight
    if getattr(args, 'soft_hard_transition_mode', 'linear') == 'linear':
        alpha = 1.0 - (1.0 - target_weight) * (epoch / total_epochs)
    elif args.soft_hard_transition_mode == 'cosine':
        # Cosine annealing for smoother transition
        import math
        alpha = target_weight + (1.0 - target_weight) * 0.5 * (1 + math.cos(math.pi * epoch / total_epochs))
    else:
        alpha = target_weight
    
    alpha = max(0.0, min(1.0, alpha))  # Clamp to [0, 1]
    
    for i, data in enumerate(train_loader):
        # Parse data
        if isinstance(data, (list, tuple)):
            if len(data) == 4:
                input, target = data[0], data[1]
            elif len(data) == 2:
                input, target = data
            else:
                continue
        else:
            continue
        
        input = input.float().cuda(non_blocking=True)
        target = target.long().cuda(non_blocking=True)
        
        # Get soft labels from teacher
        with torch.no_grad():
            soft_label = get_softlabel(input, teacher_model, target).detach()
        
        data_time.update(time.time() - end)
        
        # Apply augmentation
        if aug is not None:
            with torch.no_grad():
                input = aug(input)
        
        # CutMix/Mixup
        r = np.random.rand(1)
        if r < args.mix_p and mixup == "cut":
            lam = np.random.beta(args.beta, args.beta)
            rand_index = random_indices(target, nclass=args.nclass)
            target_b = target[rand_index]
            bbx1, bby1, bbx2, bby2 = rand_bbox(input.size(), lam)
            input[:, :, bbx1:bbx2, bby1:bby2] = input[
                rand_index, :, bbx1:bbx2, bby1:bby2
            ]
            ratio = 1 - (
                (bbx2 - bbx1) * (bby2 - bby1) / (input.size()[-1] * input.size()[-2])
            )
            output = model(input)
            
            # Soft loss component
            loss_soft = criterion_soft(output, soft_label) * ratio + criterion_soft(
                output, soft_label[rand_index, :]
            ) * (1.0 - ratio)
            
            # Hard loss component
            loss_hard = criterion_hard(output, target) * ratio + criterion_hard(
                output, target_b
            ) * (1.0 - ratio)
            
            # Combined loss
            loss = alpha * loss_soft + (1.0 - alpha) * loss_hard
        else:
            output = model(input)
            loss_soft = criterion_soft(output, soft_label)
            loss_hard = criterion_hard(output, target)
            loss = alpha * loss_soft + (1.0 - alpha) * loss_hard
        
        acc1, acc3 = accuracy(output.data, target, topk=(1, 3))
        losses.update(loss.item(), input.size(0))
        top1.update(acc1.item(), input.size(0))
        top3.update(acc3.item(), input.size(0))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        batch_time.update(time.time() - end)
        end = time.time()
    
    return sync_distributed_metric([top1.avg, top3.avg, losses.avg])


def validate(val_loader, model, criterion):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top3 = AverageMeter()
    model.eval()
    end = time.time()
    
    for i, data in enumerate(val_loader):
        # 确保我们获取正确的图像和标签，无论数据加载器返回什么
        if isinstance(data, (list, tuple)):
            if len(data) == 4:  # COVID19数据集返回4个值 (img, target, softlabel, index)
                input, target = data[0], data[1]
            elif len(data) == 2:  # 标准数据集返回2个值 (img, target)
                input, target = data
            else:
                print(f"警告: 数据加载器返回了意外数量的值: {len(data)}")
                continue
        else:
            print(f"警告: 数据加载器返回了意外的数据类型: {type(data)}")
            continue
        
        # 确保数据类型正确，并移动到GPU
        input = input.float().cuda()
        target = target.long().cuda()
        output = model(input)
        loss = criterion(output, target)
        acc1, acc3 = accuracy(output.data, target, topk=(1, 3))


        losses.update(loss.item(), input.size(0))

        top1.update(acc1.item(), input.size(0))
        top3.update(acc3.item(), input.size(0))
        
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    return sync_distributed_metric([top1.avg, top3.avg, losses.avg])
