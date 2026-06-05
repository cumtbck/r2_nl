import torch
import torchvision.datasets as datasets
from data.dataset_statistics import IMG_EXTENSIONS, STDS, MEANS


class Data:
    def __init__(self, X_train, Y_train):
        self.X_train = X_train
        self.Y_train = Y_train

        self.n_pool = len(X_train)

    def get_class_data(self, c):
        idxs = torch.arange(self.n_pool)
        idxs_c = torch.where(self.Y_train[idxs] == c)
        idxs = idxs[idxs_c[0]]
        dst_train = Dataset(self.X_train[idxs], self.Y_train[idxs])
        trainloader = torch.utils.data.DataLoader(
            dst_train, batch_size=256, shuffle=False, num_workers=0
        )
        return idxs, trainloader


class Dataset(torch.utils.data.Dataset):
    def __init__(self, images, labels):
        # images: NxCxHxW tensor
        self.images = images.float()
        self.targets = labels

    def __getitem__(self, index):
        sample = self.images[index]
        target = self.targets[index]
        return sample, target

    def __len__(self):
        return self.images.shape[0]


class TensorDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, transform=None):
        # images: NxCxHxW tensor
        # 确保张量在CPU上，避免多进程CUDA错误
        self.images = images.detach().float().cpu()
        self.targets = labels.detach().cpu()
        self.transform = transform

    def __getitem__(self, index):
        sample = self.images[index]
        if self.transform != None:
            sample = self.transform(sample)

        target = self.targets[index]
        return sample, target

    def __len__(self):
        return self.images.shape[0]


