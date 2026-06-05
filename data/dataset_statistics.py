
# Values borrowed from https://github.com/VICO-UoE/DatasetCondensation/blob/master/utils.py

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')

MEANS = {}
STDS = {}

# COVID-19 chest X-ray (grayscale, 112x112)
MEANS['covid'] = [0.5095]
STDS['covid'] = [0.2512]

# PathMNIST (RGB, 28x28 default) - from medmnist/exp-sys get_dataset_info
MEANS['pathmnist'] = [0.7406, 0.5331, 0.7059]
STDS['pathmnist'] = [0.1282, 0.1686, 0.1391]

# PathMNIST (RGB, 224x224) - same normalization, higher resolution
MEANS['pathmnist_224'] = [0.7406, 0.5331, 0.7059]
STDS['pathmnist_224'] = [0.1282, 0.1686, 0.1391]

