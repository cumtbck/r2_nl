import os
import numpy as np
import matplotlib
# Use Agg backend for headless environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Optional


def plot_confusion_matrix(cm: np.ndarray,
                          class_names: Optional[List[str]] = None,
                          normalize: bool = True,
                          title: str = 'Confusion Matrix',
                          cmap: str = 'Blues',
                          save_path: Optional[str] = None):
    """Plot and optionally save a confusion matrix heatmap.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix (shape: [n_class, n_class]). Rows=true labels, Cols=predicted.
    class_names : list[str], optional
        Names for each class index. If None, indices will be used.
    normalize : bool
        If True, row-normalize to show per-class recall distribution.
    title : str
        Figure title.
    cmap : str
        Matplotlib colormap.
    save_path : str, optional
        Path to save the figure (PNG). If None, figure is returned but not saved.
    """
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError('Confusion matrix must be square (n_class x n_class).')
    cm_plot = cm.astype(float)
    if normalize:
        row_sums = cm_plot.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm_plot = cm_plot / row_sums
    n_class = cm.shape[0]
    if class_names is None or len(class_names) != n_class:
        class_names = [str(i) for i in range(n_class)]

    fig, ax = plt.subplots(figsize=(max(6, n_class * 0.6), max(5, n_class * 0.6)))
    im = ax.imshow(cm_plot, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(xticks=np.arange(n_class),
           yticks=np.arange(n_class),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel='True label',
           xlabel='Predicted label',
           title=title)

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    fmt = '.2f' if normalize else 'd'
    thresh = cm_plot.max() / 2.0 if cm_plot.size > 0 else 0

    for i in range(n_class):
        for j in range(n_class):
            value = cm_plot[i, j]
            txt = format(value, fmt)
            ax.text(j, i, txt,
                    ha='center', va='center',
                    color='white' if value > thresh else 'black', fontsize=8)

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
    else:
        return fig, ax


def plot_train_val_curves(history: dict, save_path: Optional[str] = None, title_prefix: Optional[str] = None):
    """Plot training and validation curves for accuracy and loss.

    Parameters
    ----------
    history : dict
        Dictionary containing per-epoch lists. Expected keys (any subset):
        - 'epoch' : list of epoch indices
        - 'train_top1' : list of train top1 accuracy
        - 'train_top3' : list of train top3 accuracy
        - 'train_loss' : list of train loss
        - 'val_top1' : list of val top1 accuracy
        - 'val_top3' : list of val top3 accuracy
        - 'val_loss' : list of val loss
    save_path : str, optional
        Path to save the generated PNG. If None, returns fig, ax.
    title_prefix : str, optional
        Optional prefix for the figure title.
    """
    import matplotlib.pyplot as plt
    epochs = history.get('epoch', list(range(1, len(history.get('train_top1', history.get('val_top1', []))) + 1)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy subplot
    ax_acc = axes[0]
    if 'train_top1' in history:
        ax_acc.plot(epochs, history['train_top1'], label='Train Top1', marker='o')
    if 'train_top3' in history:
        ax_acc.plot(epochs, history['train_top3'], label='Train Top3', marker='o')
    if 'val_top1' in history:
        ax_acc.plot(epochs, history['val_top1'], label='Val Top1', marker='x')
    if 'val_top3' in history:
        ax_acc.plot(epochs, history['val_top3'], label='Val Top3', marker='x')
    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.set_title((title_prefix + ' ') if title_prefix else '' + 'Accuracy')
    ax_acc.grid(True)
    ax_acc.legend()

    # Loss subplot
    ax_loss = axes[1]
    if 'train_loss' in history:
        ax_loss.plot(epochs, history['train_loss'], label='Train Loss', marker='o')
    if 'val_loss' in history:
        ax_loss.plot(epochs, history['val_loss'], label='Val Loss', marker='x')
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss')
    ax_loss.set_title((title_prefix + ' ') if title_prefix else '' + 'Loss')
    ax_loss.grid(True)
    ax_loss.legend()

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        return None
    else:
        return fig, axes
