#!/usr/bin/env python3
"""
Export per-class samples from a synthetic dataset (.pt).

Supports:
  1) Direct synset path: --synset_path
  2) Resolve from exp-sys style results dir:
     {expsys_results_dir}/{method}/{dataset}/{noise_type}_{rate}/ipc{ipc}/synth_data_final.pt

Outputs a single composite PNG by default, with one sample per class and labels
rendered under each panel.
"""

import argparse
import math
import os
import random
import textwrap
import sys
from typing import Tuple

import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure d2_nl root is on sys.path for local imports (data.*)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _rate_str(rate: float) -> str:
    rate_f = float(rate)
    return f"{rate_f:.1f}" if rate_f == int(rate_f) else str(rate_f)


def _resolve_synset_path(args) -> str:
    if args.synset_path:
        return args.synset_path

    if not args.expsys_results_dir:
        raise ValueError("Need --synset_path or --expsys_results_dir to locate synset.")
    if not args.dataset:
        raise ValueError("Need --dataset when resolving from --expsys_results_dir.")

    noise_type = (args.noise_type or "none").strip().lower()
    rate_str = _rate_str(args.noise_level)
    noise_tag = "clean" if noise_type in ("none", "clean") else f"{noise_type}_{rate_str}"

    syn_dir = os.path.join(
        args.expsys_results_dir,
        args.method,
        args.dataset,
        noise_tag,
        f"ipc{args.ipc}",
    )
    return os.path.join(syn_dir, args.synset_name)


def _load_synset(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        data = torch.load(path, map_location="cpu")
    if isinstance(data, (list, tuple)) and len(data) == 2:
        images, labels = data
    elif isinstance(data, dict):
        if "image_syn" in data:
            images = data["image_syn"]
        elif "images" in data:
            images = data["images"]
        else:
            images = None

        if "label_syn" in data:
            labels = data["label_syn"]
        elif "labels" in data:
            labels = data["labels"]
        else:
            labels = None
    else:
        raise ValueError(f"Unsupported synset format at {path}")
    if images is None or labels is None:
        raise ValueError(f"Missing image/label tensors in {path}")
    return images, labels


def _normalize_synset_tensors(images: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize common d2_nl / exp-sys synset layouts to flat per-sample tensors.

    Supported layouts:
      - Flat:  images [N, C, H, W], labels [N]
      - Grouped by class/ipc: images [K, IPC, C, H, W], labels [K, IPC]
      - One-hot-ish labels: labels [N, num_classes] -> argmax to [N]
    """
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)

    # Grouped layout: [class, ipc, C, H, W] + [class, ipc]
    if images.ndim == 5 and labels.ndim == 2 and tuple(images.shape[:2]) == tuple(labels.shape):
        images = images.reshape(-1, *images.shape[2:])
        labels = labels.reshape(-1)

    # One-hot / soft labels with per-sample rows.
    elif labels.ndim == 2 and labels.shape[0] == images.shape[0] and labels.shape[1] > 1:
        labels = labels.argmax(dim=1)

    # Column-vector labels.
    elif labels.ndim > 1 and labels.shape[-1] == 1:
        labels = labels.view(-1)

    else:
        labels = labels.view(-1)

    if images.ndim == 5:
        # Best-effort flatten for any remaining grouped layout.
        images = images.reshape(-1, *images.shape[-3:])

    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Synset tensor size mismatch after normalization: images N={images.shape[0]}, labels N={labels.shape[0]}"
        )

    return images, labels


def _debug_print_synset_state(images: torch.Tensor, labels: torch.Tensor, title: str):
    unique_labels, counts = torch.unique(labels.view(-1), return_counts=True)
    count_pairs = [f"{int(lbl)}:{int(cnt)}" for lbl, cnt in zip(unique_labels.tolist(), counts.tolist())]
    print(
        f"[DEBUG] {title}: images.shape={tuple(images.shape)}, images.ndim={images.ndim}, "
        f"labels.shape={tuple(labels.shape)}, labels.ndim={labels.ndim}, "
        f"unique_labels={len(unique_labels)}, label_counts={{" + ", ".join(count_pairs) + "}}"
    )


def _debug_print_selection(cls, idxs, sel, class_name):
    idxs_list = idxs[:10].tolist()
    sel_list = sel.tolist()
    print(
        f"[DEBUG] class={int(cls)} name={class_name} total_in_class={int(idxs.numel())} "
        f"candidate_indices_head={idxs_list} selected_indices={sel_list}"
    )


def _denormalize(img: torch.Tensor, dataset: str) -> torch.Tensor:
    from data.dataset_statistics import MEANS, STDS

    key = dataset.lower()
    if key not in MEANS or key not in STDS:
        raise ValueError(f"Unknown dataset '{dataset}' for unnormalize; known: {list(MEANS.keys())}")

    mean = torch.tensor(MEANS[key]).view(-1, 1, 1)
    std = torch.tensor(STDS[key]).view(-1, 1, 1)
    if img.shape[0] != mean.shape[0]:
        raise ValueError(f"Channel mismatch: image C={img.shape[0]}, mean C={mean.shape[0]}")
    return img * std + mean


def _infer_unnormalize_dataset(img: torch.Tensor, requested_dataset: str | None = None) -> str:
    """Infer a dataset name suitable for unnormalization from channel count.

    If the user explicitly provides a dataset, prefer it. Otherwise fall back to
    a channel-based guess so direct synset imports work without extra flags.
    """
    dataset = (requested_dataset or "").strip().lower()
    if dataset:
        return dataset

    if img.shape[0] == 1:
        return "covid"
    if img.shape[0] == 3:
        return "pathmnist"

    raise ValueError(
        f"Cannot infer dataset for unnormalization from channel count C={img.shape[0]}. "
        "Please pass --dataset explicitly."
    )


def _extract_factor_representative(img: torch.Tensor, factor: int, tile: str = "first") -> torch.Tensor:
    """Extract one representative tile from a factor x factor montage image.

    This is for synthetic tensors where a single class sample may be stored as a
    tiled visualization (for example, factor=4 -> 4x4 tiles). If the image does
    not look like a montage, it is returned unchanged.
    """
    factor = int(factor or 1)
    if factor <= 1:
        return img
    if img.ndim != 3:
        return img

    channels, height, width = img.shape
    if height < factor or width < factor:
        return img
    if height % factor != 0 or width % factor != 0:
        return img

    tile_h = height // factor
    tile_w = width // factor

    if tile == "center":
        row = factor // 2
        col = factor // 2
    else:
        row = 0
        col = 0

    return img[:, row * tile_h:(row + 1) * tile_h, col * tile_w:(col + 1) * tile_w]


def _select_indices(idxs: torch.Tensor, max_per_class: int, selection: str) -> torch.Tensor:
    if max_per_class <= 0:
        return idxs[:0]
    if selection == "random":
        perm = torch.randperm(len(idxs))[:max_per_class]
        return idxs[perm]
    return idxs[:max_per_class]


def _select_single_index(idxs: torch.Tensor, selection: str) -> torch.Tensor:
    """Return exactly one index for a class, independent of how many samples it has."""
    if idxs.numel() == 0:
        return idxs[:0]
    if selection == "random":
        chosen = torch.randint(0, len(idxs), (1,))
        return idxs[chosen]
    return idxs[:1]


def _resolve_class_names(args, class_indices):
    raw_names = getattr(args, "class_names", None)
    if raw_names:
        names = [item.strip() for item in raw_names.split(",") if item.strip()]
        if len(names) != len(class_indices):
            raise ValueError(
                f"--class_names expects {len(class_indices)} names, got {len(names)}"
            )
        return names

    dataset = (getattr(args, "dataset", None) or "").strip().lower()
    if dataset == "covid":
        from data.covid import ClassSpecificCOVID19

        if len(class_indices) == len(ClassSpecificCOVID19.classes):
            return list(ClassSpecificCOVID19.classes)

    if dataset in ("pathmnist", "pathmnist_224"):
        from data.pathmnist import PATHMNIST_CLASSES

        if len(class_indices) == len(PATHMNIST_CLASSES):
            return list(PATHMNIST_CLASSES)

    if len(class_indices) == 4:
        from data.covid import ClassSpecificCOVID19

        return list(ClassSpecificCOVID19.classes)

    if len(class_indices) == 9:
        from data.pathmnist import PATHMNIST_CLASSES

        return list(PATHMNIST_CLASSES)

    return [f"class_{idx}" for idx in class_indices]


def _tensor_to_display_image(img: torch.Tensor):
    if img.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(img.shape)}")
    arr = img.detach().cpu().float().clamp(0.0, 1.0)
    if arr.shape[0] == 1:
        return arr.squeeze(0).numpy(), "gray"
    return arr.permute(1, 2, 0).numpy(), None


def _save_composite_png(images_by_class, class_names, out_path: str, ncols: int = 2):
    n_items = len(images_by_class)
    if n_items == 0:
        raise ValueError("No class images available for composite export")

    ncols = max(1, int(ncols))
    nrows = int(math.ceil(n_items / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 4.8))

    if n_items == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax in axes[n_items:]:
        ax.axis("off")

    for ax, (class_idx, img), class_name in zip(axes, images_by_class, class_names):
        display_img, cmap = _tensor_to_display_image(img)
        ax.imshow(display_img, cmap=cmap)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
        wrapped = textwrap.fill(str(class_name), width=18)
        ax.text(
            0.5,
            -0.10,
            wrapped,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=12,
        )
        ax.set_title(f"class {class_idx}", fontsize=10, pad=6)

    fig.subplots_adjust(wspace=0.05, hspace=0.35, bottom=0.08)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Export a composite sample grid from a d2_nl synset")
    parser.add_argument("--synset_path", type=str, default=None, help="Path to synth_data_final.pt")
    parser.add_argument("--expsys_results_dir", type=str, default=None,
                        help="exp-sys results root for resolving synset path")
    parser.add_argument("--method", type=str, default="D2NL", help="Method name (for expsys path)")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name (for expsys path)")
    parser.add_argument("--noise_type", type=str, default="none", help="Noise type (for expsys path)")
    parser.add_argument("--noise_level", type=float, default=0.0, help="Noise rate (for expsys path)")
    parser.add_argument("--ipc", type=int, default=10, help="IPC (for expsys path)")
    parser.add_argument("--synset_name", type=str, default="synth_data_final.pt",
                        help="Synset filename under exp-sys results dir")

    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for the composite image")
    parser.add_argument("--output_name", type=str, default="synset_composite.png",
                        help="Output filename for the composite image")
    parser.add_argument("--class_names", type=str, default=None,
                        help="Comma-separated class names for the bottom labels")
    parser.add_argument("--selection", type=str, default="first", choices=["first", "random"],
                        help="Which single sample to use per class")
    parser.add_argument("--factor", type=int, default=4,
                        help="If a saved tensor is a factor x factor montage, extract one tile as the class representative")
    parser.add_argument("--factor_tile", type=str, default="first", choices=["first", "center"],
                        help="Which tile to use when --factor > 1")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (for random selection)")
    parser.add_argument("--unnormalize", action="store_true",
                        help="Denormalize using dataset statistics before saving")
    parser.add_argument("--debug", action="store_true",
                        help="Print synset layout, label counts, and selected sample indices")

    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    syn_path = _resolve_synset_path(args)
    if not os.path.exists(syn_path):
        raise FileNotFoundError(f"Synset not found: {syn_path}")

    images, labels = _load_synset(syn_path)
    if args.debug:
        _debug_print_synset_state(images, labels, "raw-loaded")
    images, labels = _normalize_synset_tensors(images, labels)
    if args.debug:
        _debug_print_synset_state(images, labels, "normalized")
    labels = labels.long().view(-1)
    images = images.detach().cpu()

    out_dir = args.output_dir or os.path.join(os.path.dirname(syn_path), "synset_samples")
    os.makedirs(out_dir, exist_ok=True)

    if args.debug:
        print(f"[DEBUG] syn_path={syn_path}")
        print(f"[DEBUG] out_dir={out_dir}")

    classes = sorted(labels.unique().tolist())
    class_names = _resolve_class_names(args, classes)

    if args.debug:
        print(f"[DEBUG] classes={classes}")
        print(f"[DEBUG] resolved_class_names={class_names}")
        print(f"[DEBUG] num_classes={len(classes)}")

    images_by_class = []
    selected_class_names = []
    for cls in classes:
        idxs = torch.nonzero(labels == cls, as_tuple=False).view(-1)
        if idxs.numel() == 0:
            continue
        sel = _select_single_index(idxs, args.selection)
        if sel.numel() == 0:
            continue
        if args.debug:
            _debug_print_selection(cls, idxs, sel, class_names[classes.index(cls)])
        img = images[int(sel[0].item())]
        if int(args.factor) > 1:
            representative = _extract_factor_representative(img, int(args.factor), tile=args.factor_tile)
            if args.debug and representative.shape != img.shape:
                print(
                    f"[DEBUG] class={int(cls)} factor={int(args.factor)} tile={args.factor_tile} "
                    f"cropped_rep_shape={tuple(representative.shape)} from {tuple(img.shape)}"
                )
            img = representative
        if args.unnormalize:
            norm_dataset = _infer_unnormalize_dataset(img, args.dataset)
            if args.debug:
                print(
                    f"[DEBUG] class={int(cls)} unnormalize_dataset={norm_dataset} "
                    f"image_channels={int(img.shape[0])}"
                )
            img = _denormalize(img, norm_dataset)
        images_by_class.append((cls, torch.clamp(img, 0.0, 1.0)))
        selected_class_names.append(class_names[classes.index(cls)])

    if not images_by_class:
        raise ValueError("No images selected for export")

    if args.debug:
        print(f"[DEBUG] selected_panels={len(images_by_class)}")
        print(f"[DEBUG] final_output_panels={[(int(cls), name) for (cls, _), name in zip(images_by_class, selected_class_names)]}")

    out_path = os.path.join(out_dir, args.output_name)
    _save_composite_png(images_by_class, selected_class_names, out_path, ncols=2)

    print(f"[export_synset_samples] Saved composite image to {out_path}")


if __name__ == "__main__":
    main()
