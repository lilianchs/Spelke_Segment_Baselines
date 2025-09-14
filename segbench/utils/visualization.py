"""Visualization utilities for segmentation results."""
import numpy as np
import matplotlib.pyplot as plt
import h5py
from pathlib import Path
from typing import Optional, Tuple
import matplotlib.patches as mpatches
from matplotlib import cm


def plot_segments_pointseg(data_path: str, out_dir: str) -> None:
    """
    Visualize point-based segmentation results.

    Creates a grid visualization for each image:
    - Row 1: RGB images with point markers
    - Row 2: Ground truth segments
    - Row 3: Predicted segments

    Args:
        data_path: Path to H5 file with results
        out_dir: Directory to save visualizations
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(data_path, 'r') as f:
        for img_key in f.keys():
            img_group = f[img_key]

            # Load data
            rgb = img_group['rgb'][:]

            # Handle different naming conventions
            if 'segment' in img_group:
                gt_masks = img_group['segment'][:]
            else:
                gt_masks = img_group['segments_gt'][:]

            n_segments = gt_masks.shape[0]

            # Create figure
            fig, axes = plt.subplots(3, n_segments, figsize=(4 * n_segments, 12))

            # Handle single segment case
            if n_segments == 1:
                axes = axes.reshape(3, 1)

            for i in range(n_segments):
                # Row 1: RGB image with point
                axes[0, i].imshow(rgb)
                axes[0, i].set_title(f'Input Image {i}')
                axes[0, i].axis('off')

                # Get and plot point if available
                seg_key = f'seg{i}'
                if seg_key in img_group and 'pt0' in img_group[seg_key]:
                    x, y = img_group[seg_key]['pt0']['centroid'][:]
                    axes[0, i].scatter([x], [y], c='red', s=100, marker='x', linewidths=2)

                # Row 2: GT mask
                axes[1, i].imshow(gt_masks[i], cmap='gray')
                axes[1, i].set_title(f'GT Segment {i}')
                axes[1, i].axis('off')

                # Row 3: Predicted mask
                if seg_key in img_group and 'pt0' in img_group[seg_key]:
                    pred_mask = img_group[seg_key]['pt0']['segment'][:]
                    axes[2, i].imshow(pred_mask, cmap='gray')

                    # Add IoU score if available
                    iou = compute_iou(pred_mask, gt_masks[i])
                    axes[2, i].set_title(f'Predicted (IoU: {iou:.3f})')
                else:
                    axes[2, i].imshow(np.zeros_like(gt_masks[i]), cmap='gray')
                    axes[2, i].set_title('Predicted (Missing)')
                axes[2, i].axis('off')

            plt.suptitle(f'Point-based Segmentation: {img_key}', fontsize=16)
            plt.tight_layout(rect=[0, 0, 1, 0.96])

            # Save figure
            out_file = out_dir / f'{img_key}.png'
            fig.savefig(out_file, bbox_inches='tight', dpi=150)
            plt.close(fig)

            print(f"Saved visualization to {out_file}")


def plot_segments_autoseg(data_path: str, out_dir: str) -> None:
    """
    Visualize automatic segmentation results.

    Creates a grid visualization showing matched segments:
    - Row 1: RGB images
    - Row 2: Ground truth segments
    - Row 3: Best matched predicted segments

    Args:
        data_path: Path to H5 file with results
        out_dir: Directory to save visualizations
    """
    from segbench.core.metrics import evaluate_AP_AR_single_image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(data_path, 'r') as f:
        for img_key in f.keys():
            img_group = f[img_key]

            # Load data
            rgb = img_group['rgb'][:]
            gt_masks = img_group['segments_gt'][:]
            pred_masks = img_group['segment'][:].astype(np.uint8)

            # Get optimal assignments
            result = evaluate_AP_AR_single_image(pred_masks, gt_masks)
            gt_inds, pred_inds = result['assignments']
            iou_mat = result['iou_mat']

            n_segments = gt_masks.shape[0]

            # Create figure
            fig, axes = plt.subplots(3, n_segments, figsize=(4 * n_segments, 12))

            # Handle single segment case
            if n_segments == 1:
                axes = axes.reshape(3, 1)

            for i in range(n_segments):
                # Row 1: RGB image
                axes[0, i].imshow(rgb)
                axes[0, i].set_title(f'Input Image')
                axes[0, i].axis('off')

                # Row 2: GT mask
                axes[1, i].imshow(gt_masks[i], cmap='gray')
                axes[1, i].set_title(f'GT Segment {i}')
                axes[1, i].axis('off')

                # Row 3: Best matched predicted mask
                if i in gt_inds:
                    idx = np.where(gt_inds == i)[0][0]
                    pred_idx = pred_inds[idx]
                    axes[2, i].imshow(pred_masks[pred_idx], cmap='gray')

                    # Add IoU score
                    iou = iou_mat[i, pred_idx]
                    axes[2, i].set_title(f'Matched Pred (IoU: {iou:.3f})')
                else:
                    axes[2, i].imshow(np.zeros_like(gt_masks[i]), cmap='gray')
                    axes[2, i].set_title('No Match')
                axes[2, i].axis('off')

            plt.suptitle(f'Automatic Segmentation: {img_key}', fontsize=16)
            plt.tight_layout(rect=[0, 0, 1, 0.96])

            # Save figure
            out_file = out_dir / f'{img_key}.png'
            fig.savefig(out_file, bbox_inches='tight', dpi=150)
            plt.close(fig)

            print(f"Saved visualization to {out_file}")


def plot_comparison(rgb: np.ndarray,
                    gt_masks: np.ndarray,
                    predictions: dict,
                    save_path: Optional[str] = None) -> None:
    """
    Create comparison plot of multiple methods.

    Args:
        rgb: Input RGB image
        gt_masks: Ground truth masks (N, H, W)
        predictions: Dictionary mapping method names to predicted masks
        save_path: Optional path to save figure
    """
    n_methods = len(predictions)
    n_masks = len(gt_masks)

    # Create figure with subplots
    fig, axes = plt.subplots(
        n_methods + 2, n_masks,
        figsize=(3 * n_masks, 3 * (n_methods + 2))
    )

    if n_masks == 1:
        axes = axes.reshape(-1, 1)

    # Row 1: RGB images
    for i in range(n_masks):
        axes[0, i].imshow(rgb)
        axes[0, i].set_title('Input')
        axes[0, i].axis('off')

    # Row 2: Ground truth
    for i in range(n_masks):
        axes[1, i].imshow(gt_masks[i], cmap='gray')
        axes[1, i].set_title('Ground Truth')
        axes[1, i].axis('off')

    # Remaining rows: Predictions from each method
    for row, (method_name, pred_masks) in enumerate(predictions.items(), 2):
        for i in range(n_masks):
            if i < len(pred_masks):
                axes[row, i].imshow(pred_masks[i], cmap='gray')

                # Compute IoU if possible
                iou = compute_iou(pred_masks[i], gt_masks[i])
                axes[row, i].set_title(f'{method_name}\n(IoU: {iou:.3f})')
            else:
                axes[row, i].imshow(np.zeros_like(gt_masks[i]), cmap='gray')
                axes[row, i].set_title(f'{method_name}\n(Missing)')
            axes[row, i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    else:
        plt.show()


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Helper function to compute IoU between two masks."""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        return 0.0

    return intersection / union


def create_overlay(image: np.ndarray,
                   mask: np.ndarray,
                   alpha: float = 0.5,
                   color: Tuple[float, float, float] = (1.0, 0.0, 0.0)) -> np.ndarray:
    """
    Create an overlay of mask on image.

    Args:
        image: RGB image (H, W, 3) normalized to [0, 1]
        mask: Binary mask (H, W)
        alpha: Transparency for overlay
        color: RGB color for mask

    Returns:
        Overlayed image
    """
    # Ensure image is float in [0, 1]
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255

    # Create colored mask
    colored_mask = np.zeros_like(image)
    for i in range(3):
        colored_mask[:, :, i] = mask * color[i]

    # Blend
    overlay = image * (1 - alpha * mask[:, :, np.newaxis]) + colored_mask * alpha

    return np.clip(overlay, 0, 1)