import numpy as np
import json
import h5py
from scipy.optimize import linear_sum_assignment
from typing import Dict, Tuple, List


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        return 0.0

    return intersection / union


def evaluate_AP_AR_single_image(pred_masks: np.ndarray,
                                gt_masks: np.ndarray,
                                iou_thresholds: np.ndarray = None) -> Dict:
    """
    Evaluate Average Precision and Recall for a single image with unknown correspondence.

    Args:
        pred_masks: Predicted masks (N_pred, H, W)
        gt_masks: Ground truth masks (N_gt, H, W)
        iou_thresholds: IoU thresholds for evaluation

    Returns: metrics dictionary
    """
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 0.96, 0.05)

    n_pred = len(pred_masks)
    n_gt = len(gt_masks)

    if n_pred == 0 or n_gt == 0:
        return {
            'AP': 0.0,
            'AR': 0.0,
            'iou_mat': np.zeros((n_gt, n_pred)),
            'assignments': ([], []),
            'thresholds': iou_thresholds,
            'precisions': 0.0,
            'recalls': 0.0,
            'f1s': 0.0
        }

    # Compute IoU matrix
    iou_mat = np.zeros((n_gt, n_pred))
    for i in range(n_gt):
        for j in range(n_pred):
            iou_mat[i, j] = compute_iou(gt_masks[i], pred_masks[j])

    # Hungarian matching for optimal assignment
    gt_indices, pred_indices = linear_sum_assignment(iou_mat, maximize=True)

    # Compute metrics at each threshold
    precisions = []
    recalls = []

    for thresh in iou_thresholds:
        # True positives: matched pairs above threshold
        tp = 0
        for gt_idx, pred_idx in zip(gt_indices, pred_indices):
            if iou_mat[gt_idx, pred_idx] >= thresh:
                tp += 1

        # False positives: unmatched predictions
        fp = n_pred - len(pred_indices)

        # False negatives: unmatched ground truths + matched below threshold
        fn = n_gt - tp

        # Precision and recall
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)

    # Average metrics
    ap = np.mean(precisions)
    ar = np.mean(recalls)

    # F1 score
    f1s = []
    for p, r in zip(precisions, recalls):
        if p + r > 0:
            f1s.append(2 * p * r / (p + r))
        else:
            f1s.append(0)

    return {
        'AP': ap,
        'AR': ar,
        'iou_mat': iou_mat,
        'assignments': (gt_indices, pred_indices),
        'thresholds': iou_thresholds,
        'precisions': precisions,
        'recalls': recalls,
        'f1s': np.mean(f1s)
    }


def evaluate_AP_AR_known_correspondence(pred_masks: np.ndarray,
                                        gt_masks: np.ndarray,
                                        iou_thresholds: np.ndarray = None) -> Dict:
    """
    Evaluate AP/AR when correspondence between pred and GT is known (point-based).

    Args:
        pred_masks: Predicted masks (N, H, W) - same order as GT
        gt_masks: Ground truth masks (N, H, W)
        iou_thresholds: IoU thresholds for evaluation

    Returns: metrics dictionary
    """
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 0.96, 0.05)

    n_masks = len(gt_masks)

    # Compute IoU for each corresponding pair
    ious = []
    for pred, gt in zip(pred_masks, gt_masks):
        ious.append(compute_iou(pred, gt))
    ious = np.array(ious)

    # Compute precision/recall at each threshold
    precisions = []
    recalls = []

    for thresh in iou_thresholds:
        tp = np.sum(ious >= thresh)
        precision = tp / n_masks if n_masks > 0 else 0
        recall = tp / n_masks if n_masks > 0 else 0

        precisions.append(precision)
        recalls.append(recall)

    return {
        'AP': np.mean(precisions),
        'AR': np.mean(recalls),
        'iou_mean': np.mean(ious),
        'ious': ious,
        'thresholds': iou_thresholds
    }


def get_baseline_metrics_pointseg(data_path: str, output_json_path: str) -> Dict:
    """
    Compute metrics for point-based segmentation results.

    Args:
        data_path: Path to H5 file with results
        output_json_path: Path to save JSON metrics

    Returns: metrics dictionary
    """
    all_results = {}

    with h5py.File(data_path, 'r') as f:
        for image_key in f.keys():
            img_grp = f[image_key]

            # Handle both old and new naming conventions
            if 'segment' in img_grp:
                gt_segments = img_grp['segment'][:]
            else:
                gt_segments = img_grp['segments_gt'][:]

            # Collect predicted segments
            pred_segments = []
            for i in range(gt_segments.shape[0]):
                seg_key = f'seg{i}'
                if seg_key in img_grp:
                    pred_segments.append(img_grp[seg_key]['pt0']['segment'][:])
                else:
                    # Empty prediction if missing
                    pred_segments.append(np.zeros_like(gt_segments[i]))

            pred_segments = np.stack(pred_segments, axis=0)

            # Evaluate with known correspondence
            result = evaluate_AP_AR_known_correspondence(pred_segments, gt_segments)

            # Convert to JSON-serializable format
            serializable_result = {
                'AP': float(result['AP']),
                'AR': float(result['AR']),
                'iou_mean': float(result['iou_mean']),
                'ious': result['ious'].tolist(),
                'thresholds': result['thresholds'].tolist()
            }

            all_results[image_key] = serializable_result

    # Save results
    with open(output_json_path, 'w') as json_file:
        json.dump(all_results, json_file, indent=2)

    print(f"Saved evaluation results to {output_json_path}")

    # Print summary statistics
    avg_ap = np.mean([r['AP'] for r in all_results.values()])
    avg_ar = np.mean([r['AR'] for r in all_results.values()])
    avg_iou = np.mean([r['iou_mean'] for r in all_results.values()])

    print(f"Average AP: {avg_ap:.4f}")
    print(f"Average AR: {avg_ar:.4f}")
    print(f"Average IoU: {avg_iou:.4f}")

    return all_results


def get_baseline_metrics_autoseg(data_path: str, output_json_path: str = None) -> Dict:
    """
    Compute metrics for automatic segmentation results.

    Args:
        data_path: Path to H5 file with results
        output_json_path: Optional path to save JSON metrics

    Returns: metrics dictionary
    """
    all_results = {}

    with h5py.File(data_path, 'r') as f:
        for image_key in f.keys():
            img_grp = f[image_key]

            gt_segments = img_grp['segments_gt'][:].astype(np.uint8)
            pred_segments = img_grp['segment'][:].astype(np.uint8)

            # Evaluate with unknown correspondence
            result = evaluate_AP_AR_single_image(pred_segments, gt_segments)

            # Get matched IoUs
            gt_inds, pred_inds = result['assignments']
            iou_mat = result['iou_mat']

            ious = []
            for i in range(len(gt_inds)):
                ious.append(iou_mat[gt_inds[i]][pred_inds[i]])

            # Pad with zeros for unmatched GT masks
            while len(ious) < len(gt_segments):
                ious.append(0)

            # Convert to JSON-serializable format
            serializable_result = {
                'AP': float(result['AP']),
                'AR': float(result['AR']),
                'ious': ious,
                'iou_mean': float(np.nanmean(ious)),
                'thresholds': result['thresholds'].tolist(),
                'precisions': [float(p) for p in result['precisions']],
                'recalls': [float(r) for r in result['recalls']],
                'f1s': float(result['f1s']),
            }

            all_results[image_key] = serializable_result

    # Save results if path provided
    if output_json_path:
        with open(output_json_path, 'w') as json_file:
            json.dump(all_results, json_file, indent=2)
        print(f"Saved evaluation results to {output_json_path}")

    # Print summary statistics
    avg_ap = np.mean([r['AP'] for r in all_results.values()])
    avg_ar = np.mean([r['AR'] for r in all_results.values()])
    avg_iou = np.nanmean([r['iou_mean'] for r in all_results.values()])
    avg_f1 = np.nanmean([r['f1s'] for r in all_results.values()])

    print(f"Average AP: {avg_ap:.4f}")
    print(f"Average AR: {avg_ar:.4f}")
    print(f"Average IoU: {avg_iou:.4f}")
    print(f"Average F1: {avg_f1:.4f}")

    return all_results