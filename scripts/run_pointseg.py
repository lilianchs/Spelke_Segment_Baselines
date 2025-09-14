"""Run point-based segmentation methods."""

import argparse
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segbench.methods.point_based import (
    SAM2PointSegmenter,
    DINOv1PointSegmenter,
    DINOv2PointSegmenter
)
from segbench.core.metrics import get_baseline_metrics_pointseg
from segbench.utils.visualization import plot_segments_pointseg


def main():
    parser = argparse.ArgumentParser(description='Run point-based segmentation methods')

    parser.add_argument('--dataset', required=True, type=str,
                        help='Path to input dataset (H5 format)') # /ccn2/u/lilianch/data/550_openx_entity_dataset.h5
    parser.add_argument('--method', required=True, type=str,
                        choices=['sam2', 'dinov1_base8', 'dinov1_small8', 'dinov1_base16',
                                 'dinov2_s14', 'dinov2_b14', 'dinov2_l14', 'dinov2_g14'],
                        help='Method to run')
    parser.add_argument('--output_dir', default='results/pointseg/', type=str)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--num_offset_points', default=1, type=int)
    parser.add_argument('--min_mag', default=10.0, type=float,)
    parser.add_argument('--max_mag', default=25.0, type=float)
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--no_metrics', action='store_true')

    # Method-specific arguments
    parser.add_argument('--checkpoint', type=str,
                        help='SAM2 checkpoint path')
    parser.add_argument('--tau', type=float, default=0.15,
                        help='DINO v1 tau parameter')
    parser.add_argument('--n_segments', type=int, default=3,
                        help='DINO v1 number of segments')
    parser.add_argument('--bipartition_tau', type=float, default=0.2,
                        help='DINO v2 bipartition threshold')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize segmenter based on method
    print(f"Initializing {args.method}...")

    if args.method == 'sam2':
        checkpoint = args.checkpoint or config.get('pointseg', {}).get('sam2', {}).get('checkpoint',
                                                                                       'checkpoints/sam2.1_hiera_large.pt')
        model_cfg = config.get('pointseg', {}).get('sam2', {}).get('model_cfg',
                                                                   'configs/sam2.1/sam2.1_hiera_l.yaml')
        segmenter = SAM2PointSegmenter(
            checkpoint_path=checkpoint,
            model_cfg=model_cfg,
            device=args.device
        )

    elif args.method.startswith('dinov1'):
        variant = args.method.replace('dinov1_', '')
        segmenter = DINOv1PointSegmenter(
            model_variant=variant,
            device=args.device,
            tau=args.tau,
            n_segments=args.n_segments
        )

    elif args.method.startswith('dinov2'):
        variant = args.method.replace('dinov2_', '').replace('s14', 'vits14').replace('b14', 'vitb14').replace('l14',
                                                                                                               'vitl14').replace(
            'g14', 'vitg14')
        segmenter = DINOv2PointSegmenter(
            model_variant=variant,
            device=args.device,
            bipartition_tau=args.bipartition_tau
        )
    else:
        raise ValueError(f"Unknown method: {args.method}")

    # Setup paths
    method_dir = output_dir / args.method
    method_dir.mkdir(exist_ok=True)
    h5_path = method_dir / 'segments.h5'

    # Process dataset
    print(f"Processing dataset: {args.dataset}")
    segmenter.process_dataset(
        annotations_h5=args.dataset,
        save_path=str(h5_path),
        num_offset_points=args.num_offset_points,
        min_mag=args.min_mag,
        max_mag=args.max_mag
    )

    print(f"Results saved to: {h5_path}")

    # Compute metrics
    if not args.no_metrics:
        print("Computing metrics...")
        metrics_path = method_dir / 'metrics.json'
        get_baseline_metrics_pointseg(str(h5_path), str(metrics_path))

    # Generate visualizations
    if args.visualize:
        print("Generating visualizations...")
        vis_dir = method_dir / 'visualizations'
        vis_dir.mkdir(exist_ok=True)
        plot_segments_pointseg(str(h5_path), str(vis_dir))
        print(f"Visualizations saved to: {vis_dir}")

    print("Done!")


if __name__ == '__main__':
    main()