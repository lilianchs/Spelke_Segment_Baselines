"""Run automatic segmentation methods."""

import argparse
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segbench.methods.auto_seg import (
    SAM2AutoSegmenter,
    CutLERSegmenter,
    ProMERGESegmenter
)
from segbench.core.metrics import get_baseline_metrics_autoseg
from segbench.utils.visualization import plot_segments_autoseg


def main():
    parser = argparse.ArgumentParser(description='Run automatic segmentation methods')

    parser.add_argument('--dataset', required=True, type=str,
                        help='Path to input dataset (H5 format)')
    parser.add_argument('--method', required=True, type=str,
                        choices=['sam2', 'cutler', 'promerge'],
                        help='Method to run')
    parser.add_argument('--output_dir', default='results/autoseg/', type=str)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--no_metrics', action='store_true')

    # Method-specific arguments
    parser.add_argument('--checkpoint', type=str,
                        help='SAM2 checkpoint path')
    parser.add_argument('--n_segments', type=int, default=7,
                        help='CutLER number of segments')
    parser.add_argument('--tau', type=float, default=0.15,
                        help='CutLER tau parameter')
    parser.add_argument('--bipartition_tau', type=float, default=0.2,
                        help='ProMERGE bipartition threshold')
    parser.add_argument('--stride', type=int, default=4,
                        help='ProMERGE stride for seed generation')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize segmenter based on method
    print(f"Initializing {args.method}...")

    if args.method == 'sam2':
        checkpoint = args.checkpoint or config.get('autoseg', {}).get('sam2', {}).get('checkpoint',
                                                                                      'checkpoints/sam2.1_hiera_large.pt')
        model_cfg = config.get('autoseg', {}).get('sam2', {}).get('model_cfg',
                                                                  'configs/sam2.1/sam2.1_hiera_l.yaml')
        segmenter = SAM2AutoSegmenter(
            checkpoint_path=checkpoint,
            model_cfg=model_cfg,
            device=args.device
        )

    elif args.method == 'cutler':
        segmenter = CutLERSegmenter(
            device=args.device,
            n_segments=args.n_segments,
            use_attention=False
        )

    elif args.method == 'promerge':
        segmenter = ProMERGESegmenter(
            device=args.device,
            bipartition_tau=args.bipartition_tau,
            stride=args.stride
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
        save_path=str(h5_path)
    )

    print(f"Results saved to: {h5_path}")

    # Compute metrics
    if not args.no_metrics:
        print("Computing metrics")
        metrics_path = method_dir / 'metrics.json'
        get_baseline_metrics_autoseg(str(h5_path), str(metrics_path))

    # Generate visualizations
    if args.visualize:
        print("Generating visualizations...")
        vis_dir = method_dir / 'visualizations'
        vis_dir.mkdir(exist_ok=True)
        plot_segments_autoseg(str(h5_path), str(vis_dir))
        print(f"Visualizations saved to: {vis_dir}")

    print("Done!")


if __name__ == '__main__':
    main()