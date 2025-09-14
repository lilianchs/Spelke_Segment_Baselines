"""Run all segmentation baselines and generate comprehensive results."""

import os
import argparse
import json
from pathlib import Path
from typing import Dict, List
import traceback

# Import all segmentation methods
from segbench.methods.point_based import (
    SAM2PointSegmenter,
    DINOv1PointSegmenter,
    DINOv2PointSegmenter
)
from segbench.methods.auto_seg import (
    SAM2AutoSegmenter,
    CutLERSegmenter,
    ProMERGESegmenter
)
from segbench.utils.visualization import plot_segments_pointseg, plot_segments_autoseg
from segbench.core.metrics import get_baseline_metrics_pointseg, get_baseline_metrics_autoseg


def run_point_based_methods(dataset_path: str, output_dir: str, methods: List[str],
                            device: str = 'cuda', visualize: bool = True) -> Dict:
    """Run all point-based segmentation methods."""

    results = {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Method configurations
    method_configs = {
        'sam2': {
            'class': SAM2PointSegmenter,
            'kwargs': {
                'checkpoint_path': 'checkpoints/sam2.1_hiera_large.pt',
                'device': device
            }
        },
        'dinov1_base8': {
            'class': DINOv1PointSegmenter,
            'kwargs': {
                'model_variant': 'base8',
                'device': device
            }
        },
        'dinov2_l14': {
            'class': DINOv2PointSegmenter,
            'kwargs': {
                'model_variant': 'vitl14',
                'device': device
            }
        },
        'dinov2_g14': {
            'class': DINOv2PointSegmenter,
            'kwargs': {
                'model_variant': 'vitg14',
                'device': device
            }
        }
    }

    for method_name in methods:
        if method_name not in method_configs:
            print(f"Warning: Unknown method {method_name}, skipping...")
            continue

        print(f"Running {method_name} (Point-based)")

        try:
            # Initialize segmenter
            config = method_configs[method_name]
            segmenter = config['class'](**config['kwargs'])

            # Set up paths
            method_dir = output_dir / f'pointseg_{method_name}'
            method_dir.mkdir(exist_ok=True)
            h5_path = method_dir / 'segments.h5'

            # Process dataset
            segmenter.process_dataset(
                annotations_h5=dataset_path,
                save_path=str(h5_path),
                num_offset_points=1,
                min_mag=10.0,
                max_mag=25.0
            )

            # Compute metrics
            metrics_path = method_dir / 'metrics.json'
            get_baseline_metrics_pointseg(str(h5_path), str(metrics_path))

            # Load and store results
            with open(metrics_path, 'r') as f:
                results[method_name] = json.load(f)

            # Visualize if requested
            if visualize:
                vis_dir = method_dir / 'visualizations'
                vis_dir.mkdir(exist_ok=True)
                plot_segments_pointseg(str(h5_path), str(vis_dir))

            print(f"{method_name} completed successfully")

        except Exception as e:
            print(f"Error running {method_name}: {str(e)}")
            traceback.print_exc()
            results[method_name] = {"error": str(e)}

    return results


def run_auto_methods(dataset_path: str, output_dir: str, methods: List[str],
                     device: str = 'cuda', visualize: bool = True) -> Dict:
    """Run all automatic segmentation methods."""

    results = {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Method configurations
    method_configs = {
        'sam2': {
            'class': SAM2AutoSegmenter,
            'kwargs': {
                'checkpoint_path': 'checkpoints/sam2.1_hiera_large.pt',
                'device': device
            }
        },
        'cutler': {
            'class': CutLERSegmenter,
            'kwargs': {
                'device': device,
                'n_segments': 7
            }
        },
        'promerge': {
            'class': ProMERGESegmenter,
            'kwargs': {
                'device': device
            }
        }
    }

    for method_name in methods:
        if method_name not in method_configs:
            print(f"Warning: Unknown method {method_name}, skipping...")
            continue

        print(f"Running {method_name} (Automatic)")

        try:
            # Initialize segmenter
            config = method_configs[method_name]
            segmenter = config['class'](**config['kwargs'])

            # Set up paths
            method_dir = output_dir / f'autoseg_{method_name}'
            method_dir.mkdir(exist_ok=True)
            h5_path = method_dir / 'segments.h5'

            # Process dataset
            segmenter.process_dataset(
                annotations_h5=dataset_path,
                save_path=str(h5_path)
            )

            # Compute metrics
            metrics_path = method_dir / 'metrics.json'
            get_baseline_metrics_autoseg(str(h5_path), str(metrics_path))

            # Load and store results
            with open(metrics_path, 'r') as f:
                results[method_name] = json.load(f)

            # Visualize if requested
            if visualize:
                vis_dir = method_dir / 'visualizations'
                vis_dir.mkdir(exist_ok=True)
                plot_segments_autoseg(str(h5_path), str(vis_dir))

            print(f"{method_name} completed successfully")

        except Exception as e:
            print(f"Error running {method_name}: {str(e)}")
            traceback.print_exc()
            results[method_name] = {"error": str(e)}

    return results


def generate_summary_report(all_results: Dict, output_path: str):
    """Generate summary report"""

    summary = {
        'point_based': {},
        'automatic': {}
    }

    # Calculate average metrics for each method
    for category, results in all_results.items():
        for method, method_results in results.items():
            if 'error' in method_results:
                summary[category][method] = {'status': 'failed', 'error': method_results['error']}
                continue

            # Calculate averages across images
            avg_metrics = {
                'AP': 0,
                'AR': 0,
                'IoU': 0,
                'num_images': 0
            }

            for img_results in method_results.values():
                if isinstance(img_results, dict) and 'AP' in img_results:
                    avg_metrics['AP'] += img_results['AP']
                    avg_metrics['AR'] += img_results['AR']
                    avg_metrics['IoU'] += img_results.get('iou_mean', 0)
                    avg_metrics['num_images'] += 1

            if avg_metrics['num_images'] > 0:
                avg_metrics['AP'] /= avg_metrics['num_images']
                avg_metrics['AR'] /= avg_metrics['num_images']
                avg_metrics['IoU'] /= avg_metrics['num_images']

            summary[category][method] = avg_metrics

    # Save summary
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print summary table
    print("BENCHMARK RESULTS SUMMARY")

    print("\nPoint-Based Methods:")
    print(f"{'Method':<20} {'AP':>10} {'AR':>10} {'IoU':>10}")
    for method, metrics in summary['point_based'].items():
        if 'status' in metrics and metrics['status'] == 'failed':
            print(f"{method:<20} {'FAILED':>10}")
        else:
            print(f"{method:<20} {metrics['AP']:>10.4f} {metrics['AR']:>10.4f} {metrics['IoU']:>10.4f}")

    print("\nAutomatic Methods:")
    print(f"{'Method':<20} {'AP':>10} {'AR':>10} {'IoU':>10}")
    for method, metrics in summary['automatic'].items():
        if 'status' in metrics and metrics['status'] == 'failed':
            print(f"{method:<20} {'FAILED':>10}")
        else:
            print(f"{method:<20} {metrics['AP']:>10.4f} {metrics['AR']:>10.4f} {metrics['IoU']:>10.4f}")



def main():
    parser = argparse.ArgumentParser(description='Run all segmentation baselines')

    parser.add_argument('--dataset', required=True, type=str,
                        help='Path to input dataset (H5 format)')
    parser.add_argument('--output_dir', default='results/', type=str,
                        help='Output directory for results')
    parser.add_argument('--point_methods', nargs='+',
                        default=['sam2', 'dinov1_base8', 'dinov2_l14', 'dinov2_g14'],
                        help='Point-based methods to run')
    parser.add_argument('--auto_methods', nargs='+',
                        default=['sam2', 'cutler', 'promerge'],
                        help='Automatic methods to run')
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--no_visualize', action='store_true')
    parser.add_argument('--skip_point', action='store_true',
                        help='Skip point-based methods')
    parser.add_argument('--skip_auto', action='store_true',
                        help='Skip automatic methods')

    args = parser.parse_args()

    all_results = {}

    # Run point-based methods
    if not args.skip_point:
        point_results = run_point_based_methods(
            args.dataset,
            args.output_dir,
            args.point_methods,
            args.device,
            not args.no_visualize
        )
        all_results['point_based'] = point_results

    # Run automatic methods
    if not args.skip_auto:
        auto_results = run_auto_methods(
            args.dataset,
            args.output_dir,
            args.auto_methods,
            args.device,
            not args.no_visualize
        )
        all_results['automatic'] = auto_results

    # Generate summary report
    summary_path = Path(args.output_dir) / 'benchmark_summary.json'
    generate_summary_report(all_results, str(summary_path))

    print(f"\nAll results saved to: {args.output_dir}")
    print(f"Summary report: {summary_path}")


if __name__ == '__main__':
    main()