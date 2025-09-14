Spelke Segment Baseline Repo: This repository provides implementations for both **point-based** (prompted) and **automatic** (unprompted) segmentation approaches.

### Point-Based Segmentation (PointSeg)
- **SAM2**: 
- **DINO v1**: (ViT-B8/16)
- **DINO v2**: (ViT-/L/G with patch size 14)

### Automatic Segmentation (AutoSeg)
- **SAM2**: Segment Anything Model 2 automatic mask generation
- **CutLER**: 
- **ProMERGE**: 

## Setting up

### Installation

1. **Run setup script:**
```bash
chmod +x scripts/setup_external.sh
./scripts/setup_external.sh
```

2. **Conda environment:**
```bash
conda create -n segbench python=3.9
conda activate segbench
```

3. **Install dependencies**
```bash
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -e .
```

## 📁 Repository Structure

```
segmentation-baselines/
├── segbench/               # Main package
│   ├── core/              # Base classes and metrics
│   ├── methods/           # Method implementations
│   │   ├── point_based/   # Point-based segmentation
│   │   └── auto_seg/      # Automatic segmentation
│   └── utils/             # Utilities visualization
├── external/              # External repositories (submodules)
├── scripts/               # Runner scripts
├── checkpoints/           # Model weights
└── results/               # Output directory
```

## Usage

### Running Point-Based Segmentation

```python
from segbench.methods.point_based import SAM2PointSegmenter, DINOv1PointSegmenter, DINOv2PointSegmenter

# Initialize a segmenter
segmenter = SAM2PointSegmenter(
    checkpoint_path='checkpoints/sam2.1_hiera_large.pt',
    device='cuda'
)

# Process dataset
segmenter.process_dataset(
    annotations_h5='path/to/dataset.h5',
    save_path='results/sam2_point_results.h5',
    num_offset_points=1,
    min_mag=10.0,
    max_mag=25.0
)
```

### Running Automatic Segmentation

```python
from segbench.methods.auto_seg import SAM2AutoSegmenter, CutLERSegmenter, ProMERGESegmenter

# Initialize a segmenter
segmenter = SAM2AutoSegmenter(
    checkpoint_path='checkpoints/sam2.1_hiera_large.pt',
    device='cuda'
)

# Process dataset
segmenter.process_dataset(
    annotations_h5='path/to/dataset.h5',
    save_path='results/sam2_auto_results.h5'
)
```

### Running All Baselines

```bash
# Run all point-based methods
python scripts/run_pointseg.py \
    --dataset path/to/dataset.h5 \
    --output_dir results/pointseg/ \
    --methods sam2 dinov1 dinov2_l14 dinov2_g14

# Run all automatic segmentation methods
python scripts/run_autoseg.py \
    --dataset path/to/dataset.h5 \
    --output_dir results/autoseg/ \
    --methods sam2 cutler promerge

# Run complete benchmark
python scripts/run_all_baselines.py \
    --dataset path/to/dataset.h5 \
    --output_dir results/
```

## Evaluation Metrics

The repository computes standard segmentation metrics: AP, AR, Mean IOU, F1 Score. Results are saved in JSON format with per-image and aggregated statistics.

### Dataset Format

Input datasets should be in HDF5 format with the following structure:
```
dataset.h5
├── image_name_1/
│   ├── rgb: (H, W, 3) uint8 array
│   ├── segment: (N, H, W) binary masks
│   └── centroid: (N, 2) point coordinates
└── image_name_2/
    └── ...
```

## Method Details

### Point-Based Methods

**SAM2**: Uses a point prompt to generate masks via a transformer-based architecture trained on SA-1B dataset.

**DINO v1**: Leverages self-supervised ViT features with spectral clustering (via CutLER's maskcut) to find objects near the given point.

**DINO v2**: Enhanced version with better features, using affinity-based segmentation from point seeds.

### Automatic Methods

**SAM2 Auto**: Generates masks for all objects using a grid of point prompts and filtering.

**CutLER**: Discovers objects via spectral clustering on self-supervised features without any supervision.

**ProMERGE**: Progressively merges regions based on DINO features and appearance similarity.