"""DINO v1 point-based segmentation implementation."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import tempfile
from scipy import ndimage
from torchvision import transforms
from typing import Tuple, Optional

from segbench.core.base_segmenter import BasePointSegmenter


class DINOv1PointSegmenter(BasePointSegmenter):
    """DINO v1 implementation for point-based segmentation."""

    # Model configurations
    CONFIGS = {
        'base8': {
            'vit_arch': 'base',
            'vit_feat': 'k',
            'patch_size': 8,
            'url': 'https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth',
            'feat_dim': 768,
        },
        'small8': {
            'vit_arch': 'small',
            'vit_feat': 'k',
            'patch_size': 8,
            'url': 'https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth',
            'feat_dim': 384,
        },
        'base16': {
            'vit_arch': 'base',
            'vit_feat': 'k',
            'patch_size': 16,
            'url': 'https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth',
            'feat_dim': 768,
        }
    }

    def __init__(self,
                 model_variant: str = 'base8',
                 device: str = 'cuda',
                 fixed_size: int = 480,
                 tau: float = 0.15,
                 n_segments: int = 3,
                 use_attention: bool = False):
        """
        Initialize DINO v1 segmenter.

        Args:
            model_variant: One of 'base8', 'small8', 'base16'
            device: Device to run on
            fixed_size: Size to resize images to
            tau: Threshold for graph construction
            n_segments: Number of segments to generate
            use_attention: Whether to use attention-based segmentation
        """
        super().__init__(device)

        self.model_variant = model_variant
        self.config = self.CONFIGS[model_variant]
        self.fixed_size = fixed_size
        self.tau = tau
        self.n_segments = n_segments
        self.use_attention = use_attention

        self.setup_model()

    def setup_model(self):
        """Initialize DINO v1 model."""
        # Import DINO v1 from external CutLER repository
        import sys
        sys.path.append('./external/CutLER')
        from maskcut import dino

        self.backbone = dino.ViTFeat(
            self.config['url'],
            self.config['feat_dim'],
            self.config['vit_arch'],
            self.config['vit_feat'],
            self.config['patch_size']
        )
        self.backbone.eval()

        if self.device != 'cpu':
            self.backbone.to(self.device)

        self.dino = dino

    def segment(self, image: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError("Use segment_at_point for point-based segmentation")

    def segment_at_point(self,
                         image: np.ndarray,
                         point: np.ndarray,
                         **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        # Use CutLER's maskcut implementation
        with tempfile.TemporaryDirectory() as tmp_dir:
            mask = self._segment_with_cutler(
                image, point, tmp_dir, **kwargs
            )

        return mask, point

    def _segment_with_cutler(self,
                             image_array: np.ndarray,
                             pt: np.ndarray,
                             tmp_dir: str,
                             **kwargs) -> np.ndarray:
        """Internal method using CutLER's maskcut."""
        import sys
        sys.path.append('./external/CutLER')
        from maskcut.crf import densecrf
        from maskcut.maskcut import maskcut

        # Save image to temporary file
        with tempfile.NamedTemporaryFile(suffix='.png', dir=tmp_dir, delete=False) as tmp:
            temp_path = tmp.name
            img = Image.fromarray(image_array)
            img.save(temp_path)

        try:
            # Run maskcut
            bipartitions, _, I_new, attention_map = maskcut(
                temp_path,
                self.backbone,
                self.config['patch_size'],
                self.tau,
                N=self.n_segments,
                fixed_size=self.fixed_size,
                cpu=(self.device == 'cpu'),
                pt=[pt[0], pt[1]],
                attention=self.use_attention
            )

            if self.use_attention:
                return attention_map

            # Process masks
            height, width = image_array.shape[:2]
            pseudo_mask_list = []

            for bipartition in bipartitions:
                # Apply CRF
                pseudo_mask = densecrf(np.array(I_new), bipartition)
                pseudo_mask = ndimage.binary_fill_holes(pseudo_mask >= 0.5)

                # Resize to original dimensions
                pseudo_mask = Image.fromarray(np.uint8(pseudo_mask * 255))
                pseudo_mask = np.asarray(pseudo_mask.resize((width, height)))

                # Binarize
                pseudo_mask = pseudo_mask.astype(np.uint8)
                upper = np.max(pseudo_mask)
                lower = np.min(pseudo_mask)
                thresh = upper / 2.0
                pseudo_mask[pseudo_mask > thresh] = upper
                pseudo_mask[pseudo_mask <= thresh] = lower

                pseudo_mask_list.append(pseudo_mask)

            # Filter masks
            filtered_masks = [mask for mask in pseudo_mask_list if np.any(mask)]

            if not filtered_masks:
                return np.zeros((height, width), dtype=np.float32)

            # Find mask containing the point
            x, y = int(pt[0]), int(pt[1])
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))

            for mask in filtered_masks:
                if mask[y, x] > 0:
                    return (mask / 255.0).astype(np.float32)

            # Return first mask if none contain the point
            return (filtered_masks[0] / 255.0).astype(np.float32)

        finally:
            import os
            if os.path.exists(temp_path):
                os.unlink(temp_path)