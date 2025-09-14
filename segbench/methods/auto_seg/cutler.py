"""CutLER automatic segmentation implementation."""

import numpy as np
import torch
import tempfile
from PIL import Image
from scipy import ndimage
from types import SimpleNamespace

from segbench.core.base_segmenter import BaseAutoSegmenter


class CutLERSegmenter(BaseAutoSegmenter):
    """CutLER implementation for automatic segmentation."""

    # Fixed hyperparameters based on CutLER defaults
    HYPERPARAMS = {
        'vit_arch': 'base',
        'vit_feat': 'k',
        'patch_size': 8,
        'url': 'https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth',
        'feat_dim': 768,
        'fixed_size': 480,
        'tau': 0.15,
    }

    def __init__(self,
                 device: str = 'cuda',
                 n_segments: int = 7,
                 use_attention: bool = False):
        """
        Initialize CutLER segmenter.

        Args:
            device: Device to run on
            n_segments: Maximum number of segments per image
            use_attention: Whether to use attention-based segmentation
        """
        super().__init__(device)

        self.args = SimpleNamespace(**self.HYPERPARAMS)
        self.n_segments = n_segments
        self.use_attention = use_attention

        self.setup_model()

    def setup_model(self):
        """Initialize CutLER model."""
        import sys
        sys.path.append('./external/CutLER')
        from maskcut import dino

        self.dino = dino
        self.backbone = self.dino.ViTFeat(
            self.args.url,
            self.args.feat_dim,
            self.args.vit_arch,
            self.args.vit_feat,
            self.args.patch_size
        )
        self.backbone.eval()

        if self.device != 'cpu':
            self.backbone.to(self.device)

    def segment(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """
        Perform automatic segmentation using CutLER.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            masks = self._segment_with_cutler(image, tmp_dir, **kwargs)

        return masks

    def _segment_with_cutler(self,
                             image_array: np.ndarray,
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
            # Run maskcut without point prompt for automatic segmentation
            bipartitions, _, I_new, _ = maskcut(
                temp_path,
                self.backbone,
                self.args.patch_size,
                self.args.tau,
                N=self.n_segments,
                fixed_size=self.args.fixed_size,
                cpu=(self.device == 'cpu'),
                pt=None,  # No point for automatic segmentation
                attention=self.use_attention
            )

            if self.use_attention and bipartitions is None:
                # If using attention mode without proper output
                return np.zeros((0, image_array.shape[0], image_array.shape[1]), dtype=np.uint8)

            # Get original dimensions
            height, width = image_array.shape[:2]

            pseudo_mask_list = []

            for bipartition in bipartitions:
                # Post-process with CRF
                pseudo_mask = densecrf(np.array(I_new), bipartition)
                pseudo_mask = ndimage.binary_fill_holes(pseudo_mask >= 0.5)

                # Resize to original dimensions
                pseudo_mask = Image.fromarray(np.uint8(pseudo_mask * 255))
                pseudo_mask = np.asarray(pseudo_mask.resize((width, height)))

                # Binarize
                pseudo_mask = pseudo_mask.astype(np.uint8)
                upper = np.max(pseudo_mask)
                lower = np.min(pseudo_mask)
                if upper > lower:
                    thresh = upper / 2.0
                    pseudo_mask[pseudo_mask > thresh] = 1
                    pseudo_mask[pseudo_mask <= thresh] = 0
                else:
                    pseudo_mask[:] = 0

                pseudo_mask_list.append(pseudo_mask)

            # Filter out empty masks
            filtered_masks = [mask for mask in pseudo_mask_list if np.any(mask)]

            if not filtered_masks:
                return np.zeros((0, height, width), dtype=np.uint8)

            # Stack all masks
            return np.stack(filtered_masks, axis=0).astype(np.uint8)

        finally:
            import os
            if os.path.exists(temp_path):
                os.unlink(temp_path)