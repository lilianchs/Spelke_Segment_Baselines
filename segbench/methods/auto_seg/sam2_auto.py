"""SAM2 automatic segmentation implementation."""

import numpy as np
from segbench.core.base_segmenter import BaseAutoSegmenter


class SAM2AutoSegmenter(BaseAutoSegmenter):
    """SAM2 implementation for automatic segmentation."""

    def __init__(self,
                 checkpoint_path: str = 'checkpoints/sam2.1_hiera_large.pt',
                 model_cfg: str = 'configs/sam2.1/sam2.1_hiera_l.yaml',
                 device: str = 'cuda'):
        """
        Initialize SAM2 auto segmenter.

        Args:
            checkpoint_path: Path to SAM2 checkpoint
            model_cfg: Path to SAM2 model config
            device: Device to run on
        """
        super().__init__(device)

        self.checkpoint_path = checkpoint_path
        self.model_cfg = model_cfg

        self.setup_model()

    def setup_model(self):
        """Initialize SAM2 automatic mask generator."""
        import sys
        sys.path.append('./external/SAM2')

        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        self.predictor = SAM2AutomaticMaskGenerator(
            build_sam2(
                self.model_cfg,
                self.checkpoint_path,
                device=self.device,
                apply_postprocessing=False
            )
        )

    def segment(self, image: np.ndarray, **kwargs) -> np.ndarray:
        masks = self.predictor.generate(image)

        # Extract and stack masks
        mask_arrays = [m['segmentation'] for m in masks]

        if len(mask_arrays) == 0:
            # Return empty mask array if no masks found
            h, w = image.shape[:2]
            return np.zeros((0, h, w), dtype=np.uint8)

        return np.stack(mask_arrays).astype(np.uint8)