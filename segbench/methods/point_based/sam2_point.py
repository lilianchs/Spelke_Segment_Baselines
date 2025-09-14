"""SAM2 point-based segmentation implementation."""

import numpy as np
from typing import Tuple

from segbench.core.base_segmenter import BasePointSegmenter


class SAM2PointSegmenter(BasePointSegmenter):
    """SAM2 implementation for point-based segmentation."""

    def __init__(self,
                 checkpoint_path: str = 'checkpoints/sam2.1_hiera_large.pt',
                 model_cfg: str = 'configs/sam2.1/sam2.1_hiera_l.yaml',
                 device: str = 'cuda',
                 multimask: bool = True):
        """
        Initialize SAM2 point segmenter.

        Args:
            checkpoint_path: Path to SAM2 checkpoint
            model_cfg: Path to SAM2 model config
            device: Device to run on
            multimask: Whether to use multimask output
        """
        super().__init__(device)

        self.checkpoint_path = checkpoint_path
        self.model_cfg = model_cfg
        self.multimask = multimask

        self.setup_model()

    def setup_model(self):
        """Initialize SAM2 model."""
        import sys
        sys.path.append('./external/SAM2')

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.predictor = SAM2ImagePredictor(
            build_sam2(self.model_cfg, self.checkpoint_path)
        )

    def segment(self, image: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError("Use segment_at_point for point-based segmentation")

    def segment_at_point(self,
                         image: np.ndarray,
                         point: np.ndarray,
                         **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        self.predictor.set_image(image)

        # Prepare point input
        pt = [[point[0], point[1]]]

        # Predict masks
        masks, scores, logits = self.predictor.predict(
            point_coords=pt,
            point_labels=np.array([1]),  # 1 for positive point
            multimask_output=self.multimask,
        )

        # Select best mask based on score
        if self.multimask:
            best_idx = np.argmax(scores)
            mask = masks[best_idx, :, :]
        else:
            mask = masks[0, :, :]

        return mask.astype(np.uint8), point