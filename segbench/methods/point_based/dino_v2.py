"""DINO v2 point-based segmentation implementation."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torchvision import transforms
from typing import Tuple

from segbench.core.base_segmenter import BasePointSegmenter


class DINOv2PointSegmenter(BasePointSegmenter):
    """DINO v2 implementation for point-based segmentation."""

    # Model configurations for DINOv2
    CONFIGS = {
        'vits14': {
            'model_name': 'dinov2_vits14',
            'feat_dim': 384,
            'patch_size': 14,
        },
        'vitb14': {
            'model_name': 'dinov2_vitb14',
            'feat_dim': 768,
            'patch_size': 14,
        },
        'vitl14': {
            'model_name': 'dinov2_vitl14',
            'feat_dim': 1024,
            'patch_size': 14,
        },
        'vitg14': {
            'model_name': 'dinov2_vitg14',
            'feat_dim': 1536,
            'patch_size': 14,
        }
    }

    def __init__(self,
                 model_variant: str = 'vitl14',
                 device: str = 'cuda',
                 fixed_size: int = 518,  # DINOv2 prefers 518
                 bipartition_tau: float = 0.2):
        """
        Initialize DINO v2 segmenter.

        Args:
            model_variant: One of 'vits14', 'vitb14', 'vitl14', 'vitg14'
            device: Device to run on
            fixed_size: Size to resize images to (DINOv2 works best with 518)
            bipartition_tau: Threshold for affinity-based segmentation
        """
        super().__init__(device)

        self.model_variant = model_variant
        self.config = self.CONFIGS[model_variant]
        self.fixed_size = fixed_size
        self.bipartition_tau = bipartition_tau

        self.setup_model()

        # Image transformation for DINOv2
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def setup_model(self):
        """Initialize DINO v2 model."""
        # Load DINOv2 from torch hub
        self.backbone = torch.hub.load(
            'facebookresearch/dinov2',
            self.config['model_name']
        )
        self.backbone.eval()
        self.backbone.to(self.device)

    def segment(self, image: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError("Use segment_at_point for point-based segmentation")

    def segment_at_point(self,
                         image: np.ndarray,
                         point: np.ndarray,
                         **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        # Convert to PIL and store original dimensions
        if isinstance(image, np.ndarray):
            image_pil = Image.fromarray(image)
        else:
            image_pil = image

        orig_width, orig_height = image_pil.width, image_pil.height

        # Resize image to fixed size
        resized_image = image_pil.resize(
            (self.fixed_size, self.fixed_size),
            Image.LANCZOS
        )

        # Convert to tensor
        image_tensor = self.transform(resized_image).unsqueeze(0).to(self.device)

        # Get DINO features
        with torch.no_grad():
            # Get intermediate features
            features = self.backbone.get_intermediate_layers(
                image_tensor,
                n=1,
                return_class_token=False
            )[0]

            # Reshape features to spatial dimensions
            patch_size = self.config['patch_size']
            feat_h = feat_w = self.fixed_size // patch_size
            features = features.reshape(1, feat_h, feat_w, -1)
            features = features.permute(0, 3, 1, 2).squeeze(0)

        # Generate affinity from seed point
        mask = self._generate_mask_from_point(
            features, point, orig_width, orig_height, feat_w, feat_h
        )

        return mask, point

    def _generate_mask_from_point(self,
                                  features: torch.Tensor,
                                  point: np.ndarray,
                                  orig_width: int,
                                  orig_height: int,
                                  feat_w: int,
                                  feat_h: int) -> np.ndarray:
        """Generate mask from point using feature affinity."""
        # Scale point to feature map coordinates
        seed_x = int(point[0] * feat_w / orig_width)
        seed_y = int(point[1] * feat_h / orig_height)

        # Ensure coordinates are in bounds
        seed_x = max(0, min(seed_x, feat_w - 1))
        seed_y = max(0, min(seed_y, feat_h - 1))

        # Get seed feature
        seed_feature = features[:, seed_y, seed_x]

        # Calculate affinity with all features
        features_norm = F.normalize(features, p=2, dim=0)
        seed_norm = F.normalize(seed_feature.unsqueeze(-1).unsqueeze(-1), p=2, dim=0)
        affinity = (features_norm * seed_norm).sum(dim=0)

        # Create binary mask from affinity
        mask = (affinity > self.bipartition_tau).float()

        # Get connected component containing seed point
        mask_np = mask.cpu().numpy()
        labeled, n_components = ndimage.label(mask_np)

        seed_component = labeled[seed_y, seed_x]
        if seed_component == 0:  # If seed is in background
            # Find largest component
            if n_components > 0:
                component_sizes = [
                    np.sum(labeled == i) for i in range(1, n_components + 1)
                ]
                seed_component = np.argmax(component_sizes) + 1
            else:
                # Return empty mask if no components
                return np.zeros((orig_height, orig_width), dtype=np.uint8)

        # Extract component mask
        component_mask = (labeled == seed_component).astype(np.float32)

        # Upsample to original size
        component_mask_tensor = torch.from_numpy(component_mask).unsqueeze(0).unsqueeze(0)
        upsampled_mask = F.interpolate(
            component_mask_tensor,
            size=(orig_height, orig_width),
            mode='bilinear',
            align_corners=False
        ).squeeze()

        # Binarize
        final_mask = (upsampled_mask > 0.5).numpy().astype(np.uint8)

        return final_mask