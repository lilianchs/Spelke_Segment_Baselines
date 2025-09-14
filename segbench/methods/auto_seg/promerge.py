"""ProMERGE automatic segmentation implementation."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torchvision import transforms
from typing import List, Set, Tuple

from segbench.core.base_segmenter import BaseAutoSegmenter


class ProMERGESegmenter(BaseAutoSegmenter):
    """ProMERGE implementation for automatic segmentation."""

    def __init__(self,
                 device: str = 'cuda',
                 fixed_size: int = 480,
                 patch_size: int = 8,
                 vit_arch: str = 'base',
                 stride: int = 4,
                 bipartition_tau: float = 0.2,
                 cc_maskarea_tau: float = 0.5,
                 iou_filter_tau: float = 0.8,
                 foreground_include_tau: float = 0.1,
                 intersection_merge_tau: float = 0.5,
                 merge_ioa_tau: float = 0.1,
                 dino_merge_tau: float = 0.1):
        """
        Initialize ProMERGE segmenter.

        Args:
            device: Device to run on
            fixed_size: Size to resize images to
            patch_size: Patch size for DINO
            vit_arch: DINO architecture variant
            stride: Stride for generating seed points
            bipartition_tau: Threshold for affinity-based segmentation
            cc_maskarea_tau: Threshold for connected component filtering
            iou_filter_tau: IoU threshold for filtering
            foreground_include_tau: Threshold for foreground inclusion
            intersection_merge_tau: Threshold for intersection-based merging
            merge_ioa_tau: Threshold for IoA-based merging
            dino_merge_tau: Threshold for DINO similarity merging
        """
        super().__init__(device)

        self.fixed_size = fixed_size
        self.patch_size = patch_size
        self.vit_arch = vit_arch
        self.vit_feat = 'k'
        self.feat_dim = 768 if vit_arch == 'base' else 384

        # ProMERGE hyperparameters
        self.stride = stride
        self.bipartition_tau = bipartition_tau
        self.cc_maskarea_tau = cc_maskarea_tau
        self.iou_filter_tau = iou_filter_tau
        self.foreground_include_tau = foreground_include_tau
        self.intersection_merge_tau = intersection_merge_tau
        self.merge_ioa_tau = merge_ioa_tau
        self.dino_merge_tau = dino_merge_tau

        self.setup_model()

        # Image transformation for DINO
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])

    def setup_model(self):
        """Initialize DINO backbone."""
        import sys
        sys.path.append('./external/ProMERGE')
        from promerge import dino

        url = "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth"
        self.backbone_dino = dino.ViTFeat(
            url, self.feat_dim, self.vit_arch, self.vit_feat, 8
        )
        self.backbone_dino.eval()
        self.backbone_dino.to(self.device)

    def segment(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """
        Perform automatic segmentation using ProMERGE.
        """
        # Convert to PIL
        if isinstance(image, np.ndarray):
            image_pil = Image.fromarray(image)
        else:
            image_pil = image

        # Store original dimensions
        image_width, image_height = image_pil.width, image_pil.height

        # Resize and prepare image
        resized_image = image_pil.resize((self.fixed_size, self.fixed_size), Image.LANCZOS)
        resized_image, _, _, feat_w, feat_h = self._resize_pil(resized_image, self.patch_size)

        # Convert to tensor
        image_tensor = self.to_tensor(resized_image).unsqueeze(0).to(self.device)

        # Get DINO features
        dino_features_raw = self.backbone_dino(image_tensor)[0]
        dino_features = dino_features_raw.reshape(
            (dino_features_raw.shape[0], feat_w, feat_h)
        ).detach()

        # Generate affinities
        masked_foreground_affinities, masked_background_affinities = \
            self._generate_dino_affinities(dino_features, feat_w, feat_h)

        if len(masked_foreground_affinities) == 0:
            return np.zeros((0, image_height, image_width), dtype=np.uint8)

        normalized_dino_features = dino_features / (torch.linalg.norm(dino_features, axis=0) + 1e-5)

        # Calculate background
        if len(masked_background_affinities):
            masked_background_affinities_agg = torch.stack(masked_background_affinities)
            background_summed = torch.mean(masked_background_affinities_agg, axis=0)
            background = (background_summed > 0.5).to(torch.int)
        else:
            return np.zeros((0, image_height, image_width), dtype=np.uint8)

        # Skip if background is too small
        if torch.sum(background) / (background.shape[0] * background.shape[1]) < 0.1:
            return np.zeros((0, image_height, image_width), dtype=np.uint8)

        # Filter foreground masks
        cascade_filtered_masks = self._cascade_filter(
            masked_foreground_affinities, normalized_dino_features, background
        )

        # Cluster masks
        clustered_masks = self._cluster_masks(cascade_filtered_masks, normalized_dino_features)

        # Upsample and apply CRF
        final_masks = self._upsample_and_refine(
            clustered_masks, resized_image, image_width, image_height
        )

        return final_masks

    def _resize_pil(self, img, patch_size):
        """Resize PIL image to be divisible by patch size."""
        img_size = img.size
        new_w = int(np.floor(img_size[0] / patch_size)) * patch_size
        new_h = int(np.floor(img_size[1] / patch_size)) * patch_size
        img = img.resize((new_w, new_h), Image.LANCZOS)
        w_featmap = new_w // patch_size
        h_featmap = new_h // patch_size
        return img, new_w, new_h, w_featmap, h_featmap

    def _calculate_affinity_matrix(self, dino_features: torch.Tensor,
                                   seed: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Calculate affinity between seed and all features."""
        seed = seed.unsqueeze(-1).unsqueeze(-1)
        dino_features = dino_features / (torch.linalg.norm(dino_features, axis=0) + eps)
        seed = seed / (torch.linalg.norm(seed, axis=0) + eps)
        affinity = (dino_features * seed).sum(dim=0)
        return affinity

    def _check_num_fg_sides(self, mask: torch.Tensor) -> int:
        """Check number of foreground sides in mask."""
        h, w = mask.shape
        sides = 0
        if torch.sum(mask[0, :]) > w * 0.3:  # Top
            sides += 1
        if torch.sum(mask[-1, :]) > w * 0.3:  # Bottom
            sides += 1
        if torch.sum(mask[:, 0]) > h * 0.3:  # Left
            sides += 1
        if torch.sum(mask[:, -1]) > h * 0.3:  # Right
            sides += 1
        return sides

    def _generate_dino_affinities(self, dino_features: torch.Tensor,
                                  feat_w: int, feat_h: int) -> Tuple[List, List]:
        """Generate foreground and background affinities."""
        masked_foreground_affinities = []
        masked_background_affinities = []

        for i in range(0, feat_w, self.stride):
            for j in range(0, feat_h, self.stride):
                seed_feature = dino_features[:, i, j]
                normalized_affinity = self._calculate_affinity_matrix(
                    dino_features, seed_feature
                )

                masked_affinity = (normalized_affinity > self.bipartition_tau).float()

                fg_sides = self._check_num_fg_sides(masked_affinity)
                if fg_sides > 1:
                    masked_background_affinities.append(masked_affinity)
                    continue

                # Mask splitting
                objects_ccs, n_ccs = ndimage.label(masked_affinity.cpu().numpy())

                if objects_ccs[i, j] > 0:
                    object_sizes = []
                    for obj_idx in range(1, n_ccs + 1):
                        size = np.sum(objects_ccs == obj_idx)
                        object_sizes.append((obj_idx, size))

                    base_object_size = object_sizes[objects_ccs[i, j] - 1][1]
                    object_sizes.sort(key=lambda x: x[1], reverse=True)

                    for obj_idx, size in object_sizes:
                        if size < self.cc_maskarea_tau * base_object_size:
                            break
                        masked_cc = np.zeros_like(objects_ccs)
                        masked_cc[objects_ccs == obj_idx] = 1
                        masked_cc_torch = torch.from_numpy(masked_cc).to(self.device)
                        masked_foreground_affinities.append(
                            (masked_cc_torch, torch.sum(masked_cc_torch))
                        )

        return masked_foreground_affinities, masked_background_affinities

    def _cascade_filter(self, masked_foreground_affinities: List,
                        normalized_dino_features: torch.Tensor,
                        background: torch.Tensor) -> List[torch.Tensor]:
        """Filter foreground masks."""
        cascade_filtered_masks = []

        # Sort by size
        masked_foreground_affinities.sort(key=lambda x: x[1])
        combined_foreground = torch.zeros_like(background)

        background_mean_ft = torch.mean(
            normalized_dino_features[:, background.bool()], dim=-1
        )

        for mask, _ in masked_foreground_affinities:
            new_mask_points = torch.clone(mask)
            new_mask_points[combined_foreground > 0] = 0

            mask_mean_ft = torch.mean(
                normalized_dino_features[:, mask.bool()], dim=-1
            )

            if (torch.sum(new_mask_points * background) / torch.sum(new_mask_points)) < self.iou_filter_tau \
                    and mask_mean_ft @ background_mean_ft < self.foreground_include_tau:
                combined_foreground += mask
                cascade_filtered_masks.append((mask > 0).to(torch.uint8))

        return cascade_filtered_masks

    def _dino_similarity(self, mask1: torch.Tensor, mask2: torch.Tensor,
                         features: torch.Tensor, threshold: float) -> bool:
        """Check DINO feature similarity between masks."""
        mask1_feat = torch.mean(features[:, mask1.bool()], dim=-1)
        mask2_feat = torch.mean(features[:, mask2.bool()], dim=-1)
        similarity = mask1_feat @ mask2_feat
        return similarity > threshold

    def _cluster_masks(self, cascade_filtered_masks: List[torch.Tensor],
                       normalized_dino_features: torch.Tensor) -> Set[torch.Tensor]:
        """Cluster similar masks."""
        clustered_masks = set()
        cascade_filtered_masks.sort(key=lambda x: torch.sum(x), reverse=True)

        for mask in cascade_filtered_masks:
            if torch.sum(mask) == 0:
                continue

            if len(clustered_masks) == 0:
                clustered_masks.add(mask)
                continue

            masks_to_combine = []
            for cluster_mask in clustered_masks:
                intersection = cluster_mask & mask
                intersect_area = torch.sum(intersection)

                if intersect_area == 0:
                    continue

                intersection_over_mask_area = intersect_area / torch.sum(mask)

                if intersection_over_mask_area > self.intersection_merge_tau:
                    masks_to_combine.append(cluster_mask)
                elif intersection_over_mask_area > self.merge_ioa_tau and \
                        self._dino_similarity(mask, cluster_mask, normalized_dino_features,
                                              self.dino_merge_tau):
                    masks_to_combine.append(cluster_mask)

            if len(masks_to_combine) == 0:
                clustered_masks.add(mask)
            else:
                combined_mask = torch.zeros_like(mask)
                for mask_to_combine in masks_to_combine:
                    clustered_masks.remove(mask_to_combine)
                    combined_mask += mask_to_combine
                combined_mask += mask
                combined_mask = (combined_mask > 0).to(torch.uint8)
                clustered_masks.add(combined_mask)

        return clustered_masks

    def _upsample_and_refine(self, clustered_masks: Set[torch.Tensor],
                             resized_image: Image.Image,
                             orig_width: int, orig_height: int) -> np.ndarray:
        """Upsample masks and apply CRF refinement."""
        import sys
        sys.path.append('./external/ProMERGE')
        from promerge.crf import densecrf
        from promerge.utils import IoU

        if len(clustered_masks) == 0:
            return np.zeros((0, orig_height, orig_width), dtype=np.uint8)

        masks_final = []

        for clustered_mask in clustered_masks:
            # Upsample to fixed size
            mask_upsampled = F.interpolate(
                clustered_mask.unsqueeze(0).unsqueeze(0).float(),
                size=(self.fixed_size, self.fixed_size),
                mode='nearest'
            ).squeeze()

            # Apply CRF
            pseudo_mask_np = np.float32(mask_upsampled.cpu() >= 1)
            pseudo_mask_crf = densecrf(np.array(resized_image), pseudo_mask_np)
            pseudo_mask_crf = ndimage.binary_fill_holes(pseudo_mask_crf >= 0.5)

            mask1 = torch.from_numpy(pseudo_mask_crf).to(self.device)
            mask2 = torch.from_numpy(pseudo_mask_np).to(self.device)

            # Skip if CRF drastically changed the mask
            if IoU(mask1, mask2) < 0.5:
                continue

            # Resize to original dimensions
            pseudo_mask_crf = np.uint8(pseudo_mask_crf * 255)
            pseudo_mask_crf = Image.fromarray(pseudo_mask_crf)
            pseudo_mask_crf = np.asarray(pseudo_mask_crf.resize((orig_width, orig_height)))

            # Binarize
            pseudo_mask_crf = (pseudo_mask_crf > 127).astype(np.uint8)
            masks_final.append(pseudo_mask_crf)

        if not masks_final:
            return np.zeros((0, orig_height, orig_width), dtype=np.uint8)

        return np.stack(masks_final).astype(np.uint8)