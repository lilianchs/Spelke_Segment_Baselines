from abc import ABC, abstractmethod
import numpy as np
import torch
import h5py
from typing import Tuple, List, Dict, Optional
from pathlib import Path


class BaseSegmenter(ABC):
    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.model = None

    @abstractmethod
    def setup_model(self):
        pass

    @abstractmethod
    def segment(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """
        Perform segmentation on an image.

        Args:
            image: Input image as numpy array (H, W, 3)
            **kwargs: Additional method-specific parameters

        Returns:
            masks: Segmentation masks (N, H, W)
        """
        pass

    def process_dataset(self,
                        annotations_h5: str,
                        save_path: str,
                        **kwargs) -> None:
        dataset = h5py.File(annotations_h5, 'r')

        with h5py.File(save_path, "w") as h5f:
            for img_idx, img_name in enumerate(dataset.keys()):
                print(f"Processing {img_name}...")

                # Load image and ground truth
                image = dataset[img_name]
                rgb = image['rgb'][:]
                gt_segs = image['segment'][:]

                # Create group for this image
                img_grp = h5f.create_group(f"{img_name}")
                img_grp.create_dataset("rgb", data=rgb, compression="gzip")
                img_grp.create_dataset("segments_gt", data=gt_segs, compression="gzip")

                # Perform segmentation (implemented by subclasses)
                self._process_image(img_grp, rgb, gt_segs, image, **kwargs)

        dataset.close()
        print(f"Done writing all segments to '{save_path}'.")

    @abstractmethod
    def _process_image(self, img_grp, rgb, gt_segs, image_data, **kwargs):
        pass


class BasePointSegmenter(BaseSegmenter):
    """Base class for point-based segmentation methods."""

    def __init__(self, device: str = 'cuda'):
        super().__init__(device)

    @abstractmethod
    def segment_at_point(self,
                         image: np.ndarray,
                         point: np.ndarray,
                         **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment at a specific point.

        Args:
            image: Input image (H, W, 3)
            point: Point coordinates (x, y)

        Returns:
            mask: Binary mask (H, W)
            point: The point used for segmentation
        """
        pass

    def _process_image(self, img_grp, rgb, gt_segs, image_data,
                       num_offset_points=1, min_mag=10.0, max_mag=25.0, **kwargs):
        from segbench.utils.transforms import offset_single_centroid

        centroids = image_data['centroid'][:]

        for si, cent in enumerate(centroids):
            offsets = offset_single_centroid(
                cent, N=num_offset_points,
                min_mag=min_mag, max_mag=max_mag
            )
            seg_grp = img_grp.create_group(f"seg{si}")

            for pi, pt in enumerate(offsets):
                mask, pt_used = self.segment_at_point(
                    rgb, pt.detach().cpu().numpy(), **kwargs
                )

                pt_grp = seg_grp.create_group(f"pt{pi}")
                pt_grp.create_dataset("segment", data=mask, compression="gzip")
                pt_grp.create_dataset("centroid", data=pt_used, compression="gzip")


class BaseAutoSegmenter(BaseSegmenter):
    """Base class for automatic segmentation methods."""

    def __init__(self, device: str = 'cuda'):
        super().__init__(device)

    def _process_image(self, img_grp, rgb, gt_segs, image_data, **kwargs):
        masks = self.segment(rgb, **kwargs)
        img_grp.create_dataset("segment", data=masks, compression="gzip")