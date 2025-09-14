import numpy as np
import torch
from typing import List, Tuple


def offset_single_centroid(centroid: np.ndarray,
                           N: int = 1,
                           min_mag: float = 10.0,
                           max_mag: float = 25.0) -> List[torch.Tensor]:
    if N == 1:
        # If only one point needed, return the centroid itself
        return [torch.tensor(centroid, dtype=torch.float32)]

    offset_points = []

    # Generate evenly spaced angles
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)

    for angle in angles:
        # Random magnitude between min and max
        magnitude = np.random.uniform(min_mag, max_mag)

        # Calculate offset
        dx = magnitude * np.cos(angle)
        dy = magnitude * np.sin(angle)

        # Apply offset to centroid
        offset_point = centroid + np.array([dx, dy])
        offset_points.append(torch.tensor(offset_point, dtype=torch.float32))

    return offset_points