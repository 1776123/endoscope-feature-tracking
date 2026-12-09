"""CT anatomical surface extraction."""

import numpy as np

from skimage.measure import marching_cubes

from src.ct_loader import voxel_to_physical


def segment_bone(volume, threshold=300):
    """Initial high-density anatomy segmentation."""

    mask = volume >= threshold

    return mask


def extract_surface(mask, ct):
    """Extract triangular surface in physical CT coordinates."""

    vertices, faces, _, _ = marching_cubes(
        mask.astype(np.float32),
        level=0.5
    )

    # marching_cubes returns (z, y, x)
    # Convert to (x, y, z)
    vertices = vertices[:, ::-1]

    # Convert voxel indices into physical coordinates
    vertices = voxel_to_physical(vertices, ct)

    # Correct triangle winding after coordinate reordering
    if np.linalg.det(
        np.array(ct.GetDirection()).reshape(3, 3)
    ) > 0:
        faces = faces[:, ::-1]

    return vertices, faces