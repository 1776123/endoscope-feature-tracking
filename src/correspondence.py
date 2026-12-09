"""CT-to-endoscopic contour correspondence."""

import numpy as np

from scipy.ndimage import (
    distance_transform_edt,
    map_coordinates
)

def compute_distance_field(edge_mask):
    """
    Compute distance to nearest observed edge.

    Also return nearest-edge indices.
    """

    if not edge_mask.any():
        raise ValueError("No observed edges detected.")

    distances, indices = distance_transform_edt(
        ~edge_mask.astype(bool),
        return_indices=True
    )

    return distances, indices

def match_contours(
    projected_points,
    distance_field,
    nearest_indices,
    max_distance=15
):
    """
    Match projected CT contour points to nearby
    observed endoscopic edge pixels.

    projected_points: (N, 2), x-y order.
    """

    points = np.asarray(projected_points)

    height, width = distance_field.shape

    valid = (
        np.isfinite(points).all(axis=1)
        & (points[:, 0] >= 0)
        & (points[:, 0] <= width - 1)
        & (points[:, 1] >= 0)
        & (points[:, 1] <= height - 1)
    )

    matches = np.full(
        points.shape,
        np.nan
    )

    errors = np.full(
        len(points),
        np.inf
    )

    if not valid.any():
        return matches, errors, valid

    ids = np.flatnonzero(valid)

    x = points[ids, 0]
    y = points[ids, 1]

    # Bilinear distance sampling
    distances = map_coordinates(
        distance_field,
        [y, x],
        order=1
    )

    # Nearest integer pixel
    xi = np.round(x).astype(int)
    yi = np.round(y).astype(int)

    nearest_y = nearest_indices[0, yi, xi]
    nearest_x = nearest_indices[1, yi, xi]

    matches[ids] = np.column_stack([
        nearest_x,
        nearest_y
    ])

    errors[ids] = distances

    accepted = valid & (errors <= max_distance)

    return matches, errors, accepted