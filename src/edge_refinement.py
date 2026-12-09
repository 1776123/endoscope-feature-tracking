"""Refinement of structure tensor based anatomical edges."""

import numpy as np
import cv2

from scipy.ndimage import (
    binary_propagation,
    label
)


def directional_nms(strength, orientation, mask):
    """
    Thin edge responses along the dominant gradient direction.

    Inputs:
        strength: Edge strength map (H, W).
        orientation: Gradient normal orientation (H, W).
        mask: Boolean field-of-view mask (H, W).

    Output:
        suppressed: Refined edge strength map (H, W).
    """

    height, width = strength.shape

    y, x = np.indices(
        (height, width),
        dtype=np.float32
    )

    nx = np.cos(orientation).astype(np.float32)
    ny = np.sin(orientation).astype(np.float32)

    strength = strength.astype(np.float32)

    # Sample strength one pixel forward along gradient
    forward = cv2.remap(
        strength,
        x + nx,
        y + ny,
        interpolation=cv2.INTER_LINEAR
    )

    # Sample strength one pixel backward
    backward = cv2.remap(
        strength,
        x - nx,
        y - ny,
        interpolation=cv2.INTER_LINEAR
    )

    # Retain directional maxima
    maxima = (
        mask
        & (strength > 0)
        & (strength >= forward)
        & (strength >= backward)
    )

    suppressed = np.where(maxima, strength, 0)

    return suppressed


def hysteresis_edges(
    strength,
    coherence,
    mask,
    high_percentile=90,
    low_ratio=0.3,
    coherence_threshold=0.5
):
    """
    Retain strong edges and connected weak edges.
    """

    candidates = (
        mask
        & (strength > 0)
        & (coherence > coherence_threshold)
    )

    values = strength[candidates]

    if values.size == 0:
        return np.zeros_like(mask, dtype=bool)

    high = np.percentile(values, high_percentile)
    low = low_ratio * high

    strong_edges = candidates & (strength >= high)
    weak_edges = candidates & (strength >= low)

    # Propagate strong edges through connected weak edges
    edges = binary_propagation(
        strong_edges,
        structure=np.ones((3, 3)),
        mask=weak_edges
    )

    return edges


def remove_small_components(edge_mask, min_size=20):
    """
    Remove connected edge fragments containing
    fewer than min_size pixels.
    """

    labels, num_components = label(
        edge_mask,
        structure=np.ones((3, 3))
    )

    sizes = np.bincount(labels.ravel())

    keep = sizes >= min_size
    keep[0] = False

    return keep[labels]