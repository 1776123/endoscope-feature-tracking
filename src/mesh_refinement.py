"""CT segmentation and geometric mesh refinement."""

import numpy as np
import pyvista as pv

from scipy.ndimage import (
    label,
    binary_closing,
    generate_binary_structure
)

from src.surface_extraction import extract_surface

def filter_components(mask, spacing, min_volume_mm3=50):
    """
    Remove small disconnected foreground components.

    Connectivity: 6-connected neighbors in 3D.
    """

    structure = generate_binary_structure(3, 1)

    labels, num_components = label(
        mask,
        structure=structure
    )

    sizes = np.bincount(labels.ravel())

    # Convert voxel counts to physical volumes
    voxel_volume = np.prod(spacing)

    volumes = sizes * voxel_volume

    keep = volumes >= min_volume_mm3

    # Exclude background
    keep[0] = False

    filtered = keep[labels]

    print("Original components:", num_components)
    print("Retained components:", np.count_nonzero(keep))

    return filtered

def create_physical_kernel(radius_mm, spacing):
    """
    Create a morphological kernel with a specified
    physical radius in millimeters.
    """

    sx, sy, sz = spacing

    rx = int(np.ceil(radius_mm / sx))
    ry = int(np.ceil(radius_mm / sy))
    rz = int(np.ceil(radius_mm / sz))

    z, y, x = np.ogrid[
        -rz:rz+1,
        -ry:ry+1,
        -rx:rx+1
    ]

    kernel = (
        (x * sx)**2
        + (y * sy)**2
        + (z * sz)**2
        <= radius_mm**2
    )

    return kernel

def refine_segmentation(
    mask,
    spacing,
    min_volume_mm3=50,
    closing_radius_mm=0.4
):
    """Refine the binary CT segmentation."""

    mask = filter_components(
        mask,
        spacing,
        min_volume_mm3
    )

    if closing_radius_mm > 0:

        kernel = create_physical_kernel(
            closing_radius_mm,
            spacing
        )

        mask = binary_closing(
            mask,
            structure=kernel
        )

    return mask

def create_mesh(mask, ct):
    """Convert segmentation into a PyVista mesh."""

    vertices, faces = extract_surface(mask, ct)

    pv_faces = np.column_stack([
        np.full(len(faces), 3),
        faces
    ]).ravel()

    mesh = pv.PolyData(vertices, pv_faces)

    return mesh

def refine_mesh(
    mesh,
    smoothing_iterations=10,
    pass_band=0.1,
    reduction=0.5
):
    """Clean, smooth and simplify a triangular mesh."""

    mesh = mesh.clean()
    mesh = mesh.triangulate()

    if smoothing_iterations > 0:

        mesh = mesh.smooth_taubin(
            n_iter=smoothing_iterations,
            pass_band=pass_band,
            boundary_smoothing=False,
            feature_smoothing=False
        )

    if reduction > 0:

        mesh = mesh.decimate_pro(
            reduction=reduction,
            preserve_topology=True
        )

    mesh = mesh.compute_normals(
        cell_normals=True,
        point_normals=True,
        consistent_normals=True
    )

    return mesh