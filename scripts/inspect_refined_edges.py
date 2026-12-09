"""Inspect refined endoscopic anatomical contours."""

import matplotlib.pyplot as plt
import numpy as np

from src.dataset import get_image_paths, load_image
from src.field_of_view_mask import create_fov_mask

from src.features import (
    compute_gradients,
    compute_structure_tensor
)

from src.edges import compute_edge_response

from src.edge_refinement import (
    directional_nms,
    hysteresis_edges,
    remove_small_components
)

from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():

    sequence = "Left1End"
    frame_index = 34270

    sigma = 2.0
    high_percentile = 90
    low_ratio = 0.3
    coherence_threshold = 0.5
    min_size = 20

    image_paths = get_image_paths(sequence)
    image = load_image(image_paths[frame_index])

    mask = create_fov_mask(
        image.shape,
        FOV_CENTER,
        FOV_RADIUS,
        FOV_MARGIN
    )

    # Calculate structural information
    Ix, Iy = compute_gradients(image)

    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy, sigma=sigma
    )

    strength, coherence, orientation = (
        compute_edge_response(Mxx, Myy, Mxy)
    )

    # Localize edges
    suppressed = directional_nms(
        strength,
        orientation,
        mask
    )

    # Connect weak and strong edges
    edges = hysteresis_edges(
        suppressed,
        coherence,
        mask,
        high_percentile=high_percentile,
        low_ratio=low_ratio,
        coherence_threshold=coherence_threshold
    )

    # Remove small fragments
    refined_edges = remove_small_components(
        edges,
        min_size=min_size
    )

    # Visualize refined contours
    overlay = image.copy()
    overlay[refined_edges] = [0, 255, 255]

    print("Initial edge pixels:", np.count_nonzero(edges))
    print("Refined edge pixels:", np.count_nonzero(refined_edges))

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original image")

    axes[0, 1].imshow(
        np.where(mask, strength, 0),
        cmap="inferno",
        vmax=np.percentile(strength[mask], 99)
    )
    axes[0, 1].set_title("Edge strength")

    axes[0, 2].imshow(suppressed, cmap="inferno",
                      vmax=np.percentile(strength[mask], 99))
    axes[0, 2].set_title("Directional NMS")

    axes[1, 0].imshow(edges, cmap="gray")
    axes[1, 0].set_title("Hysteresis edges")

    axes[1, 1].imshow(refined_edges, cmap="gray")
    axes[1, 1].set_title("Refined contours")

    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title("Contour overlay")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()