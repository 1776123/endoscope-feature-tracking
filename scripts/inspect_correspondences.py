"""Exploratory CT-to-endoscopic contour correspondence."""

from pathlib import Path

import cv2
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

from scipy.ndimage import binary_erosion

from src.dataset import get_image_paths, load_image

from src.features import (
    compute_gradients,
    compute_structure_tensor
)

from src.edges import compute_edge_response

from src.correspondence import (
    compute_distance_field,
    match_contours
)

from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():

    sequence = "Left1End"
    frame_index = 34270

    # ----------------------------------------
    # 1. Load CT mesh and endoscopic image
    # ----------------------------------------

    mesh = pv.read("outputs/meshes/ct_refined.vtp")

    paths = get_image_paths(sequence)
    image = load_image(paths[frame_index])

    H, W = image.shape[:2]

    print("Mesh triangles:", mesh.n_cells)
    print("Image dimensions:", W, H)

    # ----------------------------------------
    # 2. Extract observed endoscopic edges
    # ----------------------------------------

    Ix, Iy = compute_gradients(image)

    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy, sigma=2.0
    )

    strength, coherence, orientation = (
        compute_edge_response(Mxx, Myy, Mxy)
    )

    y, x = np.ogrid[:H, :W]

    cx, cy = FOV_CENTER
    radius = FOV_RADIUS - FOV_MARGIN

    fov_mask = (
        (x - cx)**2 + (y - cy)**2 <= radius**2
    )

    threshold = np.percentile(
        strength[fov_mask], 90
    )

    video_edges = (
        (strength > threshold)
        & (coherence > 0.7)
        & fov_mask
    )

    distance_field, nearest_indices = (
        compute_distance_field(video_edges)
    )

    # ----------------------------------------
    # 3. Manually position virtual camera
    # ----------------------------------------

    plotter = pv.Plotter(
        window_size=(W, H)
    )

    plotter.add_mesh(
        mesh,
        color="ivory",
        smooth_shading=True
    )

    # Approximate vertical field of view
    fy = 745.71

    vertical_fov = np.degrees(
        2 * np.arctan(H / (2 * fy))
    )

    plotter.camera.view_angle = vertical_fov

    plotter.add_text(
        "Position camera near anatomy. Press Q when ready.",
        font_size=12
    )

    plotter.show(auto_close=False)

    camera = plotter.camera_position

    print("\nSelected virtual camera:")
    print(camera)

    plotter.close()

    # ----------------------------------------
    # 4. Render CT from selected viewpoint
    # ----------------------------------------

    renderer = pv.Plotter(
        off_screen=True,
        window_size=(W, H)
    )

    renderer.add_mesh(
        mesh,
        color="ivory",
        smooth_shading=True
    )

    renderer.camera_position = camera
    renderer.camera.view_angle = vertical_fov

    renderer.show(auto_close=False)

    rendered = renderer.screenshot()

    depth = renderer.get_image_depth(
        fill_value=np.nan
    )

    renderer.close()

    # PyVista returns negative camera depth
    depth = -depth

    # ----------------------------------------
    # 5. Extract geometric contours
    # ----------------------------------------

    visible = np.isfinite(depth)

    safe_depth = np.where(
        visible, depth, 0
    )

    dz_du = cv2.Sobel(
        safe_depth,
        cv2.CV_64F,
        1, 0,
        ksize=3,
        scale=1/8
    )

    dz_dv = cv2.Sobel(
        safe_depth,
        cv2.CV_64F,
        0, 1,
        ksize=3,
        scale=1/8
    )

    depth_gradient = np.sqrt(
        dz_du**2 + dz_dv**2
    )

    interior = binary_erosion(visible)

    # Boundaries between anatomy and background
    silhouette = visible & ~interior

    # Internal depth discontinuities
    depth_edges = (
        (depth_gradient > 1.0)
        & interior
    )

    ct_edges = (
        (silhouette | depth_edges)
        & fov_mask
    )

    # ----------------------------------------
    # 6. Calculate correspondences
    # ----------------------------------------

    ys, xs = np.nonzero(ct_edges)

    projected_points = np.column_stack(
        [xs, ys]
    ).astype(float)

    if len(projected_points) == 0:
        print("No visible CT contours inside FOV.")
        return

    matches, errors, accepted = match_contours(
        projected_points,
        distance_field,
        nearest_indices,
        max_distance=15
    )

    # ----------------------------------------
    # 7. Quantitative results
    # ----------------------------------------

    print("\nCORRESPONDENCE RESULTS")

    print("CT contour points:", len(projected_points))
    print("Accepted matches:", accepted.sum())

    print(
        "Match rate:",
        accepted.mean() * 100,
        "%"
    )

    print(
        "Mean distance (all):",
        errors.mean(),
        "pixels"
    )

    if accepted.any():

        print(
            "Mean accepted distance:",
            errors[accepted].mean(),
            "pixels"
        )

        print(
            "RMS accepted distance:",
            np.sqrt(
                np.mean(errors[accepted]**2)
            ),
            "pixels"
        )

    # ----------------------------------------
    # 8. Visualize results
    # ----------------------------------------

    overlay = image.copy()

    # Cyan: observed video contours
    overlay[video_edges] = [0, 255, 255]

    # Green: predicted CT contours
    overlay[ct_edges] = [0, 255, 0]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Endoscopic image")

    axes[0, 1].imshow(rendered)
    axes[0, 1].set_title("Virtual CT camera")

    axes[0, 2].imshow(depth, cmap="turbo")
    axes[0, 2].set_title("CT depth map (mm)")

    axes[1, 0].imshow(video_edges, cmap="gray")
    axes[1, 0].set_title("Observed video edges")

    axes[1, 1].imshow(ct_edges, cmap="gray")
    axes[1, 1].set_title("Predicted CT contours")

    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title("Contour correspondence")

    # Draw a subset of accepted correspondences
    ids = np.flatnonzero(accepted)

    stride = max(1, len(ids) // 200)

    for i in ids[::stride]:

        p = projected_points[i]
        q = matches[i]

        axes[1, 2].plot(
            [p[0], q[0]],
            [p[1], q[1]],
            color="red",
            linewidth=0.6
        )

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()

    output = Path("outputs/correspondence")
    output.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output / "initial_correspondence.png",
        dpi=200
    )

    np.savez_compressed(
        output / "correspondence_data.npz",
        depth=depth,
        ct_edges=ct_edges,
        video_edges=video_edges,
        projected_points=projected_points,
        matches=matches,
        errors=errors,
        accepted=accepted,
        camera=np.asarray(camera)
    )

    plt.show()


if __name__ == "__main__":
    main()