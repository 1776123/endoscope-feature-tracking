"""Tracking-guided CT-to-endoscopic contour correspondence."""

from pathlib import Path

import cv2
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

from scipy.ndimage import binary_erosion

from src.dataset import (
    get_image_paths,
    load_image,
    get_timestamp
)

from src.features import (
    compute_gradients,
    compute_structure_tensor
)

from src.edges import compute_edge_response

from src.correspondence import (
    compute_distance_field,
    match_contours
)

from src.pose_loader import (
    load_poses,
    interpolate_pose
)

from config import (
    FOV_CENTER,
    FOV_RADIUS,
    FOV_MARGIN,
    ENDOSCOPE_POSE_DIR,
    ANATOMY_POSE_DIR
)


def main():

    sequence = "Left1End"
    frame_index = 34270

    # Camera parameters
    fx = 748.07
    fy = 745.71

    # Correspondence parameters
    max_match_distance = 15
    depth_gradient_threshold = 1.0

    # ========================================
    # 1. Load CT mesh and endoscopic image
    # ========================================

    mesh = pv.read("outputs/meshes/ct_refined.vtp")

    paths = get_image_paths(sequence)

    image_path = paths[frame_index]
    image = load_image(image_path)

    timestamp = get_timestamp(image_path)

    H, W = image.shape[:2]

    print("Frame:", frame_index + 1)
    print("Timestamp:", timestamp)
    print("Mesh triangles:", mesh.n_cells)
    print("Image dimensions:", W, H)

    # ========================================
    # 2. Construct endoscopic FOV mask
    # ========================================

    y, x = np.ogrid[:H, :W]

    cx, cy = FOV_CENTER
    radius = FOV_RADIUS - FOV_MARGIN

    fov_mask = (
        (x - cx)**2
        + (y - cy)**2
        <= radius**2
    )

    # ========================================
    # 3. Extract observed endoscopic edges
    # ========================================

    Ix, Iy = compute_gradients(image)

    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy,
        sigma=2.0
    )

    strength, coherence, orientation = (
        compute_edge_response(Mxx, Myy, Mxy)
    )

    threshold = np.percentile(
        strength[fov_mask],
        90
    )

    video_edges = (
        (strength > threshold)
        & (coherence > 0.7)
        & fov_mask
    )

    if not video_edges.any():
        print("No observed video edges.")
        return

    distance_field, nearest_indices = (
        compute_distance_field(video_edges)
    )

    # ========================================
    # 4. Load synchronized tracking poses
    # ========================================

    camera_data = load_poses(
        ENDOSCOPE_POSE_DIR / f"{sequence}.txt"
    )

    anatomy_data = load_poses(
        ANATOMY_POSE_DIR / f"{sequence}_anatomy.txt"
    )

    T_ot_camera = interpolate_pose(
        timestamp,
        *camera_data
    )

    T_ot_anatomy = interpolate_pose(
        timestamp,
        *anatomy_data
    )

    # ========================================
    # 5. Calculate camera pose in CT coordinates
    # ========================================

    # Working hypothesis:
    # Anatomy tracking poses incorporate
    # the CT registration transformation.

    T_ct_camera = (
        np.linalg.inv(T_ot_anatomy)
        @ T_ot_camera
    )

    position = T_ct_camera[:3, 3]
    R = T_ct_camera[:3, :3]

    # Camera viewing direction
    forward = R[:, 2]

    # OpenCV camera Y points down;
    # PyVista requires an upward direction.
    up = -R[:, 1]

    camera = [
        position,
        position + 50 * forward,
        up
    ]

    print("\nCandidate camera-to-CT transform:")
    print(T_ct_camera)

    print("\nCamera position (mm):")
    print(position)

    print("\nCamera viewing direction:")
    print(forward)

    # Approximate centered pinhole camera
    vertical_fov = np.degrees(
        2 * np.arctan(H / (2 * fy))
    )

    print("\nVertical FOV (degrees):")
    print(vertical_fov)

    # ========================================
    # 6. Render visible CT anatomy
    # ========================================

    renderer = pv.Plotter(
        off_screen=True,
        window_size=(W, H)
    )

    renderer.add_mesh(
        mesh,
        color="ivory",
        smooth_shading=True
    )

    renderer.set_background("black")

    renderer.camera_position = camera

    renderer.camera.parallel_projection = False

    renderer.camera.view_angle = vertical_fov

    renderer.camera.clipping_range = (
        0.1, 2000
    )

    renderer.show(auto_close=False)

    rendered = renderer.screenshot()

    depth = renderer.get_image_depth(
        fill_value=np.nan,
        reset_camera_clipping_range=False
    )

    renderer.close()

    # PyVista uses negative camera depth
    depth = -depth

    visible = (
        np.isfinite(depth)
        & (depth > 0)
    )

    if not visible.any():
        print("No visible CT geometry.")
        return

    # Restrict rendered image to endoscopic FOV
    rendered[~fov_mask] = 0

    visible_fov = visible & fov_mask

    if not visible_fov.any():
        print("No visible geometry inside FOV.")
        return

    valid_depths = depth[visible_fov]

    print("\nDEPTH STATISTICS")

    print(
        "Minimum depth (mm):",
        np.min(valid_depths)
    )

    print(
        "Median depth (mm):",
        np.median(valid_depths)
    )

    print(
        "Maximum depth (mm):",
        np.max(valid_depths)
    )

    print(
        "Visible FOV coverage (%):",
        100 * visible_fov.sum() / fov_mask.sum()
    )

    # ========================================
    # 7. Extract geometric CT contours
    # ========================================

    safe_depth = np.where(
        visible,
        depth,
        0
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

    interior = binary_erosion(
        visible,
        structure=np.ones((3, 3))
    )

    # Boundaries between visible geometry
    # and empty background
    silhouette = visible & ~interior

    # Depth discontinuities within geometry
    depth_edges = (
        (depth_gradient > depth_gradient_threshold)
        & interior
    )

    ct_edges = (
        (silhouette | depth_edges)
        & fov_mask
    )

    # ========================================
    # 8. Find contour correspondences
    # ========================================

    ys, xs = np.nonzero(ct_edges)

    projected_points = np.column_stack(
        [xs, ys]
    ).astype(float)

    if len(projected_points) == 0:
        print("No CT contours inside FOV.")
        return

    matches, errors, accepted = match_contours(
        projected_points,
        distance_field,
        nearest_indices,
        max_distance=max_match_distance
    )

    # ========================================
    # 9. Quantitative results
    # ========================================

    print("\nCORRESPONDENCE RESULTS")

    print(
        "Observed video edge pixels:",
        video_edges.sum()
    )

    print(
        "Predicted CT edge pixels:",
        len(projected_points)
    )

    print(
        "Accepted matches:",
        accepted.sum()
    )

    print(
        "Match rate (%):",
        100 * accepted.mean()
    )

    print(
        "Mean distance, all points (px):",
        errors.mean()
    )

    print(
        "Median distance, all points (px):",
        np.median(errors)
    )

    print(
        "RMS distance, all points (px):",
        np.sqrt(np.mean(errors**2))
    )

    if accepted.any():

        print(
            "Mean accepted distance (px):",
            errors[accepted].mean()
        )

        print(
            "RMS accepted distance (px):",
            np.sqrt(
                np.mean(errors[accepted]**2)
            )
        )

    # ========================================
    # 10. Generate correspondence overlay
    # ========================================

    overlay = image.copy()

    # Cyan: observed video edges
    overlay[video_edges] = [0, 255, 255]

    # Green: predicted CT contours
    overlay[ct_edges] = [0, 255, 0]

    # Yellow: overlapping edge pixels
    overlay[video_edges & ct_edges] = [
        255, 255, 0
    ]

    # Mask depth map outside effective FOV
    display_depth = np.where(
        visible_fov,
        depth,
        np.nan
    )

    # ========================================
    # 11. Display six-panel visualization
    # ========================================

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 10)
    )

    axes[0, 0].imshow(image)

    axes[0, 0].set_title(
        f"Endoscopic frame {frame_index + 1}"
    )

    axes[0, 1].imshow(rendered)

    axes[0, 1].set_title(
        "Tracking-derived CT view"
    )

    depth_plot = axes[0, 2].imshow(
        display_depth,
        cmap="turbo"
    )

    axes[0, 2].set_title(
        "CT depth map (mm)"
    )

    fig.colorbar(
        depth_plot,
        ax=axes[0, 2],
        fraction=0.046,
        pad=0.04
    )

    axes[1, 0].imshow(
        video_edges,
        cmap="gray"
    )

    axes[1, 0].set_title(
        "Observed video edges"
    )

    axes[1, 1].imshow(
        ct_edges,
        cmap="gray"
    )

    axes[1, 1].set_title(
        "Predicted CT contours"
    )

    axes[1, 2].imshow(overlay)

    axes[1, 2].set_title(
        "Tracking-guided correspondence"
    )

    # Draw a subset of accepted matches
    ids = np.flatnonzero(accepted)

    stride = max(
        1,
        len(ids) // 200
    )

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

    fig.suptitle(
        f"{sequence} | Frame {frame_index + 1} | "
        f"Match rate: {100 * accepted.mean():.1f}%",
        fontsize=15
    )

    plt.tight_layout()

    # ========================================
    # 12. Save experimental results
    # ========================================

    output = Path(
        "outputs/tracked_correspondence"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    name = f"{sequence}_{frame_index + 1}"

    fig.savefig(
        output / f"{name}.png",
        dpi=200
    )

    np.savez_compressed(
        output / f"{name}.npz",
        timestamp=timestamp,
        T_ct_camera=T_ct_camera,
        camera_position=position,
        rendered=rendered,
        depth=depth,
        visible=visible_fov,
        ct_edges=ct_edges,
        video_edges=video_edges,
        projected_points=projected_points,
        matches=matches,
        errors=errors,
        accepted=accepted
    )

    print("\nResults saved to:")
    print(output.resolve())

    plt.show()


if __name__ == "__main__":
    main()