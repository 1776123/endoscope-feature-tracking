"""Evaluate optical calibration for CT-video correspondence."""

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

from src.optical_calibration import (
    load_frame_calibration,
    calibrate_rendering
)

from config import (
    FOV_CENTER,
    FOV_RADIUS,
    FOV_MARGIN,
    ENDOSCOPE_POSE_DIR,
    ANATOMY_POSE_DIR
)


def extract_ct_edges(
    depth,
    fov_mask,
    threshold=1.0
):
    """Extract silhouettes and depth discontinuities."""

    visible = (
        np.isfinite(depth)
        & (depth > 0)
    )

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

    magnitude = np.sqrt(
        dz_du**2 + dz_dv**2
    )

    interior = binary_erosion(
        visible,
        structure=np.ones((3, 3))
    )

    silhouette = visible & ~interior

    depth_edges = (
        (magnitude > threshold)
        & interior
    )

    return (
        (silhouette | depth_edges)
        & fov_mask
    )


def evaluate_correspondence(
    ct_edges,
    distance_field,
    nearest_indices,
    label
):
    """Evaluate nearest-edge agreement."""

    ys, xs = np.nonzero(ct_edges)

    points = np.column_stack(
        [xs, ys]
    ).astype(float)

    if len(points) == 0:
        raise ValueError(
            f"No CT contours for {label}"
        )

    matches, errors, accepted = match_contours(
        points,
        distance_field,
        nearest_indices,
        max_distance=15
    )

    rate = 100 * accepted.mean()

    rms = np.sqrt(
        np.mean(errors**2)
    )

    print(f"\n{label.upper()}")
    print("Contour pixels:", len(points))
    print("Accepted matches:", accepted.sum())
    print("Match rate (%):", rate)
    print("Mean error (px):", errors.mean())
    print("Median error (px):", np.median(errors))
    print("RMS error (px):", rms)

    return {
        "points": points,
        "matches": matches,
        "errors": errors,
        "accepted": accepted,
        "rate": rate,
        "rms": rms
    }


def create_overlay(
    image,
    video_edges,
    ct_edges
):
    overlay = image.copy()

    # Cyan: observed video edges
    overlay[video_edges] = [0, 255, 255]

    # Green: projected CT contours
    overlay[ct_edges] = [0, 255, 0]

    # Yellow: exact overlap
    overlay[video_edges & ct_edges] = [
        255, 255, 0
    ]

    return overlay


def main():

    sequence = "Left1End"
    frame_index = 34270

    calibration_path = Path(
        "../0-data/calibration_test/endo_cal.txt"
    )

    # ========================================
    # 1. Load image and CT mesh
    # ========================================

    mesh = pv.read(
        "outputs/meshes/ct_refined.vtp"
    )

    paths = get_image_paths(sequence)

    image_path = paths[frame_index]
    image = load_image(image_path)

    timestamp = get_timestamp(image_path)

    H, W = image.shape[:2]

    print("Frame:", frame_index + 1)
    print("Timestamp:", timestamp)

    # ========================================
    # 2. Load frame-specific calibration
    # ========================================

    calibration = load_frame_calibration(
        calibration_path,
        Path(image_path).name
    )

    print("\nCALIBRATION")

    for key, value in calibration.items():
        print(key, "=", value)

    beta = (
        -calibration["angle"]
        + calibration["d_theta"]
    )

    print("Optical correction angle:", beta)

    # ========================================
    # 3. Construct FOV mask
    # ========================================

    y, x = np.ogrid[:H, :W]

    # Keep the same mask as the original
    # experiment for a fair comparison.
    cx_mask, cy_mask = FOV_CENTER

    radius = FOV_RADIUS - FOV_MARGIN

    fov_mask = (
        (x - cx_mask)**2
        + (y - cy_mask)**2
        <= radius**2
    )

    # ========================================
    # 4. Extract video edges
    # ========================================

    Ix, Iy = compute_gradients(image)

    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix,
        Iy,
        sigma=2.0
    )

    strength, coherence, orientation = (
        compute_edge_response(
            Mxx, Myy, Mxy
        )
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

    distance_field, nearest_indices = (
        compute_distance_field(video_edges)
    )

    # ========================================
    # 5. Load tracking transformations
    # ========================================

    camera_data = load_poses(
        ENDOSCOPE_POSE_DIR / f"{sequence}.txt"
    )

    anatomy_data = load_poses(
        ANATOMY_POSE_DIR
        / f"{sequence}_anatomy.txt"
    )

    T_ot_camera = interpolate_pose(
        timestamp,
        *camera_data
    )

    T_ot_anatomy = interpolate_pose(
        timestamp,
        *anatomy_data
    )

    # Candidate registered CT convention
    T_ct_camera = (
        np.linalg.inv(T_ot_anatomy)
        @ T_ot_camera
    )

    position = T_ct_camera[:3, 3]
    R = T_ct_camera[:3, :3]

    forward = R[:, 2]
    up = -R[:, 1]

    camera = [
        position,
        position + 50 * forward,
        up
    ]

    # ========================================
    # 6. Generate ideal pinhole rendering
    # ========================================

    render_focal_length = calibration["fy"]

    # Render a larger image so distortion can
    # pull in pixels outside the original frame.
    Hr = H + 600
    Wr = W + 600

    vertical_fov = np.degrees(
        2 * np.arctan(
            Hr / (2 * render_focal_length)
        )
    )

    renderer = pv.Plotter(
        off_screen=True,
        window_size=(Wr, Hr)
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

    full_render = renderer.screenshot()

    full_depth = -renderer.get_image_depth(
        fill_value=np.nan,
        reset_camera_clipping_range=False
    )

    renderer.close()

    # Crop the ideal rendering to the original
    # dimensions for our uncalibrated baseline.
    top = (Hr - H) // 2
    left = (Wr - W) // 2

    raw_render = full_render[
        top:top + H,
        left:left + W
    ].copy()

    raw_depth = full_depth[
        top:top + H,
        left:left + W
    ].copy()

    # ========================================
    # 7. Apply full optical correction
    # ========================================

    calibrated_render, calibrated_depth = (
        calibrate_rendering(
            full_render,
            full_depth,
            calibration,
            render_focal_length,
            output_shape=(H, W)
        )
    )

    # ========================================
    # 8. Extract both sets of CT contours
    # ========================================

    raw_ct_edges = extract_ct_edges(
        raw_depth,
        fov_mask
    )

    calibrated_ct_edges = extract_ct_edges(
        calibrated_depth,
        fov_mask
    )

    # ========================================
    # 9. Evaluate correspondence
    # ========================================

    raw_results = evaluate_correspondence(
        raw_ct_edges,
        distance_field,
        nearest_indices,
        "Uncalibrated"
    )

    calibrated_results = evaluate_correspondence(
        calibrated_ct_edges,
        distance_field,
        nearest_indices,
        "Calibrated"
    )

    improvement = (
        calibrated_results["rate"]
        - raw_results["rate"]
    )

    print(
        "\nMatch-rate change (percentage points):",
        improvement
    )

    # ========================================
    # 10. Prepare overlays
    # ========================================

    raw_overlay = create_overlay(
        image,
        video_edges,
        raw_ct_edges
    )

    calibrated_overlay = create_overlay(
        image,
        video_edges,
        calibrated_ct_edges
    )

    raw_render[~fov_mask] = 0

    calibrated_render[~fov_mask] = 0

    raw_display_depth = np.where(
        fov_mask,
        raw_depth,
        np.nan
    )

    calibrated_display_depth = np.where(
        fov_mask,
        calibrated_depth,
        np.nan
    )

    # Shared color scale for depth comparison
    depths = np.concatenate([
        raw_display_depth[
            np.isfinite(raw_display_depth)
        ],
        calibrated_display_depth[
            np.isfinite(calibrated_display_depth)
        ]
    ])

    vmin, vmax = np.percentile(
        depths,
        [1, 99]
    )

    # ========================================
    # 11. Display comparison
    # ========================================

    fig, axes = plt.subplots(
        3, 3,
        figsize=(18, 13)
    )

    axes[0, 0].imshow(image)
    axes[0, 0].set_title(
        "Original endoscopic image"
    )

    axes[0, 1].imshow(raw_render)
    axes[0, 1].set_title(
        "Uncalibrated CT view"
    )

    axes[0, 2].imshow(calibrated_render)
    axes[0, 2].set_title(
        "Calibrated CT view"
    )

    axes[1, 0].imshow(
        video_edges,
        cmap="gray"
    )

    axes[1, 0].set_title(
        "Observed video edges"
    )

    axes[1, 1].imshow(
        raw_display_depth,
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    axes[1, 1].set_title(
        "Uncalibrated depth"
    )

    depth_plot = axes[1, 2].imshow(
        calibrated_display_depth,
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    axes[1, 2].set_title(
        "Calibrated depth"
    )

    fig.colorbar(
        depth_plot,
        ax=[axes[1, 1], axes[1, 2]],
        label="Depth (mm)",
        fraction=0.025
    )

    # Compare extracted CT contours
    contour_comparison = np.zeros(
        (H, W, 3),
        dtype=np.uint8
    )

    contour_comparison[raw_ct_edges] = [
        255, 0, 255
    ]

    contour_comparison[calibrated_ct_edges] = [
        0, 255, 0
    ]

    contour_comparison[
        raw_ct_edges & calibrated_ct_edges
    ] = [255, 255, 255]

    axes[2, 0].imshow(contour_comparison)

    axes[2, 0].set_title(
        "CT contours: raw (magenta), "
        "calibrated (green)"
    )

    axes[2, 1].imshow(raw_overlay)

    axes[2, 1].set_title(
        f"Uncalibrated: "
        f"{raw_results['rate']:.1f}%"
    )

    axes[2, 2].imshow(calibrated_overlay)

    axes[2, 2].set_title(
        f"Calibrated: "
        f"{calibrated_results['rate']:.1f}%"
    )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"Optical calibration comparison | "
        f"{sequence} | Frame {frame_index + 1}",
        fontsize=17
    )

    fig.subplots_adjust(
        hspace=0.2,
        wspace=0.08
    )

    # ========================================
    # 12. Save results
    # ========================================

    output = Path(
        "outputs/calibrated_correspondence"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    name = f"{sequence}_{frame_index + 1}"

    fig.savefig(
        output / f"{name}.png",
        dpi=200,
        bbox_inches="tight"
    )

    np.savez_compressed(
        output / f"{name}.npz",
        timestamp=timestamp,
        T_ct_camera=T_ct_camera,
        raw_depth=raw_depth,
        calibrated_depth=calibrated_depth,
        raw_ct_edges=raw_ct_edges,
        calibrated_ct_edges=calibrated_ct_edges,
        video_edges=video_edges,
        raw_errors=raw_results["errors"],
        calibrated_errors=calibrated_results["errors"],
        raw_rate=raw_results["rate"],
        calibrated_rate=calibrated_results["rate"]
    )

    print("\nResults saved:", output.resolve())

    plt.show()


if __name__ == "__main__":
    main()