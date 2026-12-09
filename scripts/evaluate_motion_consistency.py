"""Evaluate CT-predicted motion against observed video motion."""

from pathlib import Path

import cv2
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

from src.dataset import (
    get_image_paths,
    load_image,
    get_timestamp
)

from src.features import (
    compute_gradients,
    compute_structure_tensor,
    shi_tomasi_response,
    select_features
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


def camera_matrix(cal):

    return np.array([
        [cal["fx"], 0, cal["cx"]],
        [0, cal["fy"], cal["cy"]],
        [0, 0, 1]
    ], dtype=np.float64)


def distortion_coefficients(cal):

    return np.array([
        cal["k1"],
        cal["k2"],
        0, 0, 0
    ], dtype=np.float64)


def rotate_pixels(points, angle, center):
    """Rotate pixel coordinates around the principal point."""

    theta = np.deg2rad(angle)

    R = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])

    center = np.asarray(center)

    return (
        (points - center) @ R.T + center
    )


def backproject_pixels(points, depth, cal):
    """Convert calibrated image pixels into 3D camera points."""

    beta = -cal["angle"] + cal["d_theta"]

    center = [cal["cx"], cal["cy"]]

    # Reverse optical rotation
    points_unrotated = rotate_pixels(
        points,
        -beta,
        center
    )

    # Reverse radial distortion
    normalized = cv2.undistortPoints(
        points_unrotated.reshape(-1, 1, 2),
        camera_matrix(cal),
        distortion_coefficients(cal)
    ).reshape(-1, 2)

    # Convert normalized coordinates to 3D
    points_3d = np.column_stack([
        normalized[:, 0] * depth,
        normalized[:, 1] * depth,
        depth
    ])

    return points_3d


def transform_points(points, T):

    return (
        points @ T[:3, :3].T
        + T[:3, 3]
    )


def project_pixels(points, cal):
    """Project 3D camera coordinates into calibrated pixels."""

    pixels, _ = cv2.projectPoints(
        points.astype(np.float64),
        np.zeros(3),
        np.zeros(3),
        camera_matrix(cal),
        distortion_coefficients(cal)
    )

    pixels = pixels.reshape(-1, 2)

    beta = -cal["angle"] + cal["d_theta"]

    pixels = rotate_pixels(
        pixels,
        beta,
        [cal["cx"], cal["cy"]]
    )

    return pixels


def render_ct(mesh, T_ct_camera, cal, H, W):

    position = T_ct_camera[:3, 3]
    R = T_ct_camera[:3, :3]

    forward = R[:, 2]
    up = -R[:, 1]

    Hr = H + 600
    Wr = W + 600

    focal_length = cal["fy"]

    vertical_fov = np.degrees(
        2 * np.arctan(Hr / (2 * focal_length))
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

    renderer.camera_position = [
        position,
        position + 50 * forward,
        up
    ]

    renderer.camera.parallel_projection = False
    renderer.camera.view_angle = vertical_fov

    renderer.camera.clipping_range = (
        0.1, 2000
    )

    renderer.show(auto_close=False)

    rendered = renderer.screenshot()

    depth = -renderer.get_image_depth(
        fill_value=np.nan,
        reset_camera_clipping_range=False
    )

    renderer.close()

    return calibrate_rendering(
        rendered,
        depth,
        cal,
        focal_length,
        output_shape=(H, W)
    )


def sample_depth(points, depth):
    """Sample CT depth at image coordinates."""

    H, W = depth.shape

    finite = np.isfinite(points).all(axis=1)

    valid = (
        finite
        & (points[:, 0] >= 0)
        & (points[:, 0] <= W - 1)
        & (points[:, 1] >= 0)
        & (points[:, 1] <= H - 1)
    )

    values = np.full(len(points), np.nan)

    ids = np.flatnonzero(valid)

    if len(ids):

        x = np.round(
            points[ids, 0]
        ).astype(int)

        y = np.round(
            points[ids, 1]
        ).astype(int)

        values[ids] = depth[y, x]

    valid &= np.isfinite(values)
    valid &= values > 0

    return values, valid


def main():

    sequence = "Left1End"

    frame_1 = 34270
    frame_2 = 34300

    calibration_path = Path(
        "../0-data/calibration_test/endo_cal.txt"
    )

    # ========================================
    # 1. Load both endoscopic images
    # ========================================

    paths = get_image_paths(sequence)

    path_1 = paths[frame_1]
    path_2 = paths[frame_2]

    image_1 = load_image(path_1)
    image_2 = load_image(path_2)

    H, W = image_1.shape[:2]

    timestamp_1 = get_timestamp(path_1)
    timestamp_2 = get_timestamp(path_2)

    print("Frame 1:", frame_1 + 1)
    print("Frame 2:", frame_2 + 1)

    print(
        "Time difference (seconds):",
        (timestamp_2 - timestamp_1) / 1e9
    )

    # ========================================
    # 2. Load optical calibration
    # ========================================

    cal_1 = load_frame_calibration(
        calibration_path,
        Path(path_1).name
    )

    cal_2 = load_frame_calibration(
        calibration_path,
        Path(path_2).name
    )

    # ========================================
    # 3. Load tracking transformations
    # ========================================

    camera_data = load_poses(
        ENDOSCOPE_POSE_DIR / f"{sequence}.txt"
    )

    anatomy_data = load_poses(
        ANATOMY_POSE_DIR / f"{sequence}_anatomy.txt"
    )

    def get_ct_camera_pose(timestamp):

        T_ot_camera = interpolate_pose(
            timestamp,
            *camera_data
        )

        T_ot_anatomy = interpolate_pose(
            timestamp,
            *anatomy_data
        )

        # Candidate CT registration convention
        return (
            np.linalg.inv(T_ot_anatomy)
            @ T_ot_camera
        )

    T_ct_camera_1 = get_ct_camera_pose(
        timestamp_1
    )

    T_ct_camera_2 = get_ct_camera_pose(
        timestamp_2
    )

    # Transform from camera 1 into camera 2
    T_camera2_camera1 = (
        np.linalg.inv(T_ct_camera_2)
        @ T_ct_camera_1
    )

    print("\nRelative camera transformation:")
    print(T_camera2_camera1)

    print(
        "Camera translation magnitude (mm):",
        np.linalg.norm(
            T_camera2_camera1[:3, 3]
        )
    )

    # ========================================
    # 4. Generate CT renderings
    # ========================================

    mesh = pv.read(
        "outputs/meshes/ct_refined.vtp"
    )

    print("\nRendering first CT view...")

    render_1, depth_1 = render_ct(
        mesh,
        T_ct_camera_1,
        cal_1,
        H, W
    )

    print("Rendering second CT view...")

    render_2, depth_2 = render_ct(
        mesh,
        T_ct_camera_2,
        cal_2,
        H, W
    )

    # ========================================
    # 5. Construct FOV mask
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
    # 6. Detect structural features
    # ========================================

    Ix, Iy = compute_gradients(image_1)

    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy, sigma=2.0
    )

    response = shi_tomasi_response(
        Mxx, Myy, Mxy
    )

    points_1, scores = select_features(
        response,
        fov_mask,
        threshold=0.01,
        window_size=15,
        max_features=300
    )

    points_1 = np.asarray(
        points_1,
        dtype=np.float32
    ).reshape(-1, 2)

    print("\nDetected features:", len(points_1))

    if len(points_1) == 0:
        print("No usable features.")
        return

    # ========================================
    # 7. Track features in actual video
    # ========================================

    gray_1 = cv2.cvtColor(
        image_1,
        cv2.COLOR_RGB2GRAY
    )

    gray_2 = cv2.cvtColor(
        image_2,
        cv2.COLOR_RGB2GRAY
    )

    lk_parameters = dict(
        winSize=(31, 31),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_COUNT
            | cv2.TERM_CRITERIA_EPS,
            30,
            0.01
        )
    )

    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        gray_1,
        gray_2,
        points_1.reshape(-1, 1, 2),
        None,
        **lk_parameters
    )

    if tracked is None:
        print("Optical flow failed.")
        return

    points_2 = tracked.reshape(-1, 2)

    # Forward-backward consistency check
    backward, status_back, _ = (
        cv2.calcOpticalFlowPyrLK(
            gray_2,
            gray_1,
            tracked,
            None,
            **lk_parameters
        )
    )

    if backward is None:
        print("Backward optical flow failed.")
        return

    fb_error = np.linalg.norm(
        backward.reshape(-1, 2) - points_1,
        axis=1
    )

    tracking_valid = (
        status.ravel().astype(bool)
        & status_back.ravel().astype(bool)
        & np.isfinite(points_2).all(axis=1)
        & (fb_error < 1.5)
    )

    tracking_valid &= (
        (points_2[:, 0] - cx)**2
        + (points_2[:, 1] - cy)**2
        <= radius**2
    )

    print(
        "Reliable optical flow tracks:",
        tracking_valid.sum()
    )

    # ========================================
    # 8. Associate features with CT depth
    # ========================================

    Z1, depth_valid = sample_depth(
        points_1,
        depth_1
    )

    valid = tracking_valid & depth_valid

    p1 = points_1[valid]
    p2 = points_2[valid]

    Z1 = Z1[valid]

    print(
        "Tracks with valid CT depth:",
        len(p1)
    )

    if len(p1) == 0:
        print("No jointly valid observations.")
        return

    # ========================================
    # 9. Back-project into 3D
    # ========================================

    X_camera1 = backproject_pixels(
        p1,
        Z1,
        cal_1
    )

    # ========================================
    # 10. Transform into the second camera
    # ========================================

    X_camera2 = transform_points(
        X_camera1,
        T_camera2_camera1
    )

    front = X_camera2[:, 2] > 0

    X_camera2 = X_camera2[front]
    p1 = p1[front]
    p2 = p2[front]

    if len(p1) == 0:
        print("No points in front of second camera.")
        return

    # ========================================
    # 11. Predict pixel location
    # ========================================

    predicted_2 = project_pixels(
        X_camera2,
        cal_2
    )

    # ========================================
    # 12. Check predicted surface visibility
    # ========================================

    Z2_rendered, valid_2 = sample_depth(
        predicted_2,
        depth_2
    )

    Z2_predicted = X_camera2[:, 2]

    depth_difference = np.abs(
        Z2_rendered - Z2_predicted
    )

    # Reject points whose predicted depth does
    # not agree with the second CT rendering.
    visibility_valid = (
        valid_2
        & (depth_difference < 2.0)
    )

    visibility_valid &= (
        (predicted_2[:, 0] - cx)**2
        + (predicted_2[:, 1] - cy)**2
        <= radius**2
    )

    p1 = p1[visibility_valid]
    p2 = p2[visibility_valid]

    predicted_2 = predicted_2[
        visibility_valid
    ]

    print(
        "Tracks passing visibility check:",
        len(p1)
    )

    if len(p1) == 0:
        print("No tracks passed visibility check.")
        return

    # ========================================
    # 13. Compare observed and predicted motion
    # ========================================

    observed_motion = p2 - p1

    predicted_motion = predicted_2 - p1

    motion_errors = np.linalg.norm(
        observed_motion - predicted_motion,
        axis=1
    )

    observed_magnitude = np.linalg.norm(
        observed_motion,
        axis=1
    )

    predicted_magnitude = np.linalg.norm(
        predicted_motion,
        axis=1
    )

    # Zero-motion baseline
    baseline_errors = observed_magnitude

    rms = np.sqrt(
        np.mean(motion_errors**2)
    )

    baseline_rms = np.sqrt(
        np.mean(baseline_errors**2)
    )

    # Compare motion directions when both
    # vectors have meaningful magnitude.
    directional_valid = (
        (observed_magnitude > 1)
        & (predicted_magnitude > 1)
    )

    direction_errors = np.array([])

    if directional_valid.any():

        dot_products = np.sum(
            observed_motion[directional_valid]
            * predicted_motion[directional_valid],
            axis=1
        )

        denominators = (
            observed_magnitude[directional_valid]
            * predicted_magnitude[directional_valid]
        )

        cos_angles = np.clip(
            dot_products / denominators,
            -1, 1
        )

        direction_errors = np.degrees(
            np.arccos(cos_angles)
        )

    print("\nMOTION CONSISTENCY RESULTS")

    print("Evaluated features:", len(p1))

    print(
        "Mean observed displacement (px):",
        observed_magnitude.mean()
    )

    print(
        "Mean predicted displacement (px):",
        predicted_magnitude.mean()
    )

    print(
        "Mean motion error (px):",
        motion_errors.mean()
    )

    print(
        "Median motion error (px):",
        np.median(motion_errors)
    )

    print("RMS motion error (px):", rms)

    print(
        "Zero-motion baseline RMS (px):",
        baseline_rms
    )

    print(
        "Within 5 pixels (%):",
        100 * np.mean(motion_errors <= 5)
    )

    print(
        "Within 15 pixels (%):",
        100 * np.mean(motion_errors <= 15)
    )

    if len(direction_errors):

        print(
            "Mean direction error (degrees):",
            direction_errors.mean()
        )

    # ========================================
    # 14. Visualize both camera observations
    # ========================================

    render_1[~fov_mask] = 0
    render_2[~fov_mask] = 0

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 10)
    )

    axes[0, 0].imshow(image_1)
    axes[0, 0].set_title(
        f"Endoscopic frame {frame_1 + 1}"
    )

    axes[0, 1].imshow(image_2)
    axes[0, 1].set_title(
        f"Endoscopic frame {frame_2 + 1}"
    )

    axes[0, 2].imshow(image_1)
    axes[0, 2].set_title(
        "Observed and predicted motion"
    )

    axes[1, 0].imshow(render_1)
    axes[1, 0].set_title("Calibrated CT view 1")

    axes[1, 1].imshow(render_2)
    axes[1, 1].set_title("Calibrated CT view 2")

    # Draw motion vectors
    stride = max(1, len(p1) // 100)

    for i in range(0, len(p1), stride):

        u, v = p1[i]

        dx_obs, dy_obs = observed_motion[i]
        dx_pred, dy_pred = predicted_motion[i]

        axes[0, 2].arrow(
            u, v,
            dx_obs, dy_obs,
            color="cyan",
            width=0.8,
            head_width=5,
            length_includes_head=True
        )

        axes[0, 2].arrow(
            u, v,
            dx_pred, dy_pred,
            color="lime",
            width=0.8,
            head_width=5,
            length_includes_head=True
        )

    axes[0, 0].scatter(
        p1[:, 0],
        p1[:, 1],
        s=5,
        c="cyan"
    )

    axes[0, 1].scatter(
        p2[:, 0],
        p2[:, 1],
        s=5,
        c="cyan"
    )

    axes[0, 1].scatter(
        predicted_2[:, 0],
        predicted_2[:, 1],
        s=5,
        c="lime"
    )

    axes[1, 2].hist(
        motion_errors,
        bins=30,
        edgecolor="black"
    )

    axes[1, 2].axvline(
        np.median(motion_errors),
        color="red",
        linestyle="--",
        label="Median error"
    )

    axes[1, 2].set_title(
        "Motion error distribution"
    )

    axes[1, 2].set_xlabel(
        "Prediction error (pixels)"
    )

    axes[1, 2].set_ylabel(
        "Number of features"
    )

    axes[1, 2].legend()

    for i, ax in enumerate(axes.ravel()):

        if i != 5:
            ax.axis("off")

    fig.suptitle(
        f"CT-guided motion consistency | "
        f"RMS error: {rms:.2f} px\n"
        "Cyan: observed motion | Green: CT prediction",
        fontsize=15
    )

    plt.tight_layout()

    # ========================================
    # 15. Save experiment
    # ========================================

    output = Path(
        "outputs/motion_consistency"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    name = (
        f"{sequence}_"
        f"{frame_1 + 1}_{frame_2 + 1}"
    )

    fig.savefig(
        output / f"{name}.png",
        dpi=200
    )

    np.savez_compressed(
        output / f"{name}.npz",
        points_1=p1,
        observed_points_2=p2,
        predicted_points_2=predicted_2,
        observed_motion=observed_motion,
        predicted_motion=predicted_motion,
        motion_errors=motion_errors,
        direction_errors=direction_errors,
        rms=rms,
        baseline_rms=baseline_rms,
        T_ct_camera_1=T_ct_camera_1,
        T_ct_camera_2=T_ct_camera_2,
        T_camera2_camera1=T_camera2_camera1
    )

    print("\nResults saved:", output.resolve())

    plt.show()


if __name__ == "__main__":
    main()