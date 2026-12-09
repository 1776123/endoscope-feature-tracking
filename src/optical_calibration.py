"""Frame-specific ESS-IO optical calibration."""

import cv2
import numpy as np


def load_frame_calibration(path, image_filename):
    """Retrieve calibration parameters for a specific image."""

    with open(path, "r") as f:

        for line in f:

            if line.startswith("#") or not line.strip():
                continue

            values = line.split()

            if values[0] != image_filename:
                continue

            fx, fy, cx, cy, k1, k2, angle, center_x, center_y = (
                map(float, values[1:])
            )

            if fx <= 0 or fy <= 0 or cx == -1 or cy == -1:
                raise ValueError("Invalid frame calibration.")

            return {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "k1": k1,
                "k2": k2,
                "angle": angle,
                "center_x": center_x,
                "center_y": center_y,
                "d_theta": -1.09
            }

    raise ValueError(
        f"No calibration found for {image_filename}"
    )


def create_calibration_maps(
    H,
    W,
    calibration,
    render_focal_length,
    render_shape=None
):
    """
    Map calibrated endoscopic pixels back into
    the ideal pinhole rendering.

    Returns:
        map_x, map_y: source sampling coordinates
    """

    fx = calibration["fx"]
    fy = calibration["fy"]

    cx = calibration["cx"]
    cy = calibration["cy"]

    k1 = calibration["k1"]
    k2 = calibration["k2"]

    angle = calibration["angle"]
    d_theta = calibration["d_theta"]

    beta = np.deg2rad(-angle + d_theta)

    # Output pixel coordinates
    v, u = np.indices(
        (H, W),
        dtype=np.float64
    )

    # Coordinates relative to principal point
    du = u - cx
    dv = v - cy

    # Inverse optical rotation
    cos_b = np.cos(beta)
    sin_b = np.sin(beta)

    u_distorted = (
        cos_b * du + sin_b * dv + cx
    )

    v_distorted = (
        -sin_b * du + cos_b * dv + cy
    )

    # Intrinsic matrix of actual endoscope
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.array([
        k1, k2, 0, 0, 0
    ], dtype=np.float64)

    distorted_pixels = np.stack(
        [u_distorted, v_distorted],
        axis=-1
    ).reshape(-1, 1, 2)

    normalized = cv2.undistortPoints(
        distorted_pixels,
        K,
        distortion
    ).reshape(H, W, 2)

    x = normalized[:, :, 0]
    y = normalized[:, :, 1]

    # Project into the ideal PyVista rendering
    Hr, Wr = render_shape or (H, W)

    map_x = (
        render_focal_length * x + (Wr - 1) / 2
    )

    map_y = (
        render_focal_length * y + (Hr - 1) / 2
    )

    return (
        map_x.astype(np.float32),
        map_y.astype(np.float32)
    )


def calibrate_rendering(
    rendered,
    depth,
    calibration,
    render_focal_length,
    output_shape=None
):
    """Transform ideal rendering into calibrated image space."""

    Hr, Wr = rendered.shape[:2]
    H, W = output_shape or (Hr, Wr)

    map_x, map_y = create_calibration_maps(
        H,
        W,
        calibration,
        render_focal_length,
        render_shape=(Hr, Wr)
    )

    calibrated_image = cv2.remap(
        rendered,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # Nearest-neighbor interpolation preserves
    # depth discontinuities instead of averaging
    # foreground and background depths.
    calibrated_depth = cv2.remap(
        depth.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan")
    )

    return calibrated_image, calibrated_depth