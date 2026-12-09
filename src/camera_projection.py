"""Projection of CT geometry into endoscopic images."""

import numpy as np
import cv2

from scipy.spatial.transform import Rotation

def pose_to_transform(translation, quaternion):
    """
    Construct a homogeneous rigid transformation.

    translation: meters
    quaternion: (qx, qy, qz, qw)

    Output translation is converted to millimeters.
    """

    T = np.eye(4)

    T[:3, :3] = Rotation.from_quat(
        quaternion
    ).as_matrix()

    T[:3, 3] = np.asarray(translation) * 1000

    return T

def transform_points(points, T):
    """Transform N 3D points."""

    R = T[:3, :3]
    t = T[:3, 3]

    return points @ R.T + t

def compose_ct_to_camera(
    T_ot_camera,
    T_ot_anatomy,
    T_anatomy_ct
):
    """Calculate CT-to-camera transformation."""

    return (
        np.linalg.inv(T_ot_camera)
        @ T_ot_anatomy
        @ T_anatomy_ct
    )

def project_points(
    points_ct,
    T_camera_ct,
    K,
    distortion,
    image_shape,
    fov_mask=None
):
    """
    Project 3D CT points into the endoscopic image.

    K: 3x3 intrinsic matrix.
    distortion: OpenCV distortion coefficients.
    """

    points_camera = transform_points(
        points_ct,
        T_camera_ct
    )

    height, width = image_shape[:2]

    pixels = np.full(
        (len(points_ct), 2),
        np.nan
    )

    # Only project points in front of camera
    front = points_camera[:, 2] > 0

    if not front.any():
        return pixels, front

    projected, _ = cv2.projectPoints(
        points_camera[front].astype(np.float64),
        np.zeros(3),
        np.zeros(3),
        K.astype(np.float64),
        distortion
    )

    pixels[front] = projected.reshape(-1, 2)

    u = pixels[:, 0]
    v = pixels[:, 1]

    valid = (
        front
        & (u >= 0)
        & (u <= width - 1)
        & (v >= 0)
        & (v <= height - 1)
    )

    if fov_mask is not None:

        indices = np.flatnonzero(valid)

        x = np.round(u[indices]).astype(int)
        y = np.round(v[indices]).astype(int)

        valid[indices] = fov_mask[y, x]

    return pixels, valid