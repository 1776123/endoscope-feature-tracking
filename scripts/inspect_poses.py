"""Inspect synchronized endoscope and anatomy poses."""

import numpy as np

from src.dataset import (
    get_image_paths,
    get_timestamp
)

from src.pose_loader import (
    load_poses,
    interpolate_pose
)

from config import (
    ENDOSCOPE_POSE_DIR,
    ANATOMY_POSE_DIR
)


def main():

    sequence = "Left1End"
    frame_index = 34270

    image_paths = get_image_paths(sequence)

    timestamp = get_timestamp(
        image_paths[frame_index]
    )

    camera_data = load_poses(
        ENDOSCOPE_POSE_DIR / f"{sequence}.txt"
    )

    anatomy_data = load_poses(
        ANATOMY_POSE_DIR / f"{sequence}_anatomy.txt"
    )

    print("Image timestamp:", timestamp)

    print("Camera tracking samples:", len(camera_data[0]))
    print("Anatomy tracking samples:", len(anatomy_data[0]))

    overlap_start = max(
        camera_data[0][0],
        anatomy_data[0][0]
    )

    overlap_end = min(
        camera_data[0][-1],
        anatomy_data[0][-1]
    )

    print("Overlap start:", overlap_start)
    print("Overlap end:", overlap_end)

    if not overlap_start <= timestamp <= overlap_end:
        print("Selected frame is outside tracking overlap.")
        return

    # Interpolate camera transformation
    T_ot_camera = interpolate_pose(
        timestamp,
        *camera_data
    )

    # Interpolate anatomy transformation
    T_ot_anatomy = interpolate_pose(
        timestamp,
        *anatomy_data
    )

    # Anatomy marker relative to camera
    T_camera_anatomy = (
        np.linalg.inv(T_ot_camera)
        @ T_ot_anatomy
    )

    print("\nCamera pose:")
    print(T_ot_camera)

    print("\nAnatomy pose:")
    print(T_ot_anatomy)

    print("\nAnatomy relative to camera:")
    print(T_camera_anatomy)

    print(
        "\nCamera-to-anatomy-marker distance (mm):",
        np.linalg.norm(T_camera_anatomy[:3, 3])
    )
    T_anatomy_camera = np.linalg.inv(T_camera_anatomy)

    print("\nCandidate camera pose in CT:")
    print(T_anatomy_camera)

    print("\nCandidate camera position:")
    print(T_anatomy_camera[:3, 3])
    import pyvista as pv

    mesh = pv.read("outputs/meshes/ct_refined.vtp")

    # Candidate camera position in CT coordinates
    position = T_anatomy_camera[:3, 3]

    # Camera orientation
    R = T_anatomy_camera[:3, :3]

    x_axis = R[:, 0]
    y_axis = R[:, 1]
    z_axis = R[:, 2]

    plotter = pv.Plotter()

    plotter.add_mesh(
        mesh,
        color="ivory",
        opacity=0.35
    )

    # Camera origin
    plotter.add_mesh(
        pv.Sphere(radius=3, center=position),
        color="red"
    )

    # Camera coordinate axes
    for direction, color in [
        (x_axis, "red"),
        (y_axis, "green"),
        (z_axis, "blue")
    ]:
        plotter.add_mesh(
            pv.Arrow(
                start=position,
                direction=direction,
                scale=30
            ),
            color=color
        )

    # Candidate optical viewing direction
    plotter.add_mesh(
        pv.Line(
            position,
            position + 100 * z_axis
        ),
        color="yellow",
        line_width=4
    )

    plotter.add_axes()
    plotter.show()
    renderer = pv.Plotter(
    window_size=(1920, 1080)
)

    renderer.add_mesh(
        mesh,
        color="ivory",
        smooth_shading=True
    )

    # Camera origin
    position = T_anatomy_camera[:3, 3]

    # Camera orientation
    R = T_anatomy_camera[:3, :3]

    # Positive Z is the assumed viewing direction
    forward = R[:, 2]

    # OpenCV Y points down; PyVista requires up
    up = -R[:, 1]

    # Define virtual camera pose
    renderer.camera_position = [
        position,
        position + 50 * forward,
        up
    ]

    # Approximate calibrated vertical field of view
    fy = 745.71
    H = 1080

    renderer.camera.view_angle = np.degrees(
        2 * np.arctan(H / (2 * fy))
    )

    renderer.camera.clipping_range = (0.1, 2000)

    renderer.add_text(
        "Tracking-derived endoscopic viewpoint"
    )

    renderer.show()
if __name__ == "__main__":
    main()

