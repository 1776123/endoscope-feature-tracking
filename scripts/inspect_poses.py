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


if __name__ == "__main__":
    main()