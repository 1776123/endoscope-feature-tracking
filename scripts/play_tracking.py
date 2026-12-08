"""Visualize structural feature tracking across endoscopic frames."""

import cv2
import numpy as np
import time

from src.dataset import get_image_paths, load_image
from src.field_of_view_mask import create_fov_mask

from src.features import (
    compute_gradients,
    compute_structure_tensor,
    shi_tomasi_response,
    select_features
)

from src.tracking import (
    normalize_structure_tensor,
    track_features
)

from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def process_frame(image, sigma):
    """Calculate normalized structural representation."""

    Ix, Iy = compute_gradients(image)

    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy, sigma=sigma
    )

    tensor = normalize_structure_tensor(Mxx, Myy, Mxy)

    return tensor, Mxx, Myy, Mxy


def main():

    # Experiment parameters
    sequence = "Left1End"

    start_frame = 34270
    num_frames = 120
    frame_gap = 1

    sigma = 1.5
    patch_radius = 7
    search_radius = 10

    trail_length = 20

    image_paths = get_image_paths(sequence)

    # Load initial frame
    image = load_image(image_paths[start_frame])

    mask = create_fov_mask(
        image.shape,
        FOV_CENTER,
        FOV_RADIUS,
        FOV_MARGIN
    )

    # Process initial frame
    previous_tensor, Mxx, Myy, Mxy = process_frame(
        image, sigma
    )

    # Detect initial features
    response = shi_tomasi_response(Mxx, Myy, Mxy)

    points, scores = select_features(response, mask)

    initial_count = len(points)

    # Store trajectory of each feature
    trajectories = [[point.copy()] for point in points]

    window = "Structural Feature Tracking"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1000, 650)

    end_frame = min(
        start_frame + num_frames,
        len(image_paths)
    )

    for frame_index in range(
        start_frame + frame_gap,
        end_frame,
        frame_gap
    ):

        start_time = time.perf_counter()

        # Load and process next frame
        image = load_image(image_paths[frame_index])

        current_tensor, _, _, _ = process_frame(
            image, sigma
        )

        # Track features from previous frame
        new_points, errors, valid = track_features(
            previous_tensor,
            current_tensor,
            points,
            patch_radius=patch_radius,
            search_radius=search_radius,
            mask=mask
        )

        # Remove invalid tracks
        points = new_points[valid]

        trajectories = [
            trajectory
            for trajectory, keep in zip(trajectories, valid)
            if keep
        ]

        if len(points) == 0:
            print("All features lost.")
            break

        # Update feature trajectories
        for trajectory, point in zip(trajectories, points):

            trajectory.append(point.copy())

            if len(trajectory) > trail_length:
                trajectory.pop(0)

        # Prepare visualization
        display = cv2.cvtColor(
            image, cv2.COLOR_RGB2BGR
        )

        for trajectory in trajectories:

            trail = np.array(
                trajectory, dtype=np.int32
            ).reshape(-1, 1, 2)

            # Draw historical motion trajectory
            if len(trail) > 1:
                cv2.polylines(
                    display,
                    [trail],
                    False,
                    (0, 255, 255),
                    2
                )

            # Draw current feature location
            x, y = trajectory[-1].astype(int)

            cv2.circle(
                display,
                (x, y),
                4,
                (0, 255, 0),
                -1
            )

        runtime = time.perf_counter() - start_time

        survival = 100 * len(points) / initial_count

        information = (
            f"Frame: {frame_index + 1} | "
            f"Features: {len(points)}/{initial_count} | "
            f"Survival: {survival:.1f}%"
        )

        cv2.putText(
            display,
            information,
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Processing: {runtime:.3f} s/frame",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(window, display)

        # Update reference for next iteration
        previous_tensor = current_tensor

        # Playback controls
        key = cv2.waitKey(33) & 0xFF

        if key == ord("q"):
            break

        elif key == ord(" "):

            # Pause until space is pressed again
            while True:

                key = cv2.waitKey(50) & 0xFF

                if key == ord(" "):
                    break

                if key == ord("q"):
                    cv2.destroyAllWindows()
                    return

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()