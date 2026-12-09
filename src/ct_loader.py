"""CT volume loading and coordinate transformations."""

import SimpleITK as sitk
import numpy as np


def load_ct(directory):
    """Load a DICOM CT series."""

    directory = str(directory)

    reader = sitk.ImageSeriesReader()

    series_ids = reader.GetGDCMSeriesIDs(directory)

    if not series_ids:
        raise ValueError(f"No DICOM series found in {directory}")

    print("Available DICOM series:", len(series_ids))

    if len(series_ids) > 1:
        raise ValueError("Multiple series found. Inspect before selecting.")

    filenames = reader.GetGDCMSeriesFileNames(
        directory,
        series_ids[0]
    )

    reader.SetFileNames(filenames)

    ct = reader.Execute()

    return ct


def get_ct_array(ct):
    """Return CT voxel intensities in (z, y, x) order."""

    return sitk.GetArrayFromImage(ct)


def voxel_to_physical(points, ct):
    """
    Convert voxel coordinates (x, y, z) into
    physical CT coordinates in millimeters.

    points: (N, 3)
    """

    spacing = np.array(ct.GetSpacing())
    origin = np.array(ct.GetOrigin())

    direction = np.array(
        ct.GetDirection()
    ).reshape(3, 3)

    physical = (points * spacing) @ direction.T + origin

    return physical