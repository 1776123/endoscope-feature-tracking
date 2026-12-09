"""Interactive CT inspection, segmentation, and surface extraction."""

import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
import SimpleITK as sitk

from matplotlib.widgets import Slider, Button, RectangleSelector

from config import CT_DIR
from src.mesh_refinement import (
    refine_segmentation,
    create_mesh,
    refine_mesh
)

from pathlib import Path
from src.ct_loader import (
    load_ct,
    get_ct_array
)

from src.surface_extraction import (
    segment_bone,
    extract_surface
)


def main():

    # --------------------------------------------------
    # Load CT
    # --------------------------------------------------

    print("Loading CT...", flush=True)

    ct = load_ct(CT_DIR)
    volume = get_ct_array(ct)

    nz, ny, nx = volume.shape

    sx, sy, sz = ct.GetSpacing()

    print("Volume shape:", volume.shape)
    print("Voxel spacing:", ct.GetSpacing())
    print("Physical origin:", ct.GetOrigin())
    print("Direction:", ct.GetDirection())
    print("Minimum intensity:", volume.min())
    print("Maximum intensity:", volume.max())

    print(
        "Physical dimensions (mm):",
        nx * sx,
        ny * sy,
        nz * sz
    )

    # --------------------------------------------------
    # Initial parameters
    # --------------------------------------------------

    initial_z = nz // 2
    initial_y = ny // 2
    initial_x = nx // 2

    initial_threshold = 300

    # ROI bounds in voxel coordinates
    roi = {
        "xmin": 0,
        "xmax": nx,
        "ymin": 0,
        "ymax": ny,
        "zmin": 0,
        "zmax": nz
    }

    # --------------------------------------------------
    # Create visualization
    # --------------------------------------------------

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    plt.subplots_adjust(
        bottom=0.27,
        top=0.91,
        hspace=0.15,
        wspace=0.1
    )

    fig.suptitle("ESS-IO Interactive CT Inspector")

    # Original CT slices
    axial = axes[0, 0].imshow(
        volume[initial_z, :, :],
        cmap="gray",
        vmin=-200,
        vmax=1200,
        aspect=sy / sx
    )

    coronal = axes[0, 1].imshow(
        volume[:, initial_y, :],
        cmap="gray",
        vmin=-200,
        vmax=1200,
        aspect=sz / sx
    )

    sagittal = axes[0, 2].imshow(
        volume[:, :, initial_x],
        cmap="gray",
        vmin=-200,
        vmax=1200,
        aspect=sz / sy
    )

    # Segmented slices
    axial_mask = axes[1, 0].imshow(
        volume[initial_z, :, :] >= initial_threshold,
        cmap="gray",
        vmin=0,
        vmax=1,
        aspect=sy / sx
    )

    coronal_mask = axes[1, 1].imshow(
        volume[:, initial_y, :] >= initial_threshold,
        cmap="gray",
        vmin=0,
        vmax=1,
        aspect=sz / sx
    )

    sagittal_mask = axes[1, 2].imshow(
        volume[:, :, initial_x] >= initial_threshold,
        cmap="gray",
        vmin=0,
        vmax=1,
        aspect=sz / sy
    )

    for ax in axes.flat:
        ax.axis("off")

    # --------------------------------------------------
    # Interactive sliders
    # --------------------------------------------------

    ax_z = fig.add_axes([0.20, 0.20, 0.60, 0.025])
    ax_y = fig.add_axes([0.20, 0.16, 0.60, 0.025])
    ax_x = fig.add_axes([0.20, 0.12, 0.60, 0.025])
    ax_t = fig.add_axes([0.20, 0.08, 0.60, 0.025])

    slider_z = Slider(
        ax_z,
        "Axial Z",
        0,
        nz - 1,
        valinit=initial_z,
        valstep=1
    )

    slider_y = Slider(
        ax_y,
        "Coronal Y",
        0,
        ny - 1,
        valinit=initial_y,
        valstep=1
    )

    slider_x = Slider(
        ax_x,
        "Sagittal X",
        0,
        nx - 1,
        valinit=initial_x,
        valstep=1
    )

    slider_t = Slider(
        ax_t,
        "Threshold",
        -500,
        2000,
        valinit=initial_threshold,
        valstep=10
    )

    # --------------------------------------------------
    # Update displayed slices
    # --------------------------------------------------

    def update(_=None):

        z = int(slider_z.val)
        y = int(slider_y.val)
        x = int(slider_x.val)

        threshold = slider_t.val

        slice_axial = volume[z, :, :]
        slice_coronal = volume[:, y, :]
        slice_sagittal = volume[:, :, x]

        axial.set_data(slice_axial)
        coronal.set_data(slice_coronal)
        sagittal.set_data(slice_sagittal)

        axial_mask.set_data(slice_axial >= threshold)
        coronal_mask.set_data(slice_coronal >= threshold)
        sagittal_mask.set_data(slice_sagittal >= threshold)

        axes[0, 0].set_title(f"Axial | Z = {z}")
        axes[0, 1].set_title(f"Coronal | Y = {y}")
        axes[0, 2].set_title(f"Sagittal | X = {x}")

        axes[1, 0].set_title("Axial segmentation")
        axes[1, 1].set_title("Coronal segmentation")
        axes[1, 2].set_title("Sagittal segmentation")

        fig.canvas.draw_idle()

    slider_z.on_changed(update)
    slider_y.on_changed(update)
    slider_x.on_changed(update)
    slider_t.on_changed(update)

    # --------------------------------------------------
    # Interactive ROI selection
    # --------------------------------------------------

    def get_bounds(a, b, limit):

        lower = max(
            0,
            int(np.floor(min(a, b)))
        )

        upper = min(
            limit,
            int(np.ceil(max(a, b))) + 1
        )

        return lower, upper

    def select_axial_roi(eclick, erelease):

        if None in (
            eclick.xdata,
            eclick.ydata,
            erelease.xdata,
            erelease.ydata
        ):
            return

        roi["xmin"], roi["xmax"] = get_bounds(
            eclick.xdata,
            erelease.xdata,
            nx
        )

        roi["ymin"], roi["ymax"] = get_bounds(
            eclick.ydata,
            erelease.ydata,
            ny
        )

        print("Updated axial ROI:", roi)

    def select_coronal_roi(eclick, erelease):

        if None in (
            eclick.xdata,
            eclick.ydata,
            erelease.xdata,
            erelease.ydata
        ):
            return

        roi["zmin"], roi["zmax"] = get_bounds(
            eclick.ydata,
            erelease.ydata,
            nz
        )

        print("Updated Z bounds:", roi)

    axial_selector = RectangleSelector(
        axes[0, 0],
        select_axial_roi,
        interactive=True,
        button=[1],
        useblit=True,
        props={
            "facecolor": "lime",
            "edgecolor": "lime",
            "alpha": 0.2
        }
    )

    coronal_selector = RectangleSelector(
        axes[0, 1],
        select_coronal_roi,
        interactive=True,
        button=[1],
        useblit=True,
        props={
            "facecolor": "cyan",
            "edgecolor": "cyan",
            "alpha": 0.2
        }
    )

    # --------------------------------------------------
    # Generate 3D surface
    # --------------------------------------------------

    def generate_mesh(event):

        threshold = slider_t.val

        xmin = roi["xmin"]
        xmax = roi["xmax"]

        ymin = roi["ymin"]
        ymax = roi["ymax"]

        zmin = roi["zmin"]
        zmax = roi["zmax"]

        index = [
            xmin,
            ymin,
            zmin
        ]

        size = [
            xmax - xmin,
            ymax - ymin,
            zmax - zmin
        ]

        print("\nGenerating mesh...")
        print("ROI index:", index)
        print("ROI size:", size)
        print("Threshold:", threshold)

        if min(size) < 2:
            print("ROI is too small.")
            return

        # Crop CT while preserving physical geometry
        cropped_ct = sitk.RegionOfInterest(
            ct,
            size,
            index
        )

        cropped_volume = get_ct_array(cropped_ct)

        mask = segment_bone(cropped_volume, threshold)

        # Refine the segmentation
        refined_mask = refine_segmentation(
            mask,
            spacing=cropped_ct.GetSpacing(),
            min_volume_mm3=50,
            closing_radius_mm=0.4
        )

        if not refined_mask.any() or refined_mask.all():
            print("No extractable surface.")
            return

        # Generate original and refined meshes
        raw_mesh = create_mesh(
            mask,
            cropped_ct
        )

        clean_mesh = create_mesh(
            refined_mask,
            cropped_ct
        )

        clean_mesh = refine_mesh(
            clean_mesh,
            smoothing_iterations=10,
            pass_band=0.1,
            reduction=0.5
        )

        print("Original vertices:", raw_mesh.n_points)
        print("Refined vertices:", clean_mesh.n_points)

        print("Original triangles:", raw_mesh.n_cells)
        print("Refined triangles:", clean_mesh.n_cells)

        # Save both meshes
        output_dir = Path("outputs/meshes")
        output_dir.mkdir(parents=True, exist_ok=True)

        raw_mesh.save(output_dir / "ct_raw.vtp")
        clean_mesh.save(output_dir / "ct_refined.vtp")

        # Compare original and refined mesh
        plotter = pv.Plotter(
            shape=(1, 2),
            window_size=(1400, 800)
        )

        plotter.subplot(0, 0)

        plotter.add_mesh(
            raw_mesh,
            color="ivory",
            smooth_shading=True
        )

        plotter.add_text("Original mesh")
        plotter.add_axes()

        plotter.subplot(0, 1)

        plotter.add_mesh(
            clean_mesh,
            color="ivory",
            smooth_shading=True
        )

        plotter.add_text("Refined mesh")
        plotter.add_axes()

        plotter.link_views()
        plotter.show()

    # --------------------------------------------------
    # Reset ROI
    # --------------------------------------------------

    def reset_roi(event):

        roi.update({
            "xmin": 0,
            "xmax": nx,
            "ymin": 0,
            "ymax": ny,
            "zmin": 0,
            "zmax": nz
        })

        axial_selector.clear()
        coronal_selector.clear()

        print("ROI reset.")

        fig.canvas.draw_idle()

    # --------------------------------------------------
    # Buttons
    # --------------------------------------------------

    mesh_button_ax = fig.add_axes([
        0.30, 0.015, 0.20, 0.045
    ])

    mesh_button = Button(
        mesh_button_ax,
        "Generate 3D Mesh"
    )

    mesh_button.on_clicked(generate_mesh)

    reset_button_ax = fig.add_axes([
        0.53, 0.015, 0.15, 0.045
    ])

    reset_button = Button(
        reset_button_ax,
        "Reset ROI"
    )

    reset_button.on_clicked(reset_roi)

    update()

    plt.show()


if __name__ == "__main__":
    main()