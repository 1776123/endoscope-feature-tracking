"""Interactive ESS-IO video viewer."""

import tkinter as tk

from PIL import Image, ImageTk

from src.dataset import (
    get_image_paths,
    load_image,
    get_timestamp
)


def main():

    sequence = "Left1End"
    image_paths = get_image_paths(sequence)

    total_frames = len(image_paths)
    start_time = get_timestamp(image_paths[0])

    frame_index = 0
    paused = True
    dragging = False

    # Create main window
    root = tk.Tk()
    root.title(f"ESS-IO | {sequence}")
    root.geometry("1000x850")

    image_label = tk.Label(root)
    image_label.pack(expand=True)

    status_label = tk.Label(root)
    status_label.pack()

    frame_var = tk.IntVar(value=0)

    def display_frame():

        image_path = image_paths[frame_index]
        image = load_image(image_path)

        # Resize for display only
        display_image = Image.fromarray(image)
        display_image.thumbnail((950, 700))

        photo = ImageTk.PhotoImage(display_image)

        image_label.configure(image=photo)
        image_label.image = photo

        timestamp = get_timestamp(image_path)
        elapsed = (timestamp - start_time) / 1e9

        status = "Paused" if paused else "Playing"

        status_label.configure(
            text=(
                f"Frame {frame_index + 1}/{total_frames} | "
                f"{elapsed:.2f}s | {status}"
            )
        )

    def start_drag(event):
        nonlocal dragging, paused

        dragging = True
        paused = True

    def seek(value):
        nonlocal frame_index

        if dragging:
            frame_index = int(float(value))
            display_frame()

    def end_drag(event):
        nonlocal dragging, frame_index

        frame_index = frame_var.get()
        dragging = False
        display_frame()

    def toggle_play(event=None):
        nonlocal paused

        paused = not paused
        display_frame()

    def step_frame(direction):
        nonlocal frame_index, paused

        paused = True

        frame_index = max(
            0,
            min(total_frames - 1, frame_index + direction)
        )

        frame_var.set(frame_index)
        display_frame()

    def playback():
        nonlocal frame_index, paused

        if not paused and not dragging:

            if frame_index < total_frames - 1:
                frame_index += 1
                frame_var.set(frame_index)
                display_frame()

            else:
                paused = True
                display_frame()

        root.after(33, playback)

    # Video progress slider
    slider = tk.Scale(
        root,
        from_=0,
        to=total_frames - 1,
        orient=tk.HORIZONTAL,
        variable=frame_var,
        command=seek,
        showvalue=False
    )

    slider.pack(fill="x", padx=20)

    slider.bind("<ButtonPress-1>", start_drag)
    slider.bind("<ButtonRelease-1>", end_drag)

    # Playback controls
    controls = tk.Frame(root)
    controls.pack(pady=10)

    tk.Button(
        controls,
        text="Previous",
        command=lambda: step_frame(-1)
    ).pack(side="left", padx=5)

    tk.Button(
        controls,
        text="Play / Pause",
        command=toggle_play
    ).pack(side="left", padx=5)

    tk.Button(
        controls,
        text="Next",
        command=lambda: step_frame(1)
    ).pack(side="left", padx=5)

    # Keyboard shortcuts
    root.bind("<space>", toggle_play)
    root.bind("<Left>", lambda event: step_frame(-1))
    root.bind("<Right>", lambda event: step_frame(1))
    root.bind("<Escape>", lambda event: root.destroy())

    display_frame()
    playback()

    root.mainloop()


if __name__ == "__main__":
    main()