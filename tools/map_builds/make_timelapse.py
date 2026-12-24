"""Stitch a map build's iteration stills into an mp4 timelapse, using Blender's video
sequencer (so ffmpeg doesn't need to be installed).

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
        --python tools/map_builds/make_timelapse.py -- <project> [source] [seconds_per_frame]

project: folder under ~/blender_tests/ written by iteration_log.snapshot().
source:  a view name from iterations/ (e.g. "overview"), or "viewport" for the
         screenshots live_preview.py took in the user's Blender. Default: every source,
         one video each.
Videos are written to ~/blender_tests/<project>/timelapse_<source>.mp4.
"""

import bpy
import glob
import os
import re
import sys

FPS = 30
DEFAULT_SECONDS_PER_FRAME = 0.6
FINAL_HOLD_SECONDS = 2.0


def sources(project_dir):
    """Map each source name to its images in iteration order."""
    found = {}
    for path in sorted(glob.glob(os.path.join(project_dir, "iterations", "[0-9][0-9][0-9]_*.png"))):
        view = re.match(r"\d{3}_(.+)\.png$", os.path.basename(path)).group(1)
        found.setdefault(view, []).append(path)
    viewport = sorted(glob.glob(os.path.join(project_dir, "viewport", "[0-9][0-9][0-9].png")))
    if viewport:
        found["viewport"] = viewport
    return found


def make_video(images, out_path, seconds_per_frame):
    scene = bpy.data.scenes.new("Timelapse")
    first = bpy.data.images.load(images[0])
    # H.264 needs even dimensions; screenshots can be any size.
    width, height = (s - s % 2 for s in first.size)
    bpy.data.images.remove(first)

    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.fps = FPS
    # The stills are already display-referred; Standard passes their colors through.
    scene.view_settings.view_transform = 'Standard'
    if hasattr(r.image_settings, "media_type"):  # Blender 5 split video out of file_format
        r.image_settings.media_type = 'VIDEO'
    r.image_settings.file_format = 'FFMPEG'
    r.ffmpeg.format = 'MPEG4'
    r.ffmpeg.codec = 'H264'
    r.ffmpeg.constant_rate_factor = 'HIGH'
    r.filepath = out_path

    hold = max(1, round(seconds_per_frame * FPS))
    strips = scene.sequence_editor_create().strips
    frame = 1
    for i, path in enumerate(images):
        duration = round(FINAL_HOLD_SECONDS * FPS) if i == len(images) - 1 else hold
        # FIT letterboxes screenshots taken at a different viewport size.
        strip = strips.new_image(os.path.basename(path), path, channel=1, frame_start=frame, fit_method='FIT')
        strip.frame_final_duration = duration
        frame += duration
    scene.frame_start, scene.frame_end = 1, frame - 1

    bpy.ops.render.render(animation=True, scene=scene.name)
    print(f"TIMELAPSE {out_path}: {len(images)} iterations, {(frame - 1) / FPS:.1f} s")


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not args:
        sys.exit(__doc__)
    project_dir = os.path.expanduser(os.path.join("~/blender_tests", args[0]))
    wanted = args[1] if len(args) > 1 else None
    seconds = float(args[2]) if len(args) > 2 else DEFAULT_SECONDS_PER_FRAME
    found = sources(project_dir)
    if wanted:
        found = {wanted: found.get(wanted, [])}
    if not any(found.values()):
        sys.exit(f"No iteration images found in {project_dir}")
    for name, images in found.items():
        if images:
            make_video(images, os.path.join(project_dir, f"timelapse_{name}.mp4"), seconds)


main()
