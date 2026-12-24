# Building maps in Blender

How maps are built, edited and kept, and the rules a map must meet to loop and wrap without a visible jump. The
working rules (scripts the user runs in their open Blender, asking before saving, never overwriting their changes)
are in [AGENTS.md](../AGENTS.md); this is the detail.

## Where things are

- The template, `eternal_return.blend`, is in the user's cloud-synced Blender folder (its path is in each agent's
  own config). `tools/make_template.py` builds one from scratch: `Blender -b --factory-startup --python
  tools/make_template.py -- <out.blend> [--fog earth|stylized] [--overwrite]`. Its test output goes to
  `~/blender_tests/template/eternal_return.blend`; ask before replacing the real template.
- The maps' build scripts are in `tools/map_builds/`; the maps they build, their configs and their source meshes stay
  outside the repo, in `~/blender_tests/<map>/`. Never commit a map, nor a mesh's JSON.
  - `build_point_line_plane.py` (the Gyre, the Habitat, the Inferno with a biggest level), `build_fractal.py`
    (Sierpinski and the Cantor cubes; `make_flights.py` writes flight plans for one, `test_levels.py` checks its levels
    against a full rebuild), `build_mandelbrot.py` (`--exact` for the add-on's own floor; without it the first
    prototype, `mandelbrot_floor.py`) and `build_maelstrom.py`.
  - The source meshes: `generate_meshes.py` (Penrose; `rhomb_mesh.py`, `ring_map.py`), `darb_mesh.py` (Darb-i Imam),
    `plane_mesh.py` (the endless planes) and `layout_shapes.py` (the pretzel and the knot). The first two need scipy,
    which Blender's Python hasn't: run them with `~/blender_tests/penrose_surface/venv/bin/python`. The two tilings'
    exact rules are in `tiling_rules/`.
  - `build_surface_map.py`, `build_sphere_map.py`, `build_penrose_map.py` and `build_darb_map.py` are still beside their
    maps, `~/blender_tests/<map>/`: they come here once each works with the maps' move onto the engine.
- Beside them, what every build shares: `user_settings.py` (the user's changes kept across rebuilds),
  `iteration_log.py`, `live_preview.py` and `make_timelapse.py` (watching a build's iterations).
- `~/blender_scripts/` holds the scripts written for the user to run in their own Blender.
- The Godot game's maps are exported from these by `tools/export_map.py`, `export_scene.py` and `export_earth.py`
  into the engine repo's `godot/maps/` (git-ignored).
- Maps made of copies of themselves (trees) are designed with `tools/copies_design.py`: its docstring says how one is
  laid out (a collection for each kind of piece, an empty for each copy) and what its two modifiers, Limbs and Copies
  (the preview), do. `tools/make_tree.py` makes a file to start from, a tree of nine branches or another file's.

## Every map built or edited

- Outline Selected off in every 3D view (`overlay.show_outline_selected = False`, saved in the file's UI).
- The lens clip: `scene.control_settings.default_clip_start = 1.0`, the drone camera's clip start 1 times the
  drone's scale and its clip end 100,000 times that (100 km at scale 1: what Reset Lens Clip gives; the headset's
  clip start is also 1 m). A map that shortens its clip end on purpose (point_line_plane uses 64) says so
  prominently, and that Reset Lens Clip puts it back. Build and edit scripts that touch scene settings set the clip.
- Sunlit in both modes: Solid by `tools/solid_sun.apply(scene)` (the outdoor studio light in world space facing the
  Sun, no shadow, in every 3D view and for Workbench renders); Rendered by the fog's sunlight (below).
- The Solid-mode sky: the template's choice (a viewport background of linear (0.0, 0.319, 1.0)); builds inherit it
  and never force black. Maps with the sky (below) set the Solid background to the fog color.
- Builds must not force display preferences: the template holds the user's choices.

## Keeping the user's changes

The user opens the maps built for them, changes things (the sky's color, say) and saves. A rebuild from the
template would lose that.

- `tools/map_builds/user_settings.py`: each build records `<map>.build.json`, a snapshot read back from the saved
  file. The next build dumps the file as it is and diffs it against the snapshot: changed settings (viewport shading
  and sky, overlays, world color, fog, color management, EEVEE, the add-on's parameters, `sun_light`) are carried to
  the new build; map changes (objects added, removed, moved, hidden, given other materials) stop the build, as does a
  file with no snapshot. A file changed since its last build is first copied to `<folder>/backups/`. Pass
  `--overwrite-map-changes` only after asking. Other build scripts and in-place edits need the same care.
- A headless save stores a 3D view in Rendered mode as Solid (Material Preview survives). To keep a file's Rendered
  views, edit it in a UI Blender (`Blender --no-window-focus <file> --python <script>`), and end the script with
  `os._exit(0)` after saving: `bpy.ops.wm.quit_blender()` overwrites the user's session-recovery `quit.blend`.

## In the user's open Blender

[bridge.md](bridge.md): each change one named undo step in the file they have open, and the Design panel's sliders.

## Mass map changes

`python3 tools/batch_update.py <edit.py> [--save] [--maps LIST | --root DIR...] [--profile DIR] [--out DIR]`. The
edit file is `def edit(addon): ...; return [changes]`, idempotent (optional `MOVES_CAMERA = True`); examples in
`tools/batch_edits/`. A dry run is headless (3 jobs); saves run in a windowed Blender one at a time (headless saves
turn Rendered views to Solid), only maps with changes saved, a moved drone camera blocks the save, the `.blend1`
copied to `<out>/backups` first, and the edit run again on the saved file must find no changes. The default maps:
the user's cloud folder and `~/blender_tests`, found by the drone mesh's name in the file's bytes; the default out
`~/blender_batch/<edit name>`. Dry run, report to the user, then `--save` once they approve (a save syncs to the
cloud).

Re-saving every map uploads some 20 GB to the cloud: do it once, at the end of a batch of changes.

Listing the cloud folder has at times been refused to processes an agent starts (reading a named file worked): check
with `ls` first. When it's refused, the cloud half of a batch runs from a script the user starts in their own
Terminal (a dry run, then `--save` on no errors, logging to files the agent can read).

## Watching a build's iterations

The user watches headless map-building as it happens. At the end of every build iteration call
`iteration_log.snapshot(project, note, views=...)` (`tools/map_builds/iteration_log.py`, imported from beside it),
`note` one line for the user on what changed and why, the same `views` every iteration so the timelapse's frames
line up.

- It writes `~/blender_tests/live/preview.blend`, which the user's `live_preview.py` (run in their open Blender)
  links and reloads in place, screenshotting each iteration to `~/blender_tests/<project>/viewport/`.
- It renders Workbench stills to `~/blender_tests/<project>/iterations/NNN_<view>.png`, copies the build script to
  `NNN_build.py` and logs to `log.tsv`, in a temporary scene (the build's settings untouched).
- For maps whose geometry follows the drone, pass views as functions that place the drone (scale and clip as auto
  scale would) and return the camera; otherwise patches render where the drone was left.
- Videos: `Blender -b --factory-startup --python tools/map_builds/make_timelapse.py -- <project> [view|viewport]
  [sec/frame]`.

## Keeping ~/blender_tests lean

It holds only what tests need and one current map per feature that shows the code's functionality, plus test
scripts, tools, iteration logs, the Earth's data, test profiles and the virtual environments tools depend on.

- Flight frames and debug dumps (`frames.npy`, PNG sequences, `seam_*.npy`, timing dumps, `.pkl` captures) go to the
  Trash once read (`/usr/bin/trash`, never `rm`, so they can be restored), or are written to a scratch folder in the
  first place. Keep the small results (`log.txt`, `records.json`, seam `.json`, plans, comparison videos).
- Never trash `.npy` files that are data: a cleanup once took the Blue Marble planet's tile indexes
  (`sphere/earth/bmng_07/level*.index.npy`) and broke the Earth map until they were rebuilt. Check what reads a file
  first.
- Superseded maps (test forks, revisions, `backups/`, old `.blend1`): list them and confirm with the user before
  deleting, since they edit these maps.
- At the end of a session, `du -sh ~/blender_tests` and clear that session's leftovers.

## Loops and wraps without a visible jump

- Loop scales the drone by the loop factor about the selected object's origin, so the visible world must be
  self-similar about that origin. Wrap needs everything visible to repeat with the wrap length. Every level's cell
  size must divide the wrap length, so the biggest level can't have its next-size-up partner: it must be out of view
  at the minimum scale, or differ only slightly.
- Edge patterns on a shared grid (squares, triangles, squares with diagonals) loop and wrap, because coarse edges land
  on finer edges. Filled shapes on a flat floor (polygon packings, colored squares) can't. (Each level on its own
  layer, lower and smaller, works but the user rejected that look: one visible floor.)
- With loop on, colors must be the same at every level (loop maps level k onto level k-1): variety comes from
  position within a cell or from the kind of element.
- The clip end is a plane, not a sphere: with the 10 mm lens on a 36 mm sensor, the frame's corners see about 2.35
  times the clip end away, and straight up only needs the clip end over about 0.42. Size wrap coverage and "out of
  view" checks with these factors.
- Coplanar overlapping faces flicker, differently at every position, which shows as loop and wrap differences: sink
  one part inside the other. A floor of one huge quad has millimeter depth errors near the camera: subdivide it.
- 3D detail at every scale costs breadth, not depth: each level down has 4 times the cells. Per-level patches that
  follow the drone, snapped to the pattern's period, keep it cheap. They must keep following past the wrap range (a
  drone flying in from outside otherwise sees a degraded zone, and the first wrap after clicking is a jump cut).
  Test by rendering the view outside the range against the view one wrap later.
- Follow-the-drone levels of detail remove things only by the clip end or by their being under a pixel: hiding a
  level at a fixed size ratio while its parts are in view is a jump cut. Test whether a level is in reach with
  per-axis gap lower bounds against 2.35 times the live clip end. Floor decorations whose height scales with the cell
  never leave the view, so they fade (shrink onto their centers), and before the biggest level's loop partner would
  be needed.
- Loop scales about the selected object's origin, so a drone diving toward a plane or line anywhere but the origin
  drifts outward 2 times per loop; without wrap it eventually leaves the structure. Climbing loops scale the drone
  toward the origin, so it converges onto the origin's column: that column must be open space at every scale (a
  ternary grid centered on cells has a cell's middle there at every scale; a corner-centered binary grid stacks every
  level's pillar there).
- Test loops and wraps with matched before and after renders and 8x8 block differences; the noise for a 1 cm camera
  shift is about 1.5 to 3%.

## Drivers must never error

When a driver's expression errors once (a division by zero, the log of 0, NaN or infinity), Blender marks the driver
invalid and stops evaluating it for the rest of the session: a map's faders froze that way and every level handover
became a jump cut. Starting a flight or loading a file at a frame the drone's simulation hasn't cached makes the
camera's location NaN for one evaluation.

- The simple-expression evaluator's `min()` and `max()` return the first argument when the comparison fails, as it
  always does with NaN: write `max(0.000001, v)`, not `max(v, 0.000001)`. Clamp inputs with `min(L, max(-L, x))`.
- Guard every divisor and log argument themselves, not only the result. A property only the add-on registers (the
  scene's `control_settings`) reads 0 in a Blender without the add-on (`--factory-startup`): the fog's distance
  driver divided by its Clip Start that way until 21 December 2026. (It never reached a flight: with the add-on
  loaded Clip Start is at least 0.000001, and a driver switched off isn't saved switched off.)
- Check a map's drivers with `tools/checks/drivers_valid.py`, run both with the add-on and with `--factory-startup`.
  Without the add-on, a driver reading one of its properties is off whatever its expression (named, not a fault);
  it fails only if its expression errors with those properties read as 0.
- Non-finite results are stored as 0 without invalidating; floor, comparisons and pow of NaN don't error.
- An object driven to follow the camera (a geometry nodes "eye" empty) makes every geometry nodes tree that reads
  it run again on each `view_layer.update()`: move such objects once a frame from a handler instead (the fractal
  maps went from 24 to 37 fps).
- A driver expression is cut to 255 characters (it then fails `is_simple_expression`): share sub-results through
  driven custom properties on another object. In Blender 5, a Geometry Nodes modifier input's driver path is
  `modifiers["M"].properties.inputs.Socket_N.value`.

## Sky and fog

**The sky** (`tools/sky.py`, `apply(scene, ...)`; the add-on's `solid_sky.py` in Solid mode): the default is the
sun's disc and glow on a uniform fog color, no clouds and no gradient overhead, in both modes; direction-only, so
loops and wraps can't change it. Options: `--no-glow`, `--gradient` (the deeper blue overhead), `--plain` (no sun:
the Earth maps), `--solid-clouds`, `--rendered-clouds`. The sun sits at the lamp's compass direction, 40 degrees up,
the same as both modes' lighting. Run it again after turning the Sun or changing `fog_color`.

- The "tendrils" from a selected map's center are Blender's Relationship Lines overlay (dashed lines from the center
  empty to its children): turn that overlay off, not Extras (the Solid sky needs Extras). Hiding the empty is risky:
  the add-on follows the active object.
- Workbench lights every face (back faces are flipped toward the viewer). `background_color` is linear (its RNA
  subtype is COLOR). Equirect convention: column u is azimuth pi - 2 pi u, row v (from the bottom) elevation
  (v - 1/2) pi.

**The fog** (`tools/fog_look.py`, `ensure_fog_look()`, `fog_parts()`): its job is to hide the clip end's edge, not to
show at flying distances: `fog_distance` 23,000 drone sizes (Earth's air: clear up close, blue at mountain
distances), so the clip end at 100,000 is 2.2 fog distances (red at 0.2%). Some maps keep the thicker stylized fog
(60). The scene's `fog_distance` and `fog_color` drive it; its distance follows the lens clip (`FOG_DISTANCE_DRIVER`).

- Rendered: the "Fog" node group in the Fog_look materials (the "Col" attribute; Fog_look_plain for the object's
  viewport color, since a missing attribute reads black) mixes to the sky by aerial perspective: surface light
  fades per channel at (0.18, 0.35, 1.8) fog distances, the sky's light builds over 2.6, the view transform
  Standard. Earth's air uses exp(-d / (V x (0.349, 0.256, 0.179))).
- Sunlight in Rendered: Fog_look is emission, which no lamp lights, so the group adds a computed sun term, shade x
  (1 - k + 4k max(0, n.l) x the lamp's color), k the scene's `sun_light` (0.5). n.l averages a quarter over all
  directions, so brightness holds. No shadows.
- Solid has no fog setting (a volume fogs only as grey lit smoke; Workbench draws colored faces opaque): the add-on's
  `solid_sky.py` draws it as 16 full-screen layers at growing distances in the overlay, depth-tested and dithered,
  matching Rendered's (about 1 to 2 ms a draw). Skipped on Earth, Mandelbrot and orthographic views, and with Solid
  Fog off.
- Gotchas: `ShaderNodeMix` has float, vector and color sockets with the same names (pick by `type == 'RGBA'`).
  Rebuilding a node group with `interface.clear()` unlinks every material using it (everything renders black):
  `fog_shading` keeps matching sockets.
