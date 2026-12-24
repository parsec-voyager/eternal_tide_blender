**Moved on 24 December 2026:** the add-on is `blender/` in `eternal_tide` now, its history with it. Work there, not here;
`git log --grep=@<hash>` there finds a commit of this repo's.

# Eternal Tide add-on: notes for AI agents

The working rules for every AI agent in this repo. The project's shared rules (working with the user, git, the
to-do list, testing, the headset) are in the engine repo's `AGENTS.md`, `~/workspaces/eternal_tide/AGENTS.md`: they
apply here too, and the one to-do list, `TODO.md`, lives there. What's personal to the user or their machine (private
folders' paths) stays in each agent's own global config. This checkout's pushes go through the engine repo's
`tools/git-hooks/pre-push` (`git config core.hooksPath ~/workspaces/eternal_tide/tools/git-hooks`): its
private-details check; never `git push --no-verify`.

## The add-on

- This repo is the user's FPV drone add-on for Blender, the Blender side of Eternal Tide. It began as a fork of
  Globglob's (Arthur Blaquart) DroneCam (an unmodified copy is in `~/workspaces/dronecam-2.3.0`), was renamed Eternal
  Return on 2026-11-20, then Eternal Tide on 2026-12-11. Default to this repo for drone or add-on questions.
- The user's additions center on changing the drone's scale mid-flight, for psychedelic effects and flying into
  fractals: scale, zoom (scale about the selected object), orbit, click-to-select, lens clip scaling, brake, loop,
  wrap, auto scale, and Keep Drone at Origin (against float32 jitter at tiny scales). The README describes them.
- The source is in the inner `eternal_return/` folder; the repo root's `modifiers.py` is a loose bpy utility script.
  The manifest id is `eternal_return` and the operator prefix `er` (`bpy.ops.er.fly()`); the sidebar tab is "Eternal
  Tide" (the ids keep the old name until the add-on moves into `eternal_tide/blender/`). Requires Blender 5.2.0 or
  later.
- The drone's physics run on the Eternal Tide core (`physics.py`, the `eternal_return_core` wheel built from
  `~/workspaces/eternal_tide`). The `ER_OT_Fly` modal operator in `operators.py` (the loop around
  `flight.FlightFeatures`) reads controllers through SDL2 (`controls.py`) on a 0.01 s timer; the HUD's gimbals read
  gamepads through SDL's gamepad mapping (`gamepad.read_gimbal_inputs`).
- Match the code style: descriptive docstrings, comments that explain why, module-level globals for drone objects.
- `eternal_return/mouse_move.py` (a mouse jiggler, left out of the extension's build) is the user's: it keeps the
  laptop awake while they fly (a controller's input doesn't count as activity). Never delete or move it. More
  generally, a loose script nothing imports may be one the user runs by hand: ask about that file by name rather than
  folding it into a list of dead code.
- Godot's ports behave exactly as the add-on's features do; improvements are proposals to the user.
- Every sound is off until the pilot picks one (the user's, 23 December 2026). A scene saves its Drone Sound as a
  number (`sound.py`'s `SLOTS`): the numbers never change, so a choice once made stays.
- `docs/`: [docs/testing.md](docs/testing.md) (what to run for a change, the flight harness, the core's flight,
  measuring Blender's frame time, controllers, the harness's gaps), [docs/maps.md](docs/maps.md) (building and
  editing maps, keeping the user's changes, mass changes, loops and wraps without a jump, drivers, sky and fog) and
  [docs/bridge.md](docs/bridge.md) (changing the file the user has open, the Design panel). Keep them current like this
  file.

## Building and installing

- Build and install with `eternal_return/install.sh` (Blender's `extension build` and `extension install-file`).
  Run it yourself after verified, committed changes, without asking the user or reminding them to; an open Blender
  keeps the old code until it's restarted. The installed copy is in
  `~/Library/Application Support/Blender/5.2/extensions/user_default/eternal_return`. Tests install into a test
  profile (`tools/install_test.sh`), never the user's own.
- A new core: `tools/update_core_wheel.sh` (no argument: the Mac wheel from the core's working tree, for
  development; `vX.Y.Z`: every platform's wheel from that core release), then the wheels' names in
  `blender_manifest.toml`, an install, and the tests below.
- Add-on releases (the public download page) are prepared in full as GitHub drafts (`gh release create vX.Y.Z
  --draft`, the zips from `tools/build_release.sh`, notes, the manifest bumped); the user reviews and publishes: a
  public release is a build they have flown. The zips hold only what git tracks and the listed wheels. None is public
  since 24 December 2026: with the next one, the README's Install offers its zips again.

## Testing in Blender

Blender runs the lighter set (since 2026-12-14): its tests guard that it works, not how its flights feel. The detail
is in [docs/testing.md](docs/testing.md).

- After any add-on code change or a new core wheel, the smoke flight, real time so the core's decisions run:
  `MODES=dive DIVE=8 BACK=4 tools/keeping_up.sh <out> ~/blender_tests/tile_object/tile_monkey.blend
  ~/blender_tests/tile_object/tile_monkey_penrose.blend ~/blender_tests/substitution_plane/plane_penrose_frames.blend`
  (`CORE=<folder>` flies a core wheel unpacked there). It passes if it flies, loops and selects with no Python
  errors or driver events.
- A refactor, or anything that shouldn't change behavior: `tools/same_flights.sh` (the change against a HEAD
  worktree, frame by frame).
- When Blender's own build or scheduling code changes, and once per core version the add-on takes: the full
  `tools/keeping_up.sh` (every kind of map, every mode), against the commit or core before. Never beside a Godot
  test: they share the Mac.
- A core version, or a change to the flight's own code, also gets `tools/core_flight_check.py` (the core's flight
  against the commit before: its scenarios, and its map dives by name).
- `tools/flight_sim.py` flies the real operator's tick headless, at the user's settings; always `--addon working`.
- A change to `bridge.py`, `design.py` or `tools/bridge.py`: `tools/bridge_check.py` (a minute, a Blender window).
- Flying (`er.fly`) needs the Blender window, a viewport and a game controller, so it can't run headless.

## Working with Blender

The detail (where the build scripts are, keeping the user's changes, mass changes, the rules for loops, wraps and
drivers, sky and fog) is in [docs/maps.md](docs/maps.md).

- Run Blender headless by its full path: `/Applications/Blender.app/Contents/MacOS/Blender -b <file.blend> --python
  <script.py>` (`blender` is only the user's shell alias). Add `--factory-startup` if the user's add-ons shouldn't
  load; even headless the installed add-on loads and prints a harmless SDL2 warning. Never call
  `window_manager.popup_menu` headless: it crashes Blender.
- Never call `bpy.ops.wm.read_factory_settings()` in a script: it switches every add-on off, and Blender then deletes
  their libraries (the core, SDL) from the profile it runs on, the user's own unless `BLENDER_USER_RESOURCES` names
  another; the add-on doesn't load after that. It did so on 24 December 2026. `--factory-startup` doesn't, nor does
  `bpy.ops.wm.read_homefile(use_factory_startup=True)`, which gives the same scene.
- The user's .blend maps live in their cloud-synced Blender folder (its path is in your global config), about 60
  scenes, many 0.5 to 1.9 GB (slow to open headless), with `.blend1` backups; for quick tests use a small one such as
  `eternal_return.blend` (the template, about 2.5 MB). The same folder holds the scaling configs as extensionless
  JSON files (`default_config`, `loop_config`, ...), copies of the scenes' config Text datablocks. Listing that
  folder is refused to agents' processes (reading a named file works): a batch over it runs from a script the user
  starts in their own Terminal.
- Throwaway scripts go in your scratch folder, never in a repo or the maps folder.
- New maps start from `eternal_return.blend` (it has the user's scene settings, fps and the drone rig): open it and
  save under the new name with `bpy.ops.wm.save_as_mainfile(filepath=...)`.
- Editing an existing map (the default): in the user's open Blender, through the live bridge (`tools/bridge.py`): each
  change one undo step with your name on it, seen as it's made, their view and drone staying put. Its rules are in
  [docs/bridge.md](docs/bridge.md): small steps, one agent's turn at a time, variations for the user to pick from,
  never saving or undoing for them. The user turns it on (Eternal Tide > Agents).
- With the bridge off: write the change as a script the user runs in their open Blender
  (Scripting workspace, Text Editor, Run Script), so their view and drone stay put and they save it. Save it in
  `~/blender_scripts/` and copy it to the clipboard with `pbcopy`. Each script checks `bpy.data.filepath` is the
  intended file, works in Object Mode, and ends with a popup summing up what it changed (print output isn't visible
  on macOS). After they've saved, check it headless.
- To try an edit before the real file: build it headless as a test copy in `~/blender_tests/` (outside the synced
  folder), and apply it to the real file after the user approves.
- A headless edit when the user asks for one: change the file itself, not a copy, but ask before saving (saving
  syncs it to the cloud): run without saving and report, then again with the save once they approve (Blender keeps
  the previous version as `.blend1`).
- Mass map changes: an idempotent edit file run by `tools/batch_update.py <edit.py>` (a dry run first, reported, then
  `--save` once the user approves).
- The user edits the maps built for them: never overwrite their changes. Builds keep a snapshot and carry the user's
  settings across (`tools/map_builds/user_settings.py`); ask first.
- The user owns the maps' design: show changes as they happen, in small visible steps, and confirm a look before
  building it. Headless builds call `iteration_log.snapshot()` (`tools/map_builds/iteration_log.py`) at the end of
  every iteration, so the user can watch the process.
- `~/blender_tests` holds only what tests need or what shows the code's features: delete flight frames and debug
  dumps once read (never data `.npy` files, such as the Earth's tile indexes); confirm before deleting superseded
  maps.

## Scene conventions

- The drone rig: a `Drone` mesh (`_ER_Drone`, a 3-vertex triangle flown by the physics core) with `Drone_Camera`
  parented to it; the HUD is drawn in code. Scene settings live in `scene.drone_rig` (drone, camera),
  `scene.control_settings`, `scene.control_axes`, `scene.stick_rates`, `scene.flight_options`, `scene.drone_physics`
  and `scene.drone_hud`.
- Scenes use EEVEE and a very long frame range (1 to 1048574).
- Per-object scaling configs: `obj["scaling_config"]` names a Text datablock holding JSON, its keys as in
  `eternal_return/default_config.json` (a config can set just some of them). The add-on applies it when the drone
  clicks the object, and a Text named `default_config` when the drone deselects one. Maps built attach configs this
  way. In some scenes the config Texts are external files in the maps folder (`vr_drone_simple.blend`'s
  `default_config` is the file `default_config_vr_drone_simple`), so editing the file updates the scene.
- Maps tend to be many copies of one shape (`TwistedTorus.000` to `.023`); many objects carry `scatter5` properties
  from the Geo-Scatter add-on.
- Every map built or edited: Outline Selected off in every 3D view; Clip Start 1 m and the clip end 100 km at scale 1
  (Reset Lens Clip's); sunlit in Solid and Rendered views; the template's Solid-mode sky kept unless the map has a
  sky of its own.
