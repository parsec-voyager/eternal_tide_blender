# Testing the add-on

Blender runs the lighter set (since 14 December 2026): the user flies the Godot game, and Blender's tests guard that
the add-on works, not how its flights feel. The rules for testing in general (measure what the pilot sees, when a
bug counts as fixed, the test gaps) are in the engine repo's `docs/testing.md`; the summary of what to run is in
[AGENTS.md](../AGENTS.md).

## What to run for a change

- **Every push:** the add-on's CI (compile, `tools/checks/defined_twice.py`, the manifest, build, register, the
  selection check, the live bridge's check).
- **The live bridge or the Design panel:** `tools/install_test.sh <profile>`, then `python3 tools/bridge_check.py
  <profile> [<out>]`: the real command against a Blender with its window open, a minute, never the user's own
  Blender or bridge folder. It opens a window on the Mac's screen without taking the focus. The label `mac` on a pull
  request runs it on one of GitHub's Macs instead (`.github/workflows/mac.yml`), put on some 20 s after the push.
- **Any add-on code change, or a new core wheel:** the smoke flight, real time so the core's decisions run (a
  frame-stepped flight takes the start path instead): `MODES=dive DIVE=8 BACK=4 tools/keeping_up.sh <out>
  ~/blender_tests/tile_object/tile_monkey.blend ~/blender_tests/tile_object/tile_monkey_penrose.blend
  ~/blender_tests/substitution_plane/plane_penrose_frames.blend` (a cells map, Penrose with frames, an endless plane;
  a few minutes). It passes if it flies, loops and selects with no Python errors, driver events or crashed build
  processes; its missing-view numbers only flag a gross break. `CORE=<folder>` flies a core wheel unpacked there.
- **A change that shouldn't change behavior** (a cleanup, merged duplicates, moved code): `tools/same_flights.sh`.
  It flies the survey's flights (`~/blender_tests/flights_survey/list.txt`: a map and a plan for every engine)
  frame-stepped and seeded on a HEAD worktree and on the change, then `--compare`: the camera's path and the events
  must match exactly, the frames within the baseline's own noise (fly the baseline twice: plane_3x3_inferno differs
  from itself by up to 1.6% of a frame's pixels, sphere_arches 1.4%, the rest under 0.05%). About 45 minutes a run,
  two Blenders at a time (8 GB). For comment-only edits, compare the parsed code (`ast.dump`, docstrings blanked)
  with HEAD's instead.
- **Blender's own build or scheduling code, and once per core version the add-on takes:** the full
  `tools/keeping_up.sh <out>` (no maps named: one of every kind). It flies `tools/dive_back_plan.py` in every mode
  (dive, glide at 12 degrees, turns: tracked, 30-degree roll sweeps), each with a full-throttle backward climb,
  `--realtime --addon working --probe tools/probes/missing_view.py`, then the dive's seams. Report the missing view
  (mean and worst), check the loop counts (a 0.0% run counts only with its loops checked), look at the worst live
  and settled pictures, and compare with the commit or core before (`git worktree add <scratch>/head HEAD`, running
  its own `tools/`) before calling anything a regression. Fly a cells map and a Penrose map: one kind's speedup can
  starve another. Never beside a Godot test (they share the Mac's processor).
- **A core version, or the flight's own code (`flight.py`, `core_flight.py`, `physics.py`):** also
  `tools/core_flight_check.py <work> --baseline <a checkout of the commit before> [names]` (the core's flight, below):
  its scenarios, and the map dives when named (`darb_dive sphere_dive earth_dive gems_dive mandelbrot_dive
  mandelbrot_climb google_earth_dive`).
- **The design of maps made of copies of themselves** (`tools/copies_design.py`, its preview and its export):
  `tools/copies_check.py` (on GitHub too), no map needed. After a change to the rules' format, its `--record` for the
  engine's own test.
- **Loops, wraps, anchors or recenters:** the same flights' SEAM and POP events, then the frames themselves (a floor
  rebuild's POP is the harness's, not the map's).
- **The floor tick's pieces in the core:** the shadow probes with the dev wheel (`tools/probes/motion_check.py`,
  `transform_check.py`, `records_check.py`, `measure_check.py`, `cell_inside_check.py`, `giants_check.py`,
  `cell_floor_check.py`; `--realtime`, a cells map and both Penrose maps) and `tools/checks/cell_inside.py` and
  `giants.py` on the recorded cells maps (knot_smooth, tile_monkey, tile_monkey_triangles): each must show 0
  different.
- **The core's level calls or a walk over a mesh's faces:** `tools/checks/replay_builds.py` over every recorded set
  (`~/blender_tests/recorded_builds`, `--tolerance 1e-7 --floor 1e-12 --ignore _face_sides`) and the oracles in
  `tools/checks/` (`keep_near.py`, `lattice_near.py`, `giant_pieces.py`, `mesh_lattice.py`, `cells.py`, `below.py`;
  `face_grids.py` for grid sizing; `subdivision_check.py`; `below_after_loop.py`).
- **Draw handlers, timers or draw order:** the real operator in a UI Blender (below): frame stepping hides them.
- **Which views the HUD is in, or Add Drone:** `tools/checks/hud_view.py` (a few seconds; in the CI too).
- **Auto scale or the zoom control:** `tools/checks/zoom_release.py` (about a minute).
- **Tile Selected Object, or how a floor and its levels are placed:** `tools/checks/new_map_floor.py` (10 s; in the CI
  too).
- **Lens Clip:** `tools/checks/lens_clip_end.py` (a few seconds).
- **Drivers, or anything a build or edit script writes into maps' drivers:** `tools/checks/drivers_valid.py` on the
  maps, with the add-on and with `--factory-startup` (a driver that errors once is switched off for the session).
- **How Tile Selected Object lays a shape out (layout.py):** `tools/checks/tile_shapes.py` (about 20 s).
- A Blender-only look or feel issue may wait until the user flies Blender; when one turns up, it's a test gap like
  any other.

## The flight harness

`tools/flight_sim.py` flies the add-on's real `ER_OT_Fly.tick()` every 0.01 s of simulated time and steps frames at
the scene's fps, so loop, wrap, auto scale, Keep Drone at Origin, the brake, clicking and the scaling configs are
the core's and the add-on's own code. It replaces only SDL (`controls.read_axes` returns a virtual controller from
a JSON plan of stick keyframes, through the file's own axis mapping and inverts), the clock, the viewport click (a
ray from the camera's center, or `start.click_select`) and the sound. Its docstring documents the plan's format.

`Blender -b <map.blend> --python tools/flight_sim.py -- <plan.json> [--out DIR] [--every N] [--addon working]
[--realtime] [--timing] [--probe tools/probes/<x>.py] [--video]`, or `-- --replay <recorded camera object>` for a
flight recorded with Record Camera. It writes frames, `log.csv` and `events.txt`:

- **POP:** each frame drawn again with the previous frame's map from the same camera; over 1.5% of the view means
  the map itself changed (fast flight hides pops from frame-to-frame differences).
- **SEAM:** every loop and recenter of a map drawn just before and after at the same instant. A loop or wrap the
  core makes itself (over plain objects, inside its frame) is only logged; if it isn't seamless, it's a JUMP.
  **JUMP:** a frame changing 2.5 times more than its neighbors. **INSIDE:** the camera inside a mesh. Also LOOP,
  WRAP, ORIGIN, SELECT, TURN, DRIVER, SIMRECENTER, TRACK.

Gotchas:

- **Always `--addon working`** for the repo's changes: the default flies the installed add-on. A change that adds a
  property: `tools/install_test.sh <profile>`, then `BLENDER_USER_RESOURCES=<profile> Blender -b <map> --python
  tools/flight_sim.py -- <plan> --addon installed`. Never the user's own install.
- Fly at the user's real settings: clip start 1 m at scale 1 and the 100,000 times clip end, loop factor 8.
- Clicking: the add-on clicks only on a press after it has seen the switch released (click 0, then 1); hold the
  click all flight to keep an object's config (Auto Deselect applies `default_config` again on release). Open maps:
  `start.click_select: "<object>"`, and check the SELECT event. In 3D flying mode the throttle pushes along the
  view: to climb, aim up (`start.click_at`, then turn).
- `start.track: true` is a perfect pilot on the line to `look_at`; keep the tracked point within `TRACK_LIMIT`
  (steering at a point millions of km away teleported the drone in float32). `end_at_top` ends a flight once a
  finite map tops out. Yaw at a 90-degree camera tilt only spins the view: turns use roll.
- `--realtime` turns the build workers on and paces to the wall clock (plain runs build everything in the tick, with
  no job latency): use it for anything about keeping up, and for the core's decisions. `--timing` measures the
  add-on's own tick (no seam renders).
- Surface and sphere maps: `snap()` settles the floor and parts before a loop's "after" render; a floor rebuild
  still shows as a POP (look at the frames). The harness copies the file's Solid shading. Spinning maps: set their
  spin to 0 in `object_properties`. Test maps hold only the map and the rig (a template object that doesn't loop
  makes fake seams); a one-face map starts as far out as the file's camera.
- The harness's frames are one frame stale (it ticks, then sets the frame): confirm a one-frame lag in a UI Blender
  with the real operator (`bpy.ops.er.fly`, faking only the controller: `controls.get_controller`,
  `gamepad.open_gamepad`, `sound.PropellerSound`); capture meshes there with `bpy.ops.screen.screenshot_area` (a
  draw handler's framebuffer read shows meshes black). That route once found about 10% of real frames with no floor.
- Probes use `functools.wraps` (an unwrapped probe once made settles run as flight starts) and may define
  `setup(m)`, called before the start.
- Frame-change handlers must be idempotent per frame (Blender runs them again when rendering).
- Long batches: `--every 4` with EEVEE, in the background. The harness leaves with `os._exit` (Blender's shutdown
  once deadlocked in `GPU_exit` for hours). Headless scripts `sys.stdout.flush()` before `os._exit(0)`, or their
  prints vanish. Check `pmset -g log` before trusting a slow flight's numbers (an overnight battery once flew through
  the Mac's sleep). `pgrep -fl build_process.py` empty before and after realtime runs.
- A traceback is never "just one": a rare failed build once switched a map into a slow mode for the rest of the
  flight. Read what the failure switches.
- Limits: Workbench at 640x360, scripted sticks, no frame rate.
- Blender 5.2's `Region.active_panel_category` is read-only and unsupported headless: the sidebar's tab can't be
  switched by a script.
- A handler wrapped by a decorator with `*args` is handed the scene and the depsgraph (Blender hands a handler the
  scene alone only if its function takes one argument): an add-on handler once failed every frame that way, no
  stick reaching the drone, while the harness's own wrappers hid it. Fly something that runs the handlers unwrapped
  and look for "Error in bpy.app.handlers" in the output before calling a build ready.

## The core's flight

The core's flight (`crates/flight`, the same as Godot's) flies the drone through `eternal_return/core_flight.py`, once a
frame (not per tick: 100 Hz ticks against 60 Hz frames juddered). A map's loops and recenters are the add-on's own
decisions, the core's drone moved through `flight.rig_moved()`. It needs core 0.33.0. The add-on had a flight of its own
until December 2026; its last commit is `OWN_FLIGHT` in `tools/core_flight_check.py`.

- `tools/core_flight_check.py` flies the core repo's recorded scenarios (with TILTED, LONGER, MOVED and MORE:
  recordings, parented drones, Ground, a moving target, the camera's limits, Wrap, altitude), its map dives (when
  named), those recorded (`darb_record sphere_record mandelbrot_record`), those with Wrap on (`sphere_wrapped
  plane_wrapped`, ranges no dive leaves: each as its dive without), those that end in orbit or zoom held (`plane_orbit
  plane_zoom sphere_orbit`: the height holds), `torus_orbit` (Tidal Lock on with its Mesh off, orbit held some 50 levels
  down: the view's turn changes by under 2 degrees from one frame to the next, 19 when it jumped), and `plane_ride` (a
  drone at its Max Scale on a turning carrier: no loops). It checks the rig Blender draws against the core's pose. A
  recording must say `REPLAY exact` and its TIMELINE about 0. The `plane_` ones need `tools/make_test_maps.py`'s endless
  plane, and `sphere_orbit` its sphere (some 80 levels deep in 9 s). With `--baseline <repo>`, another checkout's flights
  must match exactly.
- With `--own <repo>` (a worktree of `OWN_FLIGHT`), it compares them with the add-on's own old flight: 0.3 to 1% apart
  (that one stepped its physics once a frame, not every 0.01 s). Known: `scale_up_moved_stale` about 9.75%;
  `lens_clip_bounded` 10.7% (the clip); `gems_dive` ends a loop apart; the core applies a clicked config's new scale
  limits one tick earlier; 3 m from a surface at 24 fps, a dive is 10% apart (the old auto scale was a frame late).
  Wrong in the old flight, not the core's: `ground` flew through Ground Height (it took the Drone's own Z for height,
  sideways on Add Drone's rig), a surface that moved over the drone went through it at full throttle (`target_moves`
  flies at half), a recording's TIMELINE was a frame off at each loop (`record_loops`, the maps'), and with Scale Camera
  off the camera shrank with a drone scaled up by hand past the camera's own Max Scale (the core's keeps its size). The
  Camera control stops up to a frame's step short of its limit by the core (0.4% at 144 fps, 5% at 15).
- With no Mac, on Linux: `pip install bpy` (5.2, Python 3.13) and `pysdl2-dll`, a `blender` script that reads Blender's
  command line and runs it on the `bpy` module, and `BLENDER=<it> CORE_REPO=<the engine repo, its binding built into
  python/eternal_return_core> FEATURES_SCENE=<a cube named Target, as the engine's tools/record_reference_features.py
  has it> TEST_MAPS=<a folder tools/make_test_maps.py filled>`. All 46 scenarios fly in about a minute, split in four.
- The engine repo's `tools/core_shadow_probe.py` and `core_shadow_all.py` flew the core in the shadow of the
  add-on's own flight, tick by tick: they need a checkout of `OWN_FLIGHT`. Build `Scene(surface=True)` for anchored
  and endless maps; apply the host's relabels before the core's step; catch endless recenters at
  `endless.shift_anchor`; the place tolerance counts relabel lengths.

## Measuring Blender's frame time

- The Mac's display is 60 Hz: a draw interval's median of about 17 ms means "at the cap", not GPU-bound. Measure
  stutters by draw-timestamp differences (over 25 ms), not mean fps: the shortfall is frames taking two refreshes.
- A draw's cost: `wm.redraw_timer(type='DRAW')` in a UI Blender with a POST_PIXEL handler that reads back one pixel
  (forcing a GPU sync); `DRAW_WIN_SWAP` waits for vsync and is useless. About 8 ms is the region's fixed cost at
  2752x1582. Workbench: any change in the scene costs the next draw about 7 ms against an unchanged redraw, so a
  static `redraw_timer` measures a cheap blit unless something changes between draws.
- cProfile roughly doubles small Python calls and in Python 3.13 profiles every thread: use `perf_counter` wrappers
  for real costs. `tools/probes/where_time_goes.py` over-counts code that drops Python's lock: compare versions with
  `tools/probes/build_times.py`.
- Two depsgraph evaluations a frame (the frame step, and tagged after the tick) are about a third of the main thread.
- **An unexplained main-thread wait: check Python's garbage collector first** (`tools/probes/gc_times.py`). A full
  collection over millions of cached objects once froze a flight 1.3 s and cost 3.4 s of a start; the flight now
  freezes the heap after each collection (`background.hold_heap()`, from flight start to end), so full collections
  scan only what's new. `faulthandler.dump_traceback_later` and macOS's `sample <pid>` show where threads wait.

## The Earth's frame rate in Blender

The tiles are streamed, selected and measured by the core (`EarthTiles`, the engine repo's `crates/earth`, which has
the tuning); `eternal_return/tiles3d.py` draws them. What the tuning found (November 2026, on the fanless M1 Air, with
the loader and the selection in Python still):

- Free flight from place to place, not a dive, is the test: a dive streams little. Downtown Tokyo at 40 to 600 m
  among the towers is the hardest case.
- The frame was CPU-bound on the main thread right at the vsync line: a warm Mac, or another app busy beside it,
  pushed every frame over. Two idle-spinning processes alone cost 1.4 ms a frame; the loader's threads run at
  macOS's utility quality of service.
- Google's quota (200 tile requests a second) is the limit in a city: spend requests well rather than open more
  connections. Order: the ground first, then the coarsest on screen, then nearest the view's middle.
- Motion (`tiles_motion`, on by default): a tile crossing the screen fast refines only into children already loaded,
  the drone's own ground excepted. The one visible trade-off: detail fills in as the drone slows.
- Drawing costs about 5.5 microseconds a tile; a tile's upload 0.25 to 0.94 ms by its texture's size (Blender makes
  textures only from float buffers).
- Known: auto scale steps of 1.5 to 4 times in one draw some seconds into a dive, as finer tiles replace coarser
  ground under the drone (about 100 m higher or lower).
- Each test Blender that loads the Earth is a billed Google session: count them. A made-up Earth is free: the engine
  crate's `synthetic::write_globe()` writes one to a folder, and a sphere map's "tiles" setting takes its
  `tileset.json`'s path. Tiles stream only as a view draws them: with no window, a flight_sim probe that calls
  `sphere.Floor().draw_view(..., into=<a GPUOffScreen>)` each frame.

## Controllers

If a controller "isn't connecting", compare `hidutil list` with `SDL_NumJoysticks()` in a headless Blender first.
Since macOS 27.2.1, Apple's GameController framework claims the RadioMaster's HID gamepad, so SDL's IOKit driver
skipped it: `controls.py` sets `SDL_HINT_JOYSTICK_MFI` to 0 before SDL starts (the environment's
`SDL_JOYSTICK_MFI=0` reproduces it in a probe). A future SDL or macOS update may change this again.

## The harness's gaps

What the Blender harness missed, and the plug (one line each, from October to December 2026). Godot's are in the
engine repo's `docs/testing.md`.

- 10-27 scripted-camera dives passed while real flights jumped -> `tools/flight_sim.py` flies the real tick.
- 10-29 tested at the agent's own clip settings -> plans use the user's real settings.
- 10-30 the tracked pilot steering at a far point teleported the drone -> `TRACK_LIMIT` and the TRACK event.
- 11-01 frame stepping hid that about 10% of real frames had no floor -> the real operator for draw and timer
  changes.
- 11-05 the harness's frames are a frame stale -> confirm one-frame lags with the real operator.
- 11-19 fps and coverage gains reported while arches were missing -> `tools/probes/missing_view.py` (live against
  settled), the worst pairs looked at.
- 11-21 renders before the settle made fake 80% seams -> `snap()` settles surface maps first.
- 11-22 Workbench frames in material gray hid the strapwork -> the harness copies the file's Solid shading.
- 11-23 headless builds ran in the tick with no worker latency -> `--realtime` for keeping up.
- 11-23 an afternoon of A/B runs flew the installed add-on -> always `--addon working`.
- 11-24 an unexplained main-thread wait was the garbage collector -> check it first.
- 11-25 the harness skipped the flight start's settle -> `start_flight` runs it.
- 11-25/26 only straight dives toward a point -> dive, glide and turns, each with a backward climb.
- 11-25 a template object that doesn't loop made fake seams -> test maps hold only the map and the rig.
- 11-26 the Penrose plane started 15% of its face out (a 482-loop plunge) -> one-face maps start as far out as the
  file's camera.
- 11-26 an unwrapped probe made settles run as flight starts -> probes use `functools.wraps`.
- 11-26 build processes broke every map with frames (a lock in a pickle) -> `keeping_up.sh` with no maps flies one
  map of every kind.
- 11-27 PNG files compared as files, and frame-stepped flights aren't pixel-deterministic -> `same_flights.sh
  --compare` against the baseline flown twice.
- 11-27 an overnight battery flew through the Mac's sleep -> runners hold the Mac awake; check `pmset -g log`.
- 11-27 stray build processes burned cores during realtime runs -> `build_process.leave_with()`; `pgrep` before and
  after.
- 11-27 a rare failed build switched a map into a slow mode -> a traceback is never "just one".
- 11-27 a settled view that's wrong passes both probes -> ask what the user sees; look at the frames.
- 11-29 `missing_view` rebuilt giant windows at each sample and said how much was missing, not what ->
  `tools/probes/giant_cover.py`; `MISSING_WHY`.
- 11-29 smooth-chart level calls had no Rust-side vectors -> `tools/checks/keep_near.py` and `lattice_near.py` on
  the recorded builds.
- 11-30 a floor level standing off the surface passed everything -> `tools/probes/slabs.py`.
- 11-30 the floor's decisions moved to the core with no Python left to compare -> the engine repo's
  `vectors/engine/settle.json`; realtime flights exercise the core's decisions, frame-stepped ones don't.
- 11-30 a single run's worst sample says nothing -> fly it several times.
- 11-30 a cache added to a pickled class broke every replay of older recordings -> read such caches with
  `__dict__.get`.
- 12-01 a new helper took an existing function's name and compiled -> CI's `defined_twice` check.
- 12-01 tick-speed changes checked frame-stepped only let a realtime floor gap in -> realtime runs for tick changes.
- 12-10 Fly by the Core read a stale `matrix_world` at flight start -> `matrix_basis`; the MOVED scenario.
- 12-21 the fog's distance driver divided by Clip Start unguarded, which reads 0 without the add-on, its "Division
  by Zero in Driver" in every planning run of a surface map unexamined -> `tools/checks/drivers_valid.py`, both
  ways (an error message in a tool's output is read, not taken for noise).
- 12-22 the drone's size after a held zoom was never measured: wrong after flying at a surface, then, that mended, after
  a zoom alone close to one -> `tools/checks/zoom_release.py`.
- 12-23 a new map was only ever looked at in flight, where its floor had been placed again: drawn about the drone, away
  from the map, until then -> `tools/checks/new_map_floor.py`.
- 12-23 Lens Clip was never held with its object past the clip end: the clip start went past it and nothing was drawn ->
  `tools/checks/lens_clip_end.py`.
