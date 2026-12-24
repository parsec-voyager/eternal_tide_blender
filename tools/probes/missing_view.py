"""Flight harness probe (tools/flight_sim.py --probe): how much of the view is missing, the floor's levels and the 3D
frames not keeping up with the drone, against the map fully built where the camera is. The test that matters for any
change to an endless map's builds, scheduling or speed (whether frames and floors keep up, not just fps): fly it
--realtime, diving and flying backward away from the floor fast (tools/dive_back_plan.py), on every map the change
touches, and look at the worst pictures.

Every MISSING_EVERY frames from MISSING_FROM s: the view rendered as it is (live); then every surface map settled here
and now (the engine's worker threads left out, MISSING_ROUNDS rounds) and rendered again (settled). The share of the
view's pixels that changed (by more than CHANGED in any channel) is what the pilot was missing. The settle builds
again only the floor levels missing or no longer covering the drone, not those merely due for a refresh (outlines round
where the camera is now, finer cuts, trims), whose detail changed the picture by some 3% at every sample without
anything missing. MISSING lines (and which levels the settle added or built again); MISSING_OUT gets the worst samples
as live|settled pictures. The settle builds what was missing, so the flight goes on from a fully built map after a
sample (fewer misses after it than a real flight would have): compare versions on the same plan.

With MISSING_WHY (a share of the view, e.g. 0.04), a sample missing that much says which objects the missing pixels
are (WHY lines): the settled picture rendered again with each kind hidden in turn (floor levels, 3D frames' instanced
levels, giant levels), then each object of a kind holding over a tenth of them, with whether the settle added it, built
it again or left it (left: it stood in the wrong place, or hidden). Some 0.3 s a render, a few dozen at such a sample.
"""

import importlib
import os

import numpy as np

EVERY = int(os.environ.get("MISSING_EVERY", "90"))
FROM = float(os.environ.get("MISSING_FROM", "1.0"))
ROUNDS = int(os.environ.get("MISSING_ROUNDS", "10"))
WHY = float(os.environ.get("MISSING_WHY", "inf"))
CHANGED = 0.12
ROWS = []


def _render(scene, path):
    import bpy
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path, check_existing=False)
    w, h = image.size
    pixels = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(h, w, 4)[::-1, :, :3]


def objects_of(maps, parts, ss):
    """The objects that draw the maps' levels: (its kind, its level) by each one's name"""
    found = {}
    for obj in maps:
        drawn = ss._drawn.get(obj.name)
        frames = parts._drawn.get(obj.name)
        for kind, levels in (("floor", {d: entry[0] for d, entry in drawn.levels.items()} if drawn else {}),
                             ("frames", frames.levels if frames else {}), ("giant", frames.giants if frames else {})):
            found.update({o.name: (kind, d) for d, o in levels.items() if o is not None})
    return found


def settled_here(m, maps, surface, parts, ss, background, tiling):
    """Every map built whole where the camera is, here and now. The objects written on the way, by name."""
    import bpy
    written = set()
    saved = (background.enabled, ss.BUILD_BUDGET, tiling.write_laid, parts.write_points)

    def noting(write):
        def noted(obj, *args):
            written.add(obj.name)
            return write(obj, *args)
        return noted
    try:
        # (no time at all: a floor level is built only if it's missing or no longer covers the drone)
        background.enabled, ss.BUILD_BUDGET = False, -1.0
        tiling.write_laid, parts.write_points = noting(tiling.write_laid), noting(parts.write_points)
        camera = m.drone_camera.matrix_world
        for _ in range(ROUNDS):
            before = len(written)
            for obj in maps:
                surface.settle(obj, camera.translation)
                if parts.is_parts(obj):
                    parts.settle(obj, camera.translation, budget=60.0, view=camera.to_3x3())
            if len(written) == before:
                break
        bpy.context.view_layer.update()
    finally:
        background.enabled, ss.BUILD_BUDGET, tiling.write_laid, parts.write_points = saved
    return written


def frame(t, number, m, scene):
    if number % EVERY or t < FROM:
        return
    import bpy
    package = m.__name__.rpartition(".")[0]
    surface, parts, ss, background, tiling = (
        importlib.import_module(f"{package}.{name}")
        for name in ("surface", "parts", "surface_substitution", "background", "tiling"))
    out = os.environ.get("MISSING_OUT") or os.path.dirname(bpy.data.filepath)
    maps = surface.surface_objects(scene)
    if not maps:
        return
    live = _render(scene, os.path.join(out, "_live.png"))
    before = set(objects_of(maps, parts, ss).values())
    written = settled_here(m, maps, surface, parts, ss, background, tiling)
    settled = _render(scene, os.path.join(out, "_settled.png"))
    names = objects_of(maps, parts, ss)
    built = {names[name] for name in written if name in names}
    share = float((np.abs(live - settled).max(axis=2) > CHANGED).mean())
    ROWS.append((t, number, share))
    print(f"MISSING t={t:.2f} f{number}: {100 * share:.1f}% of the view; the settle added {sorted(built - before)}, "
          f"built again {sorted(built & before)}", flush=True)
    if share >= WHY:
        why(scene, names, live, settled, out, number, before, built)
    if share >= max(r[2] for r in ROWS) and share > 0.01:
        h, w = live.shape[:2]
        both = np.zeros((h, 2 * w + 8, 4), np.float32)
        both[..., 3] = 1.0
        both[:, :w, :3] = live
        both[:, w + 8:, :3] = settled
        image = bpy.data.images.new("_missing_pair", 2 * w + 8, h)
        image.pixels.foreach_set(both[::-1].ravel())
        image.filepath_raw = os.path.join(out, f"missing_{number:05d}.png")
        image.file_format = 'PNG'
        image.save()
        bpy.data.images.remove(image)


def why(scene, names, live, settled, out, number, before, built):
    """Which of the settled picture's objects the missing pixels are (see MISSING_WHY): each kind hidden in turn, then
    each object of a kind holding over a tenth of them, by the share of the missing pixels hiding it changes"""
    missing = np.abs(live - settled).max(axis=2) > CHANGED
    total = max(int(missing.sum()), 1)

    def share_of(objects):
        for o in objects:
            o.hide_render = True
        try:
            picture = _render(scene, os.path.join(out, "_why.png"))
        finally:
            for o in objects:
                o.hide_render = False
        return float(((np.abs(picture - settled).max(axis=2) > CHANGED) & missing).sum() / total)

    kinds = {}
    for name, key in names.items():
        o = scene.objects.get(name)
        if o is not None and not o.hide_render:
            kinds.setdefault(key[0], []).append((o, key))
    lines = []
    for kind, part in sorted(((k, share_of([o for o, _key in objects])) for k, objects in kinds.items()),
                             key=lambda kp: -kp[1]):
        found = []
        for o, key in (kinds[kind] if part > 0.1 else ()):
            each = share_of([o])
            if each > 0.02:
                settle = "left it" if key not in built else "built it again" if key in before else "added it"
                found.append((each, f"level {key[1]} {100 * each:.0f}% (the settle {settle})"))
        lines.append(f"{kind} {100 * part:.0f}%" + (": " + "; ".join(s for _e, s in sorted(found, reverse=True))
                                                     if found else ""))
    print(f"WHY f{number}: {', '.join(lines)}", flush=True)


def report(out):
    if not ROWS:
        print("MISSING no samples", flush=True)
        return
    shares = np.array([r[2] for r in ROWS])
    worst = ROWS[int(np.argmax(shares))]
    print(f"MISSING {len(ROWS)} samples: over 1% of the view in {100 * (shares > 0.01).mean():.0f}% of them, median "
          f"{100 * np.median(shares):.1f}%, mean {100 * shares.mean():.1f}%, worst {100 * worst[2]:.1f}% at "
          f"t={worst[0]:.2f} (f{worst[1]})", flush=True)
