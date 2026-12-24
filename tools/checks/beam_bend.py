"""The frames' bent beams (parts.write_level(): an edge piece where the floor bends between its posts, drawn as its two
halves, each sheared) on a surface map opened in Blender, by the repo's working copy of the add-on:

    Blender -b <map.blend> --factory-startup --python-use-system-env --python tools/checks/beam_bend.py [-- <levels>]

(PYTHONPATH: where the eternal_return_core package is, e.g. the core's checkout's python folder.)

For each of the map's first <levels> levels (4), round the point below the drone camera:
- the halves: every bent beam's two halves meet at its middle, start at its first post and end at its second as the
  straight beam does (the points and frames read back from the level's object, as written);
- the lift: how far the floor's own middle between the posts (the next finer level's lattice point there, a map
  whose levels split in two) is off the chord between them, against the beam's middle's lift: what's left of the gap,
  as a share of the beam's length, beside what a straight beam leaves;
- the giant piece: the level's giant pieces round the same point (lattice.add_levels(), the core's Bend::Halves) have
  their corners where the instanced pieces' are (the level's object's instances, worked out from its points and
  frames as written and the pieces' faces, cut in halves as their meshes are): a level looks the same drawn either
  way, and doesn't jump when it's handed over.
PASS or FAIL at the end.
"""

import importlib
import os
import sys
import types

import bpy
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
RADIUS = 3.0          # cells of a level looked at round the point
APART = 1e-4          # of a level's cell: how far apart two places may be (the object's are float32)
CUT = 0.03            # of a level's giant corners: how many may be off the instanced ones (faces cut at the window)


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    levels = int(arguments[0]) if arguments else 4
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    parts = importlib.import_module(PACKAGE + ".parts")
    scene = bpy.context.scene
    camera_obj = scene.drone_rig.camera if hasattr(scene, "drone_rig") else scene.camera
    camera_obj = camera_obj or scene.camera
    failed, checked = [], 0
    for obj in scene.objects:
        settings = obj.get(parts.PROPERTY)
        if settings is None or not parts._has(settings, "edge"):
            continue
        lattice = parts.lattice_of(obj)
        if not parts.floor_bends(obj):
            print(f"BEND {obj.name}: its floor doesn't bend")
            continue
        checked += 1
        world = lattice.world(obj)
        _camera, q, h = lattice.camera(obj, world, camera_obj.matrix_world.translation)
        below = lattice.below(obj, world, q)
        placer = lattice.placer(world, h)
        plain = settings.to_dict()
        collection, phases, shape = parts.references(obj, settings)
        # The pieces' corners as the giant pieces are made of them (Shape.faces: the meshes' own faces, an arch's
        # cap in convex parts), the edge piece's whole and as its halves: [vertex, edge, first half, second half]
        solid = [np.concatenate([face for face, _index in shape.faces[kind]]) for kind in (0, 1)]
        edge_faces = [np.asarray(face, dtype=float) for face, _index in shape.faces[1]]
        sizes = np.array([len(face) for face in edge_faces])
        solid += [half[0] for half in parts.halves(np.concatenate(edge_faces), sizes, np.zeros((len(sizes), 4)))]
        first = int(parts.setting(settings, "first_level"))
        step = parts.level_step(lattice)
        level_obj = parts.pool(obj)[0]
        for level in [k for k in range(first, first + 4 * levels * step) if parts.drawn(lattice, k, first)][:levels]:
            pieces = lattice.pieces(world, level, lattice.center(world, below, level), RADIUS, plain, shape)
            phase = parts.level_phase(level, phases, step)
            origin = np.array([float(v) for v in pieces.origin(placer)])
            scale = pieces.scale(world.rho)
            cell = scale * float(pieces.center_frame[2])
            parts.write_level(level_obj, world, level, pieces, origin, phase, RADIUS)
            mesh = level_obj.data
            count = len(mesh.vertices)
            read = lambda name, field, width: np.array(
                [0.0] * (count * width)) if not count else _read(mesh, name, field, count, width)
            points = read("position", "vector", 3).reshape(-1, 3)
            frames = read("frame", "value", 16).reshape(-1, 4, 4).transpose(0, 2, 1)
            which = _read(mesh, "ref", "value", count, 1).astype(int).ravel()
            bent = np.flatnonzero(pieces.bends)
            n = len(pieces.places)
            if not len(bent):
                failed.append(f"level {level}: no beam bends")
                continue
            # The halves: one piece at its middle, the straight piece's at its ends
            one, two = frames[bent], frames[n:]
            length = np.linalg.norm(one[:, :3, 0], axis=1)
            at = lambda m, x: m[:, :3, 0] * x + m[:, :3, 3]
            gaps = [np.abs(at(one, 0.5) - at(two, 0.5)).max(axis=1), np.abs(one[:, :3, 1:3] - two[:, :3, 1:3]).max(axis=(1, 2)),
                    np.abs(at(one, 0.0)).max(axis=1),
                    np.abs(at(two, 1.0) - scale * pieces.sizes[bent, None] * pieces.frames[bent][:, :, 0]).max(axis=1)]
            halves = float(max((gap / length).max() for gap in gaps))
            if not (which[n:] == phase * parts.REFS + 3).all() or not (which[bent] == phase * parts.REFS + 2).all():
                failed.append(f"level {level}: a bent beam's points aren't its two halves' meshes")
            if halves > APART:
                failed.append(f"level {level}: a bent beam's halves {halves:.3g} of its length apart")
            # The lift: the floor's middle (the finer level's lattice point) off the chord, and what the bend leaves
            lift_text = "the lift not looked at (its levels don't split in two)"
            if getattr(lattice, "ratio", 2.0) == 2.0 and step == 1:
                finer = lattice.pieces(world, level + 1, lattice.center(world, below, level + 1), 2.0 * RADIUS + 4.0,
                                       plain, shape)
                # (a sphere's pieces come without their lattice points: its posts stand on them)
                floor = getattr(finer, "points", finer.places[finer.kinds == 0])
                floor = np.array([float(v) for v in finer.origin(placer)]) + finer.scale(world.rho) * floor
                chord = origin + scale * pieces.distance_points[bent]
                near = np.linalg.norm(chord[:, None] - floor[None], axis=2)
                middle = floor[near.argmin(axis=1)]
                # (only where the finer level's points reach: its nearest within a fifth of the beam of the chord)
                reached = near.min(axis=1) < 0.2 * length
                z = pieces.frames[bent][:, :, 2]
                unit = z / np.linalg.norm(z, axis=1, keepdims=True)
                sag = np.sum((middle - chord) * unit, axis=1) / length
                lifted = pieces.bends[bent] * np.linalg.norm(z, axis=1) * scale * pieces.sizes[bent] / length
                left = np.abs(sag - lifted)[reached]
                straight = np.abs(sag)[reached]
                lift_text = (f"the floor's middle off the chord {straight.mean():.4f} of a beam's length on average "
                             f"({straight.max():.4f} at most), {left.mean():.4f} left by the bend ({left.max():.4f})")
                if reached.sum() < 4:
                    failed.append(f"level {level}: only {int(reached.sum())} beams with the floor's middle found")
                elif straight.mean() > 1e-4 and left.mean() > 0.5 * straight.mean():
                    failed.append(f"level {level}: the bend leaves {left.mean():.3g} of {straight.mean():.3g}")
            # The giant pieces' corners against the instanced pieces'
            instanced = np.concatenate([points[row] + solid[which[row] % parts.REFS] @ frames[row, :3, :3].T
                                        + frames[row, :3, 3] for row in range(count)])
            # (a window of a cell: on a mesh whose cells differ much, Suzanne's coarsest, one of two has pieces the
            # instanced ones laid out RADIUS cells round don't reach)
            window = cell
            # (a camera on the floor at the level's point, the pieces round it in its window)
            found = lattice.add_levels(world, origin, origin, 0.5 * cell, {level: window}, [level], plain, shape,
                                       phases, placer)
            giant = np.concatenate([faces.corners for faces in found]) if found else np.zeros((0, 3))
            # (a face cut at the window has corners the instanced pieces haven't, and the window is a cube in each
            # piece's own axes: only corners inside the ball every such cube holds)
            giant = giant[np.linalg.norm(giant, axis=1) < 0.98 * window] + origin
            apart = np.concatenate([np.linalg.norm(giant[chunk:chunk + 2000, None] - instanced[None], axis=2).min(axis=1)
                                    for chunk in range(0, len(giant), 2000)] or [np.zeros(0)]) / cell
            # (a few are still a window's cut's, on a mesh whose cells differ much: Suzanne's, 1 in 100, straight
            # beams or bent; a bend the giant pieces hadn't would be every beam's corners, a third of them all)
            off = int((apart > APART * 10.0).sum())
            if not len(giant):
                failed.append(f"level {level}: no giant pieces round the point")
            elif off > CUT * len(giant):
                failed.append(f"level {level}: {off} of the giant pieces' {len(giant)} corners off the instanced ones', "
                              f"by up to {apart.max():.3g} of a cell")
            print(f"BEND {obj.name} level {level}: {len(bent)} of {int((pieces.kinds == 1).sum())} beams bent, by "
                  f"{np.abs(pieces.bends[bent]).mean():.4f} on average ({np.abs(pieces.bends[bent]).max():.4f} at most); "
                  f"halves {halves:.2g} apart; {lift_text}; {len(giant) - off} of {len(giant)} giant corners on an "
                  f"instanced one (within {np.sort(apart)[len(apart) - off - 1] if len(apart) > off else 0.0:.2g} of a cell)")
    if not checked:
        failed.append("no map with edge pieces on a floor that bends in the file")
    for line in failed:
        print("BEND FAIL", line)
    print("BEND", "FAIL" if failed else "PASS")


def _read(mesh, name, field, count, width):
    values = np.zeros(count * width, dtype=np.float32 if name != "ref" else np.int32)
    mesh.attributes[name].data.foreach_get(field, values)
    return values.astype(float)


main()
