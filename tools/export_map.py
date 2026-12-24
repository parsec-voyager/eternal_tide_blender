"""A surface map exported for a host without Python (the Rust engine's own: Godot): one JSON file with what the
engine's floor needs and never changes while flying. The mesh (each face's corners, positions, stretch, bend, each
face's ball for the point below's search), the world (its text, rho, k), each vertex's tile edge, the colors, the
floor's settings, the add-on's constants the builds and the tick use, and where the drone's camera starts (map units).
- A cells map (format 1): the rule's cell kinds, the motif's bars as the floor's builds take them and its pieces as the
  giant levels' tint does. A flat-faced map, or a smooth one (of quads, of triangles or of both), whose chart the host
  makes from the mesh itself.
- A substitution rule's map (format 2, which a host that reads only 1 refuses): the rule by its name (its tables are
  built into the engine), its faces as the rule sees them (rule_faces()), and its motif's settings (style, half width,
  outline): the host makes the motif's bars of every kind and mirroring itself, and what a giant level's bar is looked
  for among (the engine's motif.rs, held to the add-on's motif.py), and the giant levels' reach from the rule. A
  flat-faced map. Its 3D frames as a cells map's (frames_of(): the settings, the pieces and parts.py's constants); the
  host makes the lattice the frames stand on from the faces (the engine's sub_pieces::lattice()), which for faces the
  rule's tiles are cut to (a girih mesh) needs each face's frame's turn and first corner's label (rule_faces()).
- An endless fractal's map (fractal.py: the Sierpinski tetrahedron, the Cantor cubes), written as <name>.fractal.json,
  which the host tells by that suffix: its endless settings as the add-on keeps them, its anchor and horizon, the
  levels it may hold (its pool of level objects), the shapes its cells draw (their meshes, each face's tint and
  accent) and what the levels' geometry nodes are given (how far the fog lets them draw, the accent's turn of hue)
  (fractal_of()).
- A map made of copies of itself (a tree: copies_design.py says how one's designed), written as <name>.copies.json: its
  rules, read from the kinds' own objects and empties (the preview is never exported), told from its home piece's axes
  (copies_of()).
    Blender -b <map.blend> --python tools/export_map.py -- <out.json> [<object name>]
Without a name, the first surface map object in the file (a cells map's before a rule's), or in a file with none, its
first endless fractal, or its first home piece. The add-on's modules are imported from the repo this file is in (its
eternal_return/), or from the folder $ETERNAL_RETURN names.
"""

import importlib
import json
import math
import os
import sys
import types

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copies_design  # noqa: E402
import export_common  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "eternal_return"


def floats(a):
    return [float(x) for x in np.asarray(a, dtype=np.float64).ravel()]


def ints(a):
    return [int(x) for x in np.asarray(a).ravel()]


# The rules the engine has built in (eternal_return_engine::rule::Rule::shared): a map of another can't be flown
ENGINE_RULES = ("penrose", "darb_imam")


def fraction(f):
    return [str(f.numerator), str(f.denominator)]


def rule_faces(faces):
    """A substitution map's faces as the rule sees them (surface_substitution.Faces; the engine's faces::Faces): each
    face's stretch (sigma, sigma_hi), whether its tiles are cut to it (clip), its frame in the tiling's plane (its
    second side's direction, ev_x and ev_y as floats and q_ev_x and q_ev_y exactly, Q(sqrt 5) pairs of fractions; cut to
    it, its polygon's ring points and its sides' normals and lengths) as the distinct "shapes" and each face's
    ("shape_of"), its level 0 tiles ([kind, rot, mirror, tau]) the same way ("tile_sets", "tiles_of"), and the ball
    round its corners (middle, radius: the faces' own, not the chart's, which are a rounding off them: which faces a
    window reaches is decided by these). Faces the tiles are cut to (clip: a girih mesh) also give each face's frame's
    turn in the tiling's plane ("turn") and its first corner's label there ("first", a ring point): what joins the
    faces into frames for the 3D frames' lattice (a point z of a face's frame is zeta^turn z + first). Whole numbers of
    any size as decimal strings."""
    shapes, shape_of, tile_sets, tiles_of = {}, [], {}, []
    for f in range(len(faces.tiles)):
        shape = {"ev_x": float(faces.ev_x[f]), "ev_y": float(faces.ev_y[f]),
                 "q_ev_x": [fraction(c) for c in faces.q_ev_x[f]], "q_ev_y": [fraction(c) for c in faces.q_ev_y[f]]}
        if faces.clip:
            shape.update(polygon=[[str(int(c)) for c in corner] for corner in faces.polygon[f]],
                         side_normals=floats(faces.side_normals[f]), side_lengths=floats(faces.side_lengths[f]))
        shape_of.append(shapes.setdefault(json.dumps(shape), len(shapes)))
        tiles = [[int(k), int(r), bool(m), [str(int(c)) for c in tau]] for k, r, m, tau in faces.tiles[f]]
        tiles_of.append(tile_sets.setdefault(json.dumps(tiles), len(tile_sets)))
    out = {"sigma": floats(faces.sigma), "sigma_hi": floats(faces.sigma_hi), "clip": bool(faces.clip),
           "shapes": [json.loads(s) for s in shapes], "shape_of": shape_of,
           "tile_sets": [json.loads(s) for s in tile_sets], "tiles_of": tiles_of,
           "middle": floats(faces.middle), "radius": floats(faces.radius)}
    if faces.clip:
        out.update(turn=ints(faces.turn), first=[[str(int(c)) for c in labels[0]] for labels in faces.labels])
    return out


def frames_of(obj, parts, surface, schedule):
    """The map's 3D frames (parts.py), or None: its settings (with parts.DEFAULTS for those it leaves out), its pieces
    (their solids' polygons, axes, extents, open caps and colors, by kind) and parts' constants the frames' tick uses"""
    settings = obj.get(parts.PROPERTY)
    if settings is None:
        return None
    plain = json.loads(json.dumps(settings.to_dict() if hasattr(settings, "to_dict") else dict(settings),
                                  default=parts._plain))
    fade = plain.get("fade", parts.DEFAULTS["fade"])
    return {
        "settings": {**{k: float(parts.setting(plain, k)) for k in ("first_level", "build", "ahead", "margin", "fine",
                                                                    "exact_from", "window", "count")},
                     "fade": [float(f) for f in fade] if fade else None},
        "pieces": [{"on": p.get("on", "vertex"), "polygon": [[float(u) for u in c] for c in p["polygon"]],
                    "axes": p.get("axes", "xy"), "low": float(p.get("low", 0.0)), "high": float(p.get("high", 1.0)),
                    "open": list(p.get("open", [])),
                    "colors": [[float(u) for u in c] for c in p.get("colors", [[0.8, 0.8, 0.8, 1.0]])]}
                   for p in plain["pieces"]],
        "constants": {"build_budget": parts.BUILD_BUDGET, "loops_stale": parts.LOOPS_STALE, "ink": parts.INK,
                      "lead_most": parts.LEAD_MOST, "cost_first": parts.COST_FIRST, "level_batch": parts.LEVEL_BATCH,
                      "rising_late": parts.RISING_LATE, "global_points": surface.GLOBAL_POINTS,
                      "first_reach": surface.FIRST_REACH, "level_cells": parts.LEVEL_CELLS,
                      "climb_lead": parts.CLIMB_LEAD, "views_least": parts.VIEWS_LEAST, "views_most": parts.VIEWS_MOST,
                      "shell_step": parts.SHELL_STEP, "overbuilt": schedule.OVERBUILT},
    }


def input_value(modifier, name):
    """A geometry nodes modifier's input by its socket's name (its value as evaluated: a driven one's too)"""
    item = next(i for i in modifier.node_group.interface.items_tree
                if i.item_type == 'SOCKET' and i.in_out == 'INPUT' and i.name == name)
    return getattr(modifier.properties.inputs, item.identifier).value


def shape_mesh(shape_obj):
    """A cell's shape as its template object holds it, in cell units (the geometry nodes take its mesh as it is): its
    corners, its faces (wound outward), each face's tint (its "Col", linear, which the cell's color is multiplied by)
    and whether it's an accent face ("part" 1: the cell's color turned "Accent" round the color wheel)"""
    mesh = shape_obj.data
    tint = mesh.color_attributes.get("Col")
    part = mesh.attributes.get("part")
    faces = [[int(v) for v in p.vertices] for p in mesh.polygons]
    tints = [floats(tint.data[p.loop_start].color) if tint is not None else [1.0, 1.0, 1.0, 1.0] for p in mesh.polygons]
    parts = [float(part.data[p.index].value) if part is not None else 0.0 for p in mesh.polygons]
    return {"positions": floats([v.co for v in mesh.vertices]), "faces": faces, "tints": tints, "parts": parts}


def fractal_of(obj, fractal, endless):
    """An endless fractal's map (see the module's docstring): what the host's ErFractal flies and draws, the drone's
    camera where it starts (map units from the map's origin, in its axes)"""
    settings = obj[endless.PROPERTY].to_dict()
    # (the eye is the add-on's: the host's levels draw from the camera itself)
    settings["fractal"] = {k: v for k, v in settings["fractal"].items() if k != "eye"}
    settings = json.loads(json.dumps(settings, default=list))
    levels = fractal.level_objects(obj)
    if not levels:
        raise SystemExit(f"{obj.name}: an endless fractal without level objects")
    modifier = next((m for m in levels[0].modifiers if m.type == 'NODES'), None)
    if modifier is None:
        raise SystemExit(f"{obj.name}: its level objects draw nothing (no geometry nodes)")
    closed, middle = input_value(modifier, "Closed"), input_value(modifier, "Middle")
    camera_obj = export_common.start_camera()
    camera = obj.matrix_world.inverted() @ camera_obj.matrix_world.translation if camera_obj is not None else None
    # The map selected (it's what's flown): its scaling config applied first, as the add-on does on a click
    export_common.apply_scaling_config(obj)
    return {
        "format": 1,
        "kind": "fractal",
        "name": obj.name,
        "endless": settings,
        # The anchor as the add-on stores it (hex), and the highest digit made up so far
        "anchor": obj.get(endless.ANCHOR, ""),
        "horizon": obj.get(endless.HORIZON),
        # The levels it may hold at once (fractal.level_range()'s pool), the shapes its cells draw, and the geometry
        # nodes' inputs: Reach (nothing drawn further than so many of the eye's scales: the fog's reach), Factor, Bud
        # and Accent
        "pool": len(levels),
        "shapes": {"closed": shape_mesh(closed), "middle": shape_mesh(middle)},
        "reach": float(input_value(modifier, "Reach")),
        "accent": float(input_value(modifier, "Accent")),
        "camera": None if camera is None else floats(camera),
        "sky": export_common.sky(obj.matrix_world),
        "config": export_common.config_json(obj.get("scaling_config")),
        "configs": export_common.configs(obj.matrix_world),
        "scene": export_common.scene_settings(),
        "rig": export_common.rig(obj.matrix_world),
    }


def copies_of(home):
    """A map made of copies of itself (see the module's docstring): what the host's ErCopies flies and draws, the drone's
    camera where it starts (the home piece's units, in its axes)"""
    camera_obj = bpy.context.scene.camera or bpy.data.objects.get("Drone_Camera")
    if camera_obj is None:
        raise SystemExit(f"{home.name}: no camera in the scene, so no place to start from")
    rules = copies_design.rules_of(home)
    # The map selected (it's what's flown): its scaling config applied first, as the add-on does on a click
    export_common.apply_scaling_config(home)
    data = {
        "format": 1,
        "kind": "copies",
        "name": home.name,
        "rules": rules,
        # The map's origin is the home piece's, and its unit the piece's
        "center": ["0", "0", "0"],
        "unit": 1.0,
        "camera": floats(home.matrix_world.inverted() @ camera_obj.matrix_world.translation),
        "sky": export_common.sky(home.matrix_world),
        "config": export_common.config_json(home.get("scaling_config")),
        "configs": export_common.configs(home.matrix_world),
        "scene": export_common.scene_settings(),
        "rig": export_common.rig(home.matrix_world),
    }
    control = data["scene"].get("control_settings", {})
    if rules["endless"] and control.get("auto_scale_max_at_start"):
        print(f"EXPORT {home.name}: endless, and Max Distance From the Start is on: the drone grows no bigger than it "
              "starts, so it can't climb out")
    return data


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = arguments[0]
    name = arguments[1] if len(arguments) > 1 else None
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.environ.get("ETERNAL_RETURN", os.path.join(REPO, PACKAGE))]
    sys.modules[PACKAGE] = package
    surface = importlib.import_module(PACKAGE + ".surface")
    fractal = importlib.import_module(PACKAGE + ".fractal")
    endless = importlib.import_module(PACKAGE + ".endless")
    named = bpy.data.objects.get(name) if name is not None else None
    surfaces = [o for o in bpy.data.objects if o.get(surface.PROPERTY) is not None]
    homes = copies_design.homes()
    fractals = [o for o in bpy.data.objects if fractal.is_fractal(o)]
    if (named is not None and fractal.is_fractal(named)) or (name is None and not surfaces and fractals):
        obj = named or fractals[0]
        data = fractal_of(obj, fractal, endless)
        if not out.endswith(".fractal.json"):
            print(f"EXPORT {obj.name}: a fractal's map is told by its name's .fractal.json (main.gd), not {out}")
        with open(out, "w") as f:
            json.dump(data, f)
        shapes = data["shapes"]
        print(f"EXPORT {obj.name}: endless fractal, factor {data['endless']['factor']}, "
              f"{len(data['endless']['fractal']['kept'])} kept digits, {len(shapes['closed']['faces'])} closed and "
              f"{len(shapes['middle']['faces'])} middle faces, anchor {data['anchor']}, {os.path.getsize(out)} bytes")
        return
    if (named is not None and copies_design.is_home(named)) or (name is None and not surfaces and homes):
        data = copies_of(named or homes[0])
        if not out.endswith(".copies.json"):
            print(f"EXPORT {data['name']}: a map of copies is told by its name's .copies.json (main.gd), not {out}")
        with open(out, "w") as f:
            json.dump(data, f)
        kinds = data["rules"]["kinds"]
        print(f"EXPORT {data['name']}: {len(kinds)} kinds ({', '.join(kinds)}), "
              f"{sum(len(kind['copies']) for kind in kinds.values())} copies, "
              f"{sum(len(kind['solids']) for kind in kinds.values())} solids, "
              f"{'endless' if data['rules']['endless'] else 'the home piece the biggest'}, seed {data['rules']['seed']}, "
              f"{os.path.getsize(out)} bytes")
        return
    ss = importlib.import_module(PACKAGE + ".surface_substitution")
    cells = importlib.import_module(PACKAGE + ".surface_cells")
    substitution = importlib.import_module(PACKAGE + ".substitution")
    schedule = importlib.import_module(PACKAGE + ".schedule")
    tiling = importlib.import_module(PACKAGE + ".tiling")
    parts = importlib.import_module(PACKAGE + ".parts")
    if name is None:
        if not surfaces:
            raise SystemExit("EXPORT: no surface map or endless fractal in this file (export_scene.py takes a scene of "
                             "plain objects, export_earth.py an Earth map)")
        name = min(surfaces, key=surface.is_substitution).name
    obj = bpy.data.objects[name]
    world = surface.world_of(obj)
    top = world.topology
    chart = top.chart
    # A smooth chart (of quads, of triangles or of both): the host makes it from the mesh itself (the core's supply.rs)
    if not chart.flat_cells and chart.name not in ("catmull_clark", "loop", "stam_loop"):
        raise SystemExit(f"{name}: a {chart.name} chart isn't one the host makes")
    substitution_map = surface.is_substitution(obj)
    try:
        faces = ss.faces_of(obj, top)
    except ValueError as error:
        # (the add-on draws a rhomb rule, Penrose's, on quads only: a triangle or mixed mesh with one raises here, and
        # the engine would refuse its data too, faces::Faces::fits)
        raise SystemExit(f"{name}: the add-on has no such map: {error}")
    rule = faces.rule
    if substitution_map:
        if rule.name not in ENGINE_RULES:
            raise SystemExit(f"{name}: the rule {rule.name} isn't one the engine has ({', '.join(ENGINE_RULES)})")
        if not faces.clip and any(int(s) != 4 for s in top.sides):
            raise SystemExit(f"{name}: the rule {rule.name} has its tiles as the faces, which are quads only (a triangle is not one)")
    outlined, cores = ss.motifs_of(obj)

    def bars(motif):
        out = []
        for kind in rule.kinds:
            polygons, counts, codes, flat, _middles, _by_size = ss.motif_bars(motif, int(kind), False)
            out.append({"kind": int(kind), "polygons": floats(polygons), "width": int(polygons.shape[1]),
                        "counts": ints(counts), "codes": ints(codes), "span": float(ss.bar_span(motif, int(kind), False)),
                        "outermost": ints(ss.outermost(flat))})
        return out

    motif = ss.motif_of(obj)
    pieces = None if substitution_map else [
        {"kind": int(kind), "polygons": floats(polygons), "width": int(np.asarray(polygons).shape[1]),
         "counts": ints(counts), "edges": ints(motif.edges[kind]), "paints": ints(motif.paints[kind])}
        for kind, (polygons, counts) in motif.bars.items()]
    floor_color, outline_color, share, palette, paints = ss.colors_of(obj)
    camera_obj = export_common.start_camera()
    camera = surface.map_point(obj, camera_obj.matrix_world.translation) if camera_obj is not None else None
    fade = list(ss.setting(obj, "fade") or [])[:2]
    # The map selected (it's what's flown): its scaling config applied first, as the add-on does on a click
    export_common.apply_scaling_config(obj)
    data = {
        "format": 2 if substitution_map else 1,
        "name": name,
        "mesh": {"chart": "bilinear" if chart.flat_cells else chart.name,
                 "corners": [ints(c) for c in top.corners], "positions": floats(top.positions),
                 "sigma_lo": floats(top.sigma_lo), "sigma_hi": floats(top.sigma_hi), "bend": floats(chart.bend_norms()),
                 "middle": floats(top.middle), "radius": floats(top.radius)},
        "world": {"text": world.text(), "rho": float(world.rho), "k": int(world.k)},
        # A smooth chart's polynomials for the search for the face below a far point (a regular face's own, an
        # irregular one's fitted to its points), order x order x 3 a face
        "search": None if chart.flat_cells else {"order": int(chart.order), "patches": floats(chart._search_patches())},
        "corner_edges": floats(ss.corner_edges(top)),
        "faces": rule_faces(faces) if substitution_map else {"sigma": floats(faces.sigma),
                                                              "sigma_hi": floats(faces.sigma_hi)},
        # A rule's map: the rule by its name and the motif's settings (the host makes the bars); a cells map: the
        # rule's tables and the motif's bars
        "rule": {"name": rule.name} if substitution_map else {
            "kinds": ints(rule.kinds), "orient": floats(rule.orient), "middles": floats(rule.middles),
            "radii": floats(rule.radii)},
        "motif": {"style": str(ss.setting(obj, "style")), "half_width": float(ss.setting(obj, "half_width")),
                  "outline": float(ss.setting(obj, "outline"))} if substitution_map else None,
        "bars": None if substitution_map else {"outlined": bars(outlined),
                                               "cores": None if cores is outlined else bars(cores)},
        "pieces": pieces,
        "frames": frames_of(obj, parts, surface, schedule),
        "sky": export_common.sky(obj.matrix_world),
        # Scaling configs in flight: the map's own (applied again when a click selects it) and the scene's default
        "config": export_common.config_json(obj.get("scaling_config")),
        "configs": export_common.configs(obj.matrix_world),
        "colors": {"floor": floats(floor_color), "outline": floats(outline_color), "share": float(share),
                   "palette": [floats(c) for c in palette],
                   "paints": None if paints is None else [None if p is None else [floats(c) for c in p] for p in paints]},
        "settings": {"focal": float(ss.setting(obj, "focal")), "half_width": float(ss.setting(obj, "half_width")),
                     "outline": float(ss.setting(obj, "outline")), "radius": float(ss.setting(obj, "radius")),
                     "min_bar_px": float(ss.setting(obj, "min_bar_px")), "window": float(surface.setting(obj, "window")),
                     "fade": [float(b) for b in fade]},
        "constants": {
            "tunables": [ss.FADE_STEPS, substitution.FADE_STEPS, ss.FADE_HOLD, ss.INK, ss.URGENT_SHARE,
                         schedule.REFRESH, schedule.VIEW_REACH, schedule.URGENCY_TIME, ss.BUILD_SLACK,
                         schedule.OVERBUILT, ss.SPLIT_FOLLOW, ss.WRITE_FACES],
            "fade_grain": float(substitution.FADE_STEPS), "fade_steps": float(ss.FADE_STEPS),
            "cell_reach": int(cells.CELL_REACH), "coarse_coef": int(ss.COARSE_COEF), "box_corner": ss.BOX_CORNER,
            "cover_share": ss.COVER_SHARE,
            "measures": [ss.BAR_FLATNESS, surface.PUSH_SHARE, ss.PUSH_STEP, surface.PUSH_LEAST_HEIGHT,
                         math.sin(surface.PUSH_LEAST_ANGLE), ss.SPLIT_AHEAD],
            "split_ahead": ss.SPLIT_AHEAD, "split_tile": ss.SPLIT_TILE, "split_ratio": tiling.SPLIT_RATIO,
            "stale_height": ss.STALE_HEIGHT, "push_step": float(ss.PUSH_STEP), "fresh": ss.FRESH,
            "recenter_units": surface.RECENTER_UNITS, "recenter_heights": surface.RECENTER_HEIGHTS,
        },
        "camera": None if camera is None else floats(camera),
        "scene": export_common.scene_settings(),
        "rig": export_common.rig(obj.matrix_world),
    }
    with open(out, "w") as f:
        json.dump(data, f)
    kind = f"rule {rule.name}" if substitution_map else "cells"
    print(f"EXPORT {name}: {kind}, {len(top.corners)} faces, world {world.text()}, k {world.k}, "
          f"{os.path.getsize(out)} bytes")


main()
