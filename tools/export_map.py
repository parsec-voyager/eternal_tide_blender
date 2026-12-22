"""A surface map exported for the Rust engine's own host (Godot): one JSON file with what the engine's floor needs
and never changes while flying (the add-on's map_data.py, with all the engine works out of it written out), and what the
host draws and flies it with: the colors, the sky, the
scaling configs, and where the drone's camera starts (map units).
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
    map_data = importlib.import_module(PACKAGE + ".map_data")
    if name is None:
        if not surfaces:
            raise SystemExit("EXPORT: no surface map or endless fractal in this file (export_scene.py takes a scene of "
                             "plain objects, export_earth.py an Earth map)")
        name = min(surfaces, key=surface.is_substitution).name
    obj = bpy.data.objects[name]
    try:
        given = json.loads(map_data.whole(obj))
    except ValueError as error:
        # (a rhomb rule, Penrose's, on a triangle or mixed mesh, say: it's drawn on quads only)
        raise SystemExit(f"{name}: the engine has no such map: {error}")
    floor_color, outline_color, share, palette, paints = ss.colors_of(obj)
    camera_obj = export_common.start_camera()
    camera = surface.map_point(obj, camera_obj.matrix_world.translation) if camera_obj is not None else None
    # The map selected (it's what's flown): its scaling config applied first, as the add-on does on a click
    export_common.apply_scaling_config(obj)
    data = {
        **given,
        "name": name,
        "sky": export_common.sky(obj.matrix_world),
        # Scaling configs in flight: the map's own (applied again when a click selects it) and the scene's default
        "config": export_common.config_json(obj.get("scaling_config")),
        "configs": export_common.configs(obj.matrix_world),
        "colors": {"floor": floats(floor_color), "outline": floats(outline_color), "share": float(share),
                   "palette": [floats(c) for c in palette],
                   "paints": None if paints is None else [None if p is None else [floats(c) for c in p] for p in paints]},
        "camera": None if camera is None else floats(camera),
        "scene": export_common.scene_settings(),
        "rig": export_common.rig(obj.matrix_world),
    }
    with open(out, "w") as f:
        json.dump(data, f)
    kind = f"rule {given['rule']['name']}" if given["format"] == 2 else "cells"
    world = given["world"]
    print(f"EXPORT {name}: {kind}, {len(given['mesh']['corners'])} faces, world {world['text']}, k {world['k']}, "
          f"{os.path.getsize(out)} bytes")


main()
