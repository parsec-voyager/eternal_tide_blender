"""A surface map's design (surface.py): its strapwork or its motif drawn on the floor at every level, each level's in its
own mesh, finer levels on top. Two kinds:
- a substitution rule's (Penrose's rhombs, Darb-i Imam's girih tiles, on a mesh whose faces are labeled as its tiles:
  map_data.py), its tiles split by the rule at every level, each with its strapwork (Hankin lines at 54 degrees by
  default, each bar cut to its own tile, so two tiles' bars never overlap in one plane)
- a square map's motif: the same pieces in every cell of every level (the Inferno's star outlines and gold lines)

Which levels are drawn, where and from what is the engine's (the core's SurfaceMap.tick()). The drawn levels are those
whose bars are between min_bar_px and the fade band's far end wide under the drone, each within min(sight, radius tiles)
of the point below, in its own object, finer levels on top by the push layering (drivers scale each level about the drone
camera by 1 + its push), the floor under them all. What's here is the settings, the levels' objects and their colors: a
level's is the palette's in turn (palette[d mod 4]), the same from every face: rotation-based colors would change across
a fold, since each face has its own frame.

The map's object holds "surface_substitution": its settings (DEFAULTS); the level objects are its children, made as needed
(LEVEL_KEY names the map), with "substitution_pool" so the flight harness treats them as substitution levels (rebuilt
around the drone, not moved).
"""

import time

import numpy as np

from . import background
from . import surface
from . import tiling

PROPERTY = "surface_substitution"
LEVEL_KEY = "surface_substitution_level_of"
POOL = "substitution_pool"

# Settings ("surface_substitution" on the map's object):
# - style, half_width: the strapwork ("hankin54": Hankin lines meeting the tiles' edges at that angle, or another; or
#   "edges", the tiles' own), its bars' half width in tiles
# - radius: a level is drawn within this many of its tiles of the point below (and at most sight: window clip ends)
# - min_bar_px, focal: the finest level drawn has bars this wide under the drone, on a screen focal px per unit of
#   distance
# - fade: [in from, in to] px: the finest levels fade in from under a pixel; none ever fades out
# - outline: the share of a bar's width that's outline_color on each side, 0 for none
# - outline_color: linear RGBA, the floor's if None: diving into an outline comes back to the dark floor
# - palette: the levels' colors in turn (linear RGBA)
# - pieces: a square map's motif, its cells' pieces: [{"uv": a convex polygon's corners in a cell, u0, v0, u1, v1, ...,
#   counterclockwise, "paint": its paint's name}, ...]; half_width is then half its strips' width (cells), for how wide
#   they are on screen
# - paints: each paint's colors, by level in turn ({name: [linear RGBA, ...]}); a paint not named, the palette's
# - strips: the paints of a motif's own outline strips (its pieces are then not outlined again), drawn in the outline
#   color and left out far off as outlines are; outline is then their share of a band's width (for how far)
DEFAULTS = {"style": "hankin54", "half_width": 0.007, "radius": 12.0, "min_bar_px": 0.3, "focal": 1000.0,
            "fade": [0.3, 1.5], "outline": 0.25, "outline_color": None,
            "palette": [[0.03, 0.10, 0.45, 1.0], [0.0, 0.42, 0.40, 1.0], [0.95, 0.55, 0.06, 1.0],
                        [0.80, 0.16, 0.22, 1.0]], "pieces": None, "paints": None, "strips": None}
# Layers drawn on one surface (the levels, finer on top, and the floor under them all) are kept in order by scaling each
# about the camera by this much more than the one over it: a share of their distance along its rays, which across the
# surface is that share of the camera's height over it
PUSH_STEP = 100000.0 / 2 ** 24
# A tick where nothing's built on worker threads (a render, a script): the builds that only better a level drawn
# already wait for the next once those before them have taken this long (s). A level never drawn is built whatever it
# takes.
BUILD_BUDGET = 0.012


def setting(obj, name):
    settings = obj.get(PROPERTY)
    value = settings.get(name) if settings is not None else None
    return DEFAULTS[name] if value is None else value


def pieces_of(obj):
    """A square map's motif's pieces, [] for none"""
    return list(setting(obj, "pieces") or [])


def forget():
    """After loading a file (surface.forget()): another file's levels don't apply"""
    _drawn.clear()
    _colors.clear()


def add_push_drivers(obj):
    """Scale obj about the drone camera by 1 + its "sub_push" (finer levels on top): its location (1 + p) b - p
    (camera - map), b its unpushed place ("sub_bx", "sub_by", "sub_bz", in the map's axes: its empty is neither turned
    nor scaled), and its scale (1 + p) times its unpushed one ("sub_bs"). Made once, by the add-on."""
    if obj.animation_data is not None and obj.animation_data.drivers:
        return
    import sys
    import bpy
    # The flight's camera if one is flying (flight.py's), else the rig's (a build script's first settle)
    flight = sys.modules.get(__package__ + ".flight")
    camera = getattr(flight, "drone_camera", None) or bpy.data.objects.get("Drone_Camera")
    empty = obj.parent
    # Where it stands now: a new map's floor is placed before it's first pushed, and isn't placed again until the map's
    # origin moves
    for key, value in zip(("sub_push", "sub_bx", "sub_by", "sub_bz", "sub_bs"), (0.0, *obj.location, obj.scale[0])):
        if key not in obj:
            obj[key] = float(value)

    def prop(driver, name, key):
        variable = driver.variables.new()
        variable.name = name
        variable.type = 'SINGLE_PROP'
        variable.targets[0].id = obj
        variable.targets[0].data_path = f'["{key}"]'

    for index, axis in enumerate("xyz"):
        driver = obj.driver_add("location", index).driver
        driver.type = 'SCRIPTED'
        prop(driver, "p", "sub_push")
        prop(driver, "b", f"sub_b{axis}")
        for name, target in ((axis, camera), ("o" + axis, empty)):
            variable = driver.variables.new()
            variable.name = name
            variable.type = 'TRANSFORMS'
            variable.targets[0].id = target
            variable.targets[0].transform_type = 'LOC_' + axis.upper()
            variable.targets[0].transform_space = 'WORLD_SPACE'
        driver.expression = f"(1 + p) * b - p * min(1e9, max(-1e9, {axis} - o{axis}))"
        scale = obj.driver_add("scale", index).driver
        scale.type = 'SCRIPTED'
        prop(scale, "p", "sub_push")
        prop(scale, "s", "sub_bs")
        scale.expression = "(1 + p) * s"


def place_pushed(obj, location, scale):
    """Put a pushed object's unpushed place and scale (its drivers do the rest)"""
    changed = False
    for key, value in zip(("sub_bx", "sub_by", "sub_bz", "sub_bs"), (*location, scale)):
        if obj.get(key) != float(value):
            obj[key] = float(value)
            changed = True
    if changed:
        obj["camera_push_scale"] = float(scale)
        obj.update_tag(refresh={'OBJECT'})


# A map's color settings are taken as read for this long (s): a level's colors are asked for each time it's written or
# faded a step, some fifty times a second, and reading the settings each time (Blender's properties, the palette's
# colors one by one) was more than the rest of it; a color changed in the panel shows this much later at most
COLORS_READ = 0.5
_colors = {}         # map's name -> (when read, floor color, outline color, outline share, palette, paints)


def colors_of(obj):
    """The map's color settings as last read (COLORS_READ): (floor color, outline color, outline share, palette (n, 4),
    paints: [each paint's colors, or None for the palette's], one a motif paint)"""
    now = time.perf_counter()
    found = _colors.get(obj.name)
    if found is None or now - found[0] > COLORS_READ:
        floor_color = np.array(list(surface.setting(obj, "floor_color")), dtype=float)
        outline = setting(obj, "outline_color")
        outline = np.array(list(outline), dtype=float) if outline is not None else floor_color
        palette = np.array([list(c) for c in setting(obj, "palette")], dtype=float)
        paints = setting(obj, "paints")
        by_paint = None
        if paints:
            # (numbered as the engine numbers them, in the order the pieces first have them)
            by_paint = [None if paints.get(name) is None else np.array([list(c) for c in paints.get(name)], dtype=float)
                        for name in dict.fromkeys(piece["paint"] for piece in pieces_of(obj))]
        found = _colors[obj.name] = (now, floor_color, outline, 2.0 * float(setting(obj, "outline")), palette,
                                     by_paint)
    return found[1:]


def level_color(obj, d, shown):
    floor_color, _outline, _share, palette, _paints = colors_of(obj)
    return floor_color + (palette[d % len(palette)] - floor_color) * shown


def paint_colors(obj, d, shown):
    """Level d's color for each of the map's motif's paints (the "paints" setting by name, the palette's otherwise),
    faded in by shown"""
    floor_color, _outline, _share, palette, paints = colors_of(obj)
    if not paints:
        return [level_color(obj, d, shown)]
    return [level_color(obj, d, shown) if colors is None else floor_color + (colors[d % len(colors)] - floor_color) * shown
            for colors in paints]


# ----- the levels drawn, by the engine -----

class Drawn:
    """What's drawn of a map: the map as the engine flies it (surface.flown_of(): its floor and levels, what was built
    where and what's to build next), and the objects that hold it"""

    def __init__(self, obj, flown):
        self.flown = flown
        self.levels = {}             # d -> (its object or None (nothing of it in sight), how much of its colors it shows)
        self.floor = None            # the floor's place as written: (its middle, its scale)
        self.colors = face_colors(obj)
        self.tint = None             # the floor's tint as written (None: its own colors)
        self.swept = False           # whether the map's level objects not in use have been emptied (settle())


_drawn = {}          # map object name -> Drawn


def drawn_of(obj):
    """The map's Drawn, started over when the map is made again"""
    flown = surface.flown_of(obj)
    found = _drawn.get(obj.name)
    if found is None or found.flown is not flown:
        found = _drawn[obj.name] = Drawn(obj, flown)
    return found


def face_colors(obj):
    """The colors of the map's own surface (linear RGBA, float32, its mesh's faces' in a row): the mesh's "Col"
    attribute (a face's corners' mean, where it's by corner), else the floor_color setting"""
    mesh = surface.source_mesh(obj)
    count = len(mesh.polygons)
    attribute = mesh.attributes.get("Col")
    if attribute is None or attribute.data_type not in ('FLOAT_COLOR', 'BYTE_COLOR') \
            or attribute.domain not in ('FACE', 'CORNER'):
        return np.tile(np.array(list(surface.setting(obj, "floor_color")), dtype=np.float32), count)
    values = np.empty(len(attribute.data) * 4, dtype=np.float32)
    attribute.data.foreach_get("color", values)
    if attribute.domain == 'CORNER':
        starts, sides = np.empty(count, dtype=np.int32), np.empty(count, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", starts)
        mesh.polygons.foreach_get("loop_total", sides)
        values = (np.add.reduceat(values.reshape(-1, 4), starts, axis=0) / sides[:, None]).astype(np.float32).ravel()
    return values


def settle(obj, camera, clip_end, start):
    """The map's floor and its levels at the end of a tick (surface.settle()): the engine's decisions (the core's
    SurfaceMap.tick(): what's drawn for the drone's place now, built on its worker threads, or here at a flight's
    start with nothing drawn yet) carried out in the map's objects. Nothing fades out: from the finest (bars
    min_bar_px wide under the drone, fading in from there) every level is drawn, the plain ones within radius of
    their tiles, the coarse ones out to the sight, up to the first whose bar holds the whole view; past the giant ones'
    threshold, the floor takes the color of the bar the drone is in, if any."""
    drawn = drawn_of(obj)
    levels = surface.draws_levels(obj)
    look = None
    if levels:
        # (only the fade in: older maps hold an [in, in, out, out] band, and nothing fades out now)
        look = (*(float(setting(obj, name)) for name in ("focal", "half_width", "outline", "radius", "min_bar_px")),
                [float(px) for px in (setting(obj, "fade") or [])[:2]])
    mesh, place, answer = drawn.flown.tick(
        obj[surface.STATE], camera, clip_end, float(surface.setting(obj, "window")),
        float(surface.setting(obj, "floor_cells")), look, time.perf_counter(), start, background.enabled, BUILD_BUDGET)
    floor = surface.floor_object(obj)
    if levels:
        add_push_drivers(floor)
    if mesh is not None:
        tiling.write_laid(floor, mesh, drawn.flown.colors(None, drawn.colors))
        drawn.tint = None
    if place != drawn.floor:
        drawn.floor = place
        if levels:
            place_pushed(floor, *place)
        else:
            from mathutils import Matrix, Vector
            floor.matrix_basis = Matrix.Translation(Vector(place[0])) @ Matrix.Scale(place[1], 4)
    if answer is not None:
        draw_levels(obj, drawn, floor, *answer)


def draw_levels(obj, drawn, floor, written, recolored, freed, places, tint, pushed):
    """A tick's changes to the levels (the core's SurfaceMap.tick()) carried out: the meshes written, the fade steps, the
    levels let go, each one's place now, the tint, and the levels pushed apart (finer on top, the floor a step under
    them all)"""
    flown = drawn.flown
    for d in freed:
        drawn.levels.pop(d, None)
    for d, shown, mesh in written:
        level_obj = drawn.levels.get(d, (None,))[0]
        if mesh is None:
            if level_obj is not None:
                tiling.write_laid(level_obj, None, None)
            level_obj = None
        else:
            if level_obj is None:
                level_obj = level_object(obj, drawn)
            tiling.write_laid(level_obj, mesh, flown.colors(d, level_table(obj, d, shown)))
        drawn.levels[d] = (level_obj, shown)
    for d, shown in recolored:
        level_obj = drawn.levels[d][0]
        if level_obj is not None:
            tiling.write_colors(level_obj, flown.colors(d, level_table(obj, d, shown)))
        drawn.levels[d] = (level_obj, shown)
    # Any of the map's level objects not in use emptied (after a file loads, the levels it was saved with, which nothing
    # here knows of). Only once a level's let go, or for a map just read: a level object only stops being used then, and
    # a map's children are found by going through every object in the file
    if freed or not drawn.swept:
        used = {level_obj.name for level_obj, _shown in drawn.levels.values() if level_obj is not None}
        for child in obj.children:
            if child.get(LEVEL_KEY) == obj.name and child.name not in used and len(child.data.polygons):
                tiling.write_laid(child, None, None)
        drawn.swept = True
    for d, middle, scale in places:
        level_obj = drawn.levels.get(d, (None,))[0]
        if level_obj is not None:
            place_pushed(level_obj, middle, scale)
    tint_floor(obj, drawn, floor, tint)
    push = 0.0
    for level_obj in [drawn.levels.get(d, (None,))[0] for d in pushed] + [floor]:
        if level_obj is not None and abs(level_obj.get("sub_push", -1.0) - push) > 1e-12:
            level_obj["sub_push"] = push
            level_obj.update_tag(refresh={'OBJECT'})
        push += PUSH_STEP


def level_table(obj, d, shown):
    """Level d's colors by its bars' codes (SurfaceMap.colors()), showing shown of them: each of its motif's paints', as
    a bar's core, an outline strip, and a far bar drawn whole in the two's mean color as it shows them (each strip
    outline of the width), all faded in alike"""
    floor_color, outline, share, _palette, _paints = colors_of(obj)
    edge = floor_color + (outline - floor_color) * shown
    table = []
    for color in paint_colors(obj, d, shown):
        table += [color, edge, color + (edge - color) * share]
    return np.array(table, dtype=np.float32).ravel()


def tint_floor(obj, drawn, floor, tint):
    """The floor all one color, a giant level's bar the drone is in (tint: the level, whether it's an outline strip of
    it, its paint), or its own colors again (None)"""
    color = None
    if tint is not None:
        d, strip, paint = tint
        color = colors_of(obj)[1] if strip else paint_colors(obj, d, 1.0)[paint]
        color = tuple(np.round(color, 6))
    if color == drawn.tint:
        return
    table = drawn.colors
    if color is not None:
        table = np.tile(np.asarray(color, dtype=np.float32), len(table) // 4)
    tiling.write_colors(floor, drawn.flown.colors(None, table))
    drawn.tint = color


def level_object(obj, drawn):
    """An object for a level: one of the map's free ones, or a new one (parts.map_child())"""
    used = {level_obj.name for level_obj, _shown in drawn.levels.values() if level_obj is not None}
    for child in obj.children:
        if child.get(LEVEL_KEY) == obj.name and child.name not in used:
            return child
    from . import parts
    level_obj = parts.map_child(obj, f"{obj.name}.substitution", LEVEL_KEY)
    level_obj[POOL] = True
    level_obj.data.materials.append(parts.parts_material())
    parts.no_shadow(level_obj)
    add_push_drivers(level_obj)
    return level_obj
