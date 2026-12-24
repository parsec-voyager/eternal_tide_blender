"""Endless surface maps: any mesh of quads and triangles, its faces the biggest tiles of a lattice, each splitting k x k
at every level (a quad into k^2 quads, a triangle into k^2 triangles; k the map's factor, 2 by default), that the drone
can dive into anywhere forever and climb back out of to see the whole object (quads and triangles, corners where any
number of faces meet, any factor, the Inferno's 3 x 3 too; see ~/blender_tests/surface). A mesh with a face of more
sides has a quad at each corner of every face for its biggest tiles, cut by the engine. Or, by a substitution rule
(SUBSTITUTION_RULES), a labeled mesh whose faces are a tiling's tiles, splitting by the rule forever (map_data.py).

Everything a map needs worked out is the engine's (the core's SurfaceMap, in Rust: eternal_return_surface), made once from
the mesh and the map's settings (flown_of(), map_data.surface_map()): the point of the surface below the drone, the
worlds it loops and recenters into, and what's drawn for where it is. Here is what's Blender's: the map's object, its
settings and state, what the flight asks, turned from the world's axes to the map's and back, and the floor's object.

The faces are flat tiles, folded at the mesh's edges (the "bilinear" chart: a quad that isn't flat is its bilinear patch,
curved), or tiles of the mesh's smooth surface (a subdivision surface's limit: Catmull-Clark's, Loop's, or Stam and
Loop's for a mesh of quads and triangles). Either way a face's side splits into k at every level, so a level's points on
an edge are the same from both of its faces (a quad's and a triangle's alike), and the lattice runs on across it. A
corner where any number of faces meet (3 at a cube's, 5 at an icosahedron's, 24 at a UV sphere's pole) is a vertex of
every level, with a neighbor along each of its edges, and only a level's corners are other than 4 (or 6) around.

A map's world is kept in two parts, like a sphere map's: n, the depth (a level-n cell is a unit), and the anchor, a
point of the level-n lattice, whole numbers that grow without limit, both in the world's text (STATE); and everything
else in map units around the anchor's point, the map's origin, in floats that stay within the view. Map units are the
mesh's own times rho k^n.
- A dive loop by k^j: n grows by j and the anchor's whole numbers k^j times, a change of units about the map's origin, so
  the view doesn't change at all.
- A climb loop first moves the anchor to the nearest point of the k^j times coarser lattice, then n shrinks by j. At
  n = 0 the mesh's faces are the units: climb loops stop there, and the drone grows freely to see the whole object
  (at_top()).
- The anchor follows the point below the drone (recenter_move()), so the drone stays near the map's origin.
A point a thousand loops deep is placed from the anchor as exactly as one at the top, and rounded once.

What's drawn:
- the surface near the drone, the floor: the cells in the window ("window" times the drone camera's clip end), built
  again when the view reaches past it; loops and recenters only move and scale its object. Its faces have the mesh's
  colors (its face "Col" attribute) and the map's material.
- the design of every level over it (surface_substitution.py)
- the 3D parts, pillars and arches at every level (parts.py, the map's "parts" property).
The mesh itself, the map's source, isn't drawn: it's k^n times too big for float32 once the drone has dived.

The map's object (an empty at the map's origin, its axes the mesh's, scaled uniformly) holds:
- "surface": its settings (see DEFAULTS), written by the map's build script
- "surface_source": the mesh's object (its mesh, untransformed, is the surface)
- "surface_state": its world's text, "n kind id i j": n and the anchor in hex, a corner of the mesh (kind 0: its vertex),
  a point inside an edge (1: the edge, i along it) or inside a face (2: the face, i and j)
"""

import json
import math
import random
from fractions import Fraction

import numpy as np

# The engine in Rust (the eternal_return_core wheel's, which the add-on ships)
from eternal_return_core import _native

from . import loops
from . import parts
from . import sphere

PROPERTY = "surface"
STATE = "surface_state"
SOURCE = "surface_source"
FLOOR_KEY = "surface_floor_of"       # on the floor object: its map's object's name

# The "surface" property's keys:
# - rho: map units per unit of the mesh at n = 0 (the mesh's own size, times rho, is the object's at the top)
# - window: how far the floor is built, in drone camera clip ends
# - floor_cells: the floor's cells are about the window over this, across (more: more, smaller cells)
# - floor_color: linear RGBA for faces without a "Col" of the mesh's own
# - rule: "square" (quads and triangles split factor x factor) or a substitution rule (SUBSTITUTION_RULES: a labeled
#   mesh, the rule's strapwork drawn on the floor at every level by surface_substitution.py, whose mesh lattice splits
#   2 x 2)
# - factor: how many ways a level's cell's sides split at the next, a whole number from 2 (the map loops by its powers)
# - endless: an endless plane's ({"seed": a whole number}), None for a map with a top: see retop()
# - chart: the shape the lattice stands on: "bilinear" (each face its corners' bilinear patch) or "catmull_clark" (an
#   all-quad mesh's smooth Catmull-Clark limit surface), "loop" (an all-triangle mesh's Loop limit surface) or
#   "stam_loop" (a mesh of quads and triangles, Stam and Loop's); a mesh with a face of more sides has Catmull-Clark's
#   by any of the three
# The rules the engine has built in
SUBSTITUTION_RULES = ("penrose", "darb_imam")
DEFAULTS = {"rho": 1.0, "window": 1.25, "floor_cells": 4.0, "floor_color": [0.04, 0.03, 0.10, 1.0], "rule": "square",
            "factor": 2, "endless": None, "chart": "bilinear"}

map_point = sphere.map_point
world_vector = sphere.world_vector


def setting(obj, name):
    settings = obj.get(PROPERTY)
    value = settings.get(name) if settings is not None else None
    return DEFAULTS[name] if value is None else value


def factor(obj):
    """The map's factor: a level's cells' sides split this many ways at the next (a substitution map's mesh lattice, 2)"""
    return 2 if is_substitution(obj) else int(setting(obj, "factor"))


def draws_levels(obj):
    """Whether surface_substitution.py draws the map's levels over its floor: a substitution rule's strapwork, or a
    square map's motif (its settings under the same "surface_substitution" property)"""
    return is_substitution(obj) or obj.get("surface_substitution") is not None


def is_substitution(obj):
    """Whether the map's floor is a substitution tiling's, not a lattice's"""
    return setting(obj, "rule") in SUBSTITUTION_RULES


def source_mesh(obj):
    """The mesh the map is of"""
    source = obj.get(SOURCE)
    if source is None or getattr(source, "type", None) != 'MESH':
        raise ValueError(f"surface: {obj.name} has no source mesh")
    return source.data


# ----- the map's object -----

def is_surface(obj):
    return (obj is not None and hasattr(obj, "get") and obj.get(STATE) is not None and obj.get(PROPERTY) is not None
            and obj.get(SOURCE) is not None)


def surface_objects(scene):
    return [obj for obj in scene.objects if is_surface(obj)]


_flown = {}          # map object name -> (what of it it was made from, the core's SurfaceMap)


def flown_of(obj):
    """The map as the engine flies it (the core's SurfaceMap), made the first time and when its mesh (another, or one
    with other counts: an edited mesh is read again after a file loads, forget()), its lattice or its design changes.
    ValueError for a map that can't be flown."""
    mesh = source_mesh(obj)
    settings, design = obj.get(PROPERTY), obj.get("surface_substitution")
    key = (mesh.name, len(mesh.vertices), len(mesh.polygons),
           *(settings.get(name) for name in ("chart", "factor", "rho", "rule")),
           *((design.get(name) for name in ("style", "half_width", "outline")) if design is not None else ()),
           obj.get(parts.PROPERTY) is not None)
    kept = _flown.get(obj.name)
    if kept is None or kept[0] != key:
        from . import map_data
        try:
            kept = _flown[obj.name] = (key, _native.SurfaceMap(json.dumps(map_data.surface_map(obj))))
        except ValueError as error:
            raise ValueError(f"{obj.name}: {error}") from None
    return kept[1]


def building():
    """Whether any build of a surface map's is still waiting or being worked on"""
    return any(sum(flown.counts()[2:]) for _key, flown in _flown.values())


def depth(text):
    """A world's n (its text's first number)"""
    return int(text.split(None, 1)[0])


def top_state(vertex):
    """The state of a map just made: the mesh at its own size (n = 0), anchored at one of its vertices"""
    return f"0 0 {vertex:x} 0 0"


# ----- what the flight asks (ER_OT_Fly) -----

def surface_vector(obj, camera_world):
    """From a camera (world space) to the nearest point of the surface (world space): what auto scale measures to, with
    or without its Mesh setting (the map's origin moves with the anchor, and the mesh is k^n times its size), and the
    way down for tidal lock and the horizon"""
    return world_vector(obj, flown_of(obj).way_down(obj[STATE], map_point(obj, camera_world)))


def center_vector(obj, camera_world):
    """From a camera (world space) to the mesh's origin (world space), a torus's or a planet's center: what zoom and
    orbit scale and turn the drone about, as they do about an ordinary object's origin, since the map's object's origin
    is the anchor's point, which follows the drone. inf past a float's range."""
    way = flown_of(obj).way_to_center(obj[STATE], map_point(obj, camera_world))
    with np.errstate(over="ignore", invalid="ignore"):
        return world_vector(obj, way)


def crossing(obj, start_world, end_world):
    """If a move from start to end (world space) crosses the surface, the heights of its ends over it (world units,
    signed), else None (see ER_OT_Fly.stop_at_surface())"""
    heights = flown_of(obj).crossing(obj[STATE], map_point(obj, start_world), map_point(obj, end_world))
    if heights is None:
        return None
    scale = float(np.linalg.norm(world_vector(obj, (1.0, 0.0, 0.0))))
    return heights[0] * scale, heights[1] * scale


def loop(obj, scale, camera_world):
    """A loop by scale (a power of the map's factor, see loop_factor()) about the map's origin: a dive, or after the
    anchor moves to the coarser lattice under the camera, a climb (an endless plane's re-topped first if that would
    leave it too few levels above the drone, see retop()). Returns the move of the map's origin the climb made first
    (world units, before the loop: the drone moves by minus it), or None."""
    k, text = factor(obj), obj[STATE]
    # (a power of 2's log to base 2 is exact)
    j = round(math.log2(scale) / math.log2(k))
    move = None
    if j > 0:
        text = flown_of(obj).dived(text, j)
    elif j < 0:
        if is_endless(obj) and depth(text) + j < TOP_ROOM:
            text = retop(obj, RETOP_LEVELS)
        text, step = flown_of(obj).climbed(text, -j, map_point(obj, camera_world))
        move = world_vector(obj, step)
    obj[STATE] = text
    return move


def loop_factor(obj, scale):
    """The loop the map makes for a loop by scale: the nearest power of its factor, a climb no higher than the mesh's
    own size (n = 0), 1.0 if there's no climbing left; an endless plane's, any (it's re-topped as it climbs)"""
    k = factor(obj)
    most = math.inf if is_endless(obj) else depth(obj[STATE])
    return float(k) ** loops.limited_power(scale, most, log_base=math.log(k))


def at_top(obj):
    """Whether the map is at the mesh's own size, n = 0, with nothing coarser to climb into (never, for an endless
    plane)"""
    return not is_endless(obj) and depth(obj[STATE]) == 0


def recenter_move(obj, camera_world):
    """Move the anchor under the drone camera if it has moved off it (further than a few units, or a few of its heights
    over the surface): the move of the map's origin in world units (the drone moves by minus it), or None"""
    found = flown_of(obj).recentered(obj[STATE], map_point(obj, camera_world))
    if found is None:
        return None
    obj[STATE], move = found
    return world_vector(obj, move)


# ----- an endless plane: no top -----

# An endless plane (the "endless" setting) is a map whose mesh is one face, square or triangle, the plane's top cell: whatever's
# biggest so far. It's kept at least TOP_ROOM levels over the drone's (n, the depth of the units), and when a climb would
# leave it fewer, it's re-topped: RETOP_LEVELS levels are made up above it (retop()). Re-topping forgets every build,
# a pop, so the top is made up so far above (some 500 climbing loops) that a flight never gets there: the exact
# arithmetic is as good a thousand levels down as at the top.
TOP_ROOM = 60
RETOP_LEVELS = 1000


def is_endless(obj):
    return bool(setting(obj, "endless"))


def retop(obj, levels, clear=None):
    """Make up levels levels above an endless plane's top: each time, the face (the top cell) becomes one of the k x k
    cells of a cell k times its size, a digit along each side, so the world goes a level deeper (n + 1) and the anchor's
    whole numbers shift by where the old top is in the new: the same place, the same units, nothing on screen moves
    (endless.py's digit stack, as the surface's anchor). A triangle top becomes one of the new one's upright triangles
    where one keeps the anchor's point in from its sides, else one turned half round (which turns the lattice under it:
    the same triangles, but its up cells are the new top's down ones, colored so; a top made up at a corner of the old
    one is never in from the sides at k = 2 in an upright one, and every level after kept the anchor at a corner, the
    climb a column of corner posts). The digits are random (seeded by the setting and the depth, so a map makes up the
    same ones every time) among those that keep the anchor's point at least 1/(2k) of the new top's side
    in from its sides (a square's has one: the one nearest its middle; a triangle's is the one nearest its middle too,
    turned or not), and of those, the ones where it's clear of the motif's pieces at that level
    (clear(x, y): the point's place in the new top's cell; none clear, any), so a made-up level never puts its lines or
    frames under the drone, and climbing never comes back to the top's edge.

    Every level is relabeled (level d of the old top is d + 1 of the new), so whatever's built for the map is
    forgotten and built again: one hitch every RETOP_LEVELS - TOP_ROOM levels of climbing. Returns the world's text."""
    settings = setting(obj, "endless")
    seed = int(settings.get("seed", 0)) if hasattr(settings, "get") else 0
    flown, text = flown_of(obj), obj[STATE]
    sides = len(source_mesh(obj).polygons[0].vertices)
    if clear is None and draws_levels(obj):
        # (The top cell's kind: a square, or a triangle face's upright half of one)
        cell = 0 if sides == 4 else 1
        clear = lambda x, y: flown.clear(cell, x, y)
    k, n = factor(obj), depth(text)
    N = k ** n
    _face, I, J = flown.anchor(text)
    # (A triangle's upright cells halve two of its point's three barycentric coordinates each level: 1/(2k) is seldom
    # there to be had, so 1/(4k), which leaves a choice)
    least = Fraction(1, 2 * k) if sides == 4 else Fraction(1, 4 * k)
    for _ in range(levels):
        rng = random.Random(f"{seed}:{n}")
        x, y = Fraction(I, N), Fraction(J, N)
        # (room: the point's distances from the new top's sides, least first; the anchor's new whole numbers; its
        # place in the new top; whether the old top is turned half round)
        candidates = []
        for dx in range(k):
            for dy in range(k):
                if sides == 4:
                    u, v = (dx + x) / k, (dy + y) / k
                    candidates.append((sorted((u, 1 - u, v, 1 - v)), dx * N + I, dy * N + J, u, v, False))
                    continue
                if dx + dy <= k - 1:
                    u, v = (dx + x) / k, (dy + y) / k
                    candidates.append((sorted((u, v, 1 - u - v)), dx * N + I, dy * N + J, u, v, False))
                if dx + dy <= k - 2:
                    # A triangle turned half round, its corner 0 at the far corner of square (dx, dy)
                    u, v = (dx + 1 - x) / k, (dy + 1 - y) / k
                    candidates.append((sorted((u, v, 1 - u - v)), (dx + 1) * N - I, (dy + 1) * N - J, u, v, True))
        roomy = [o for o in candidates if o[0][0] >= least]
        # (None in from the sides, the one furthest in by its next nearest side too: from a corner every one is on a
        # side, and the corner, chosen first, stayed one)
        options = [o for o in roomy if not o[5]] or roomy or [max(candidates, key=lambda o: o[0])]
        if sides == 3:
            # A triangle's, as a square's: the one nearest the new top's middle, turned or not. Each level it's the
            # old top turned half round in the new one's middle, and the anchor's point goes to the middle of its
            # triangle at every level (a third of the way in from each side, as far from every beam and post as a
            # point gets). Among the upright ones the point settled a fifth in from a side at every level, and the
            # drone, a few of its sizes from it, started inside a coarse level's beam (the plane of triangles, 10
            # December 2026: its start's view three flat colors).
            options = [max(candidates, key=lambda o: o[0])]
        clear_ones = [o for o in options if clear is None or clear(float(o[3]), float(o[4]))]
        _room, I, J, _u, _v, _turned = rng.choice(clear_ones or options)
        N *= k
        n += 1
    obj[STATE] = f"{n} 2 0 {I:x} {J:x}"
    forget()
    parts.forget()
    return obj[STATE]


# ----- what's drawn -----

def drone_clip_end():
    return sphere.drone_clip_end()


def floor_object(obj):
    """The map's floor's object, made the first time: a plain mesh, a child of the map's object (parts.map_child()).
    Kept once found (asked five times a tick, and a map's children are found by going through every object in the
    file), while it's still there and still the map's floor."""
    found = _floor_objects.get(obj.name)
    try:
        if found is not None and found.parent == obj and found.get(FLOOR_KEY) == obj.name:
            return found
    except ReferenceError:
        pass
    found = next((o for o in obj.children if o.get(FLOOR_KEY) == obj.name), None)
    if found is None:
        found = parts.map_child(obj, f"{obj.name}.floor", FLOOR_KEY)
        found.data.materials.append(parts.parts_material())
    # Built again as the drone flies, like the parts: no shadow (parts.no_shadow())
    parts.no_shadow(found)
    _floor_objects[obj.name] = found
    return found


_floor_objects = {}   # map object name -> its floor's object (floor_object())


def settle(obj, camera_world, start=True):
    """At the end of a tick (start False) and when a flight starts or a map is made (start): the floor and the levels'
    design where the camera ended up. Those with nothing drawn are built here and now at a start (the first picture
    whole), and on the engine's worker threads in flight (surface_substitution.settle())"""
    if not is_surface(obj):
        return
    clip_end = drone_clip_end() / float(np.linalg.norm(world_vector(obj, (1.0, 0.0, 0.0))))
    if clip_end <= 0.0:
        return
    from . import surface_substitution
    surface_substitution.settle(obj, map_point(obj, camera_world), clip_end, start)


def forget(_dummy=None):
    """After loading a file: another file's maps don't apply"""
    from . import surface_substitution
    _flown.clear()
    _floor_objects.clear()
    surface_substitution.forget()


def register():
    import bpy
    handler = bpy.app.handlers.persistent(forget)
    if not any(getattr(h, "__name__", "") == "forget" and getattr(h, "__module__", "") == __name__
               for h in bpy.app.handlers.load_post):
        bpy.app.handlers.load_post.append(handler)


def unregister():
    import bpy
    for h in list(bpy.app.handlers.load_post):
        if getattr(h, "__name__", "") == "forget" and getattr(h, "__module__", "") == __name__:
            bpy.app.handlers.load_post.remove(h)
