"""Endless 3D parts on a sphere map's lattice, or a surface map's: pieces on its vertices and along its edges, like
pillars and the arches between them, at every level, from the globe (or the whole mesh) down forever, standing on the
surface: a sphere map's (see ~/blender_tests/sphere/parts), any mesh's (surface.py, see ~/blender_tests/surface), where
a vertex piece may stand among 3 to 24 edge pieces, and a substitution rule's tiles' corners and edges
(surface_substitution.py).

Each piece is one solid, placed by a frame worked out exactly from the lattice points it stands on:
- a vertex piece: on the vertex, standing straight up the surface's normal there, its size the mean distance to the
  vertex's neighbors
- an edge piece: from the edge's first vertex to its second, its size the edge's length, and up its ends' normals: at the
  height it meets the vertex pieces, each end is on its vertex piece's axis. Where the floor bends between its ends (a
  smooth surface, floor_bends()), in two straight halves, each a mesh of its own (halves())
A piece's flat base is on the tangent plane at its vertex, and a sphere curves away under it, so pieces standing on one
reach a little below it (the map's "low").

Which levels are drawn, how far, and what's built where and when is the engine's (settle(): the core's frames, frames.rs
in the engine's repo, where the rules and their reasons are). The levels are drawn two ways, by their cells' size next
to the drone's height, and this module holds the objects of both:
- the drone's own levels and those a little bigger are instanced: each is one of the map's level objects (pool(),
  children of the map's object), its pieces as points, which a geometry nodes modifier instances the pieces' meshes on
  (references(), node_group()). Loops and recenters change only the objects' transforms.
- the bigger ones, every one up to the globe however deep a dive goes, are the giant levels: only their pieces within
  reach of the camera, in one mesh a level, each face cut to the window. Instances can't do this: a piece's place, turn
  and size are float32, which near the drone is a share of the piece's size off, and a giant pillar's wall by the drone
  is a hundred millionth of its size.
Both draw the same solids, so where a level goes from one to the other doesn't show. A piece stays drawn however near
the camera comes, and with the camera inside it, like any mesh: the near plane cuts it open at clip start, and from
inside, its walls are seen from within.

Settings, the map object's "parts" property (written by the map's build script):
- pieces: a list, each {"on": "vertex" or "edge", "polygon": corners in two axes, "axes": those axes ("xy", "xz" or
  "yz"), "low", "high": how far it's extruded along the third, "open": caps left out ("-z" and so on), "colors": a list
  of linear RGBA, one for each level in turn (level mod its length)}, in the piece's own units: a vertex piece's
  around its vertex at (0, 0, 0), z up and x toward a neighbor, a cell across; an edge piece's from its first vertex
  at (0, 0, 0) to its second at (1, 0, 0), z up, an edge long. See tiling.solid_faces().
- first_level: the coarsest level with parts (level 0's cells are the cube's faces, level 3's an eighth of an edge)
- build, margin: a level is built out to "build" of its cells round the drone, and stands until the drone has moved
  "margin" cells from there
- fade: each piece sinks into the surface by how far it is from the drone, standing in full within the first of these
  (cells) and out of sight by the second, so levels come and go by rising and sinking; 0 for none: every piece stands
  in full, and finer levels come in too small to see
- ahead: with no fade, how far a level reaches where the camera looks (cells): built that far all round, once its
  builds are on the worker threads (a flight's first builds, in the tick, reach "build"), and shown that far only in
  view; at most "build" for no further than that
- fine: with no fade, the finest level's cells are this many times smaller than the drone's height
- exact_from: from what size of cells, in drone heights, a level is giant
- window: how far the giant levels' pieces are built, in drone camera clip ends
- count: how many level objects the map may use, at most

Not yet: maps with 3D tiles (the lift: parts stand on the sphere, not the tiles' ground).
"""

import json
import time

import numpy as np

# The engine in Rust (the eternal_return_core wheel's, which the add-on ships)
from eternal_return_core import _native

from . import background
from . import sphere
from . import tiling

PROPERTY = "parts"
LEVEL_KEY = "parts_level"            # on a level object: the level it holds, absent while free
OWNER_KEY = "parts_of"               # on a level object: its map's object's name
EXACT_KEY = "parts_exact_of"         # on the giant levels' object: its map's object's name
NODE_GROUP = "_ER_Parts"
VERSION_KEY = "er_version"
VERSION = 2                          # 2: instanced by a "frame" matrix (was "rotation" and "scale")
MODIFIER = "Parts"
MATERIAL = "_ER_Parts"
KINDS = ("vertex", "edge")
# The pieces' meshes for each level color (references()): the vertex piece, the edge piece, and the edge piece's two
# halves, which a bent one is drawn as (halves())
REFS = 4

DEFAULTS = {"first_level": 3, "build": 11.0, "ahead": 32.0, "margin": 3.0, "fade": [4.0, 8.0], "fine": 32.0,
            "exact_from": 8192.0, "window": 1.25,
            "count": 24}
# How long a tick may spend building levels, seconds; a level not built in time waits for the next tick, and until it's
# built, its pieces aren't there (it's built before it has risen, unless the drone outruns it)
BUILD_BUDGET = 0.004


def is_parts(obj):
    return (obj is not None and hasattr(obj, "get") and obj.get(PROPERTY) is not None
            and (sphere.is_sphere(obj) or _surface().is_surface(obj)))


def _surface():
    # Imported when first needed: surface.py builds on this module
    from . import surface
    return surface


def setting(settings, name):
    value = settings.get(name)
    return DEFAULTS[name] if value is None else value


# ----- the pieces' meshes, and the node group that instances them -----

# What a map whose edge pieces bend with its floor has at the end of its pieces' stamp
BENT = " bent"


def floor_bends(obj):
    """Whether a map's floor bends between its lattice points (a sphere's, a smooth surface's: not a flat-faced
    mesh's), and its edge pieces with it"""
    return sphere.is_sphere(obj) or _surface().setting(obj, "chart") != "bilinear"


def pieces_of(settings):
    """The pieces as the engine takes them (plain values, every key given), of the "parts" property or a dict of it"""
    pieces = json.loads(json.dumps(list(settings["pieces"]), default=_plain))
    return [{"on": p.get("on", "vertex"), "polygon": [[float(u) for u in corner] for corner in p["polygon"]],
             "axes": p.get("axes", "xy"), "low": float(p.get("low", 0.0)), "high": float(p.get("high", 1.0)),
             "open": list(p.get("open", [])),
             "colors": [[float(u) for u in c] for c in p.get("colors", [[0.8, 0.8, 0.8, 1.0]])]} for p in pieces]


def halves(corners, sizes, colors, at=0.5):
    """A piece's faces (each face's own corners in a row, corners a face, a color a face) as its two halves along its
    x, cut at `at`: each face across the cut split there, as the core splits a bent giant piece's (pieces.rs's
    split()), so a bent piece drawn as its two halves and as a giant one are the same faces. As two
    (corners, sizes, colors)."""
    found = [([np.zeros((0, 3))], [], [np.zeros((0, 4))]) for _half in range(2)]
    start = 0
    for size, color in zip(sizes, colors):
        face = corners[start:start + size]
        start += size
        x = face[:, 0]
        if (x < at).any() and (x > at).any():
            parts = ([], [])
            previous = face[-1]
            for corner in face:
                if (corner[0] <= at) != (previous[0] <= at):
                    crossing = previous + (corner - previous) * (at - previous[0]) / (corner[0] - previous[0])
                    crossing[0] = at
                    parts[0].append(crossing)
                    parts[1].append(crossing)
                parts[0 if corner[0] <= at else 1].append(corner)
                previous = corner
        else:
            parts = (face, ()) if (x <= at).all() else ((), face)
        for (half_corners, half_sizes, half_colors), part in zip(found, parts):
            # (a corner on the cut itself is its own crossing: the one corner twice in a row, which Blender can't
            # fill a face that isn't convex with, an arch's cap: it filled the arch's opening instead)
            part = [corner for k, corner in enumerate(part) if not np.array_equal(corner, part[k - 1])]
            if len(part) >= 3:
                half_corners.append(np.asarray(part, dtype=float))
                half_sizes.append(len(part))
                half_colors.append(np.asarray(color, dtype=float)[None])
    return [(np.concatenate(c), np.array(s, dtype=np.int64), np.concatenate(k)) for c, s, k in found]


def references(obj, settings):
    """The collection of the pieces' meshes, an object for each level color's vertex piece, edge piece and edge
    piece's two halves in turn (index: phase * REFS + which), made again when the pieces change: (collection, phases,
    the pieces' stamp)"""
    import bpy
    # The pieces' settings as text, to tell when they change: read again STAMP_EVERY seconds on at the soonest (asked
    # every tick, turning the properties into JSON was 0.7 ms of each: a twentieth of a smooth Penrose map's tick)
    def read():
        """The pieces as they are now (the properties themselves: never kept past the call), how many colors they
        take turns in, and their stamp, kept"""
        pieces = list(settings["pieces"])
        phases = max([len(p.get("colors", [])) for p in pieces] + [1])
        stamp = json.dumps([{k: v for k, v in dict(p).items()} for p in pieces], sort_keys=True, default=_plain)
        # (and whether its edge pieces bend with its floor)
        stamp += BENT if floor_bends(obj) else ""
        _stamps[obj.name] = (time.perf_counter(), phases, stamp)
        return pieces, phases, stamp
    pieces = None
    kept = _stamps.get(obj.name)
    if kept is None or not 0.0 <= time.perf_counter() - kept[0] < STAMP_EVERY:
        pieces, phases, stamp = read()
    else:
        _then, phases, stamp = kept
    name = obj.name + ".parts"
    collection = bpy.data.collections.get(name)
    if collection is not None and collection.get("stamp") == stamp and len(collection.objects) == REFS * phases:
        for ref in collection.objects:
            no_shadow(ref)
        return collection, phases, stamp
    if pieces is None:
        pieces, phases, stamp = read()
    if collection is None:
        collection = bpy.data.collections.new(name)
    for child in list(collection.objects):
        mesh = child.data
        bpy.data.objects.remove(child, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    material = parts_material()
    for phase in range(phases):
        meshes = []
        for kind in KINDS:
            corners, sizes, colors = [np.zeros((0, 3))], [np.zeros(0, dtype=np.int64)], [np.zeros((0, 4))]
            for piece in pieces:
                if piece.get("on", "vertex") != kind:
                    continue
                c, s = tiling.solid_faces([[float(u) for u in corner] for corner in piece["polygon"]],
                                          piece.get("axes", "xy"), float(piece.get("low", 0.0)),
                                          float(piece.get("high", 1.0)), set(piece.get("open", [])))
                corners.append(c)
                sizes.append(s)
                colors.append(np.tile(piece_color(piece, phase), (len(s), 1)))
            meshes.append((np.concatenate(corners), np.concatenate(sizes), np.concatenate(colors)))
        # (the edge piece's halves, for a bent one)
        meshes.extend(halves(*meshes[1]))
        for k, (corners, sizes, colors) in enumerate(meshes):
            # Named so the collection's children come in index order (Collection Info sorts them by name)
            ref_name = f"{obj.name}.parts.ref.{phase * REFS + k:03d}"
            ref = bpy.data.objects.new(ref_name, bpy.data.meshes.new(ref_name))
            collection.objects.link(ref)
            tiling.write_mesh(ref, corners, sizes, colors)
            ref.data.materials.append(material)
            no_shadow(ref)
    collection["stamp"] = stamp
    return collection, phases, stamp


def no_shadow(obj):
    """Keep obj (a piece's reference mesh, whose instances are the parts, or a mesh rebuilt as the drone flies) out of
    Rendered mode's shadow maps. EEVEE draws its sun's shadow maps again wherever a caster's geometry changes, and the
    parts change all the time: each level is built again as the drone moves on, and a draw after one took 1.3 s (an M1
    Air at 2752 x 1582, 1,800 instances; 55 ms casting none). They're still lit, and Solid mode has no shadows."""
    if obj.visible_shadow:
        obj.visible_shadow = False


def piece_color(piece, phase):
    """A piece's linear RGBA at a level of phase phase"""
    colors = list(piece.get("colors", [[0.8, 0.8, 0.8, 1.0]]))
    return [float(v) for v in colors[phase % len(colors)]]


def _plain(value):
    """IDProperty values (lists, groups) as plain JSON"""
    if hasattr(value, "to_list"):
        return value.to_list()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)


_stamps = {}         # map's name -> (when its pieces' settings were last read, their phases, their stamp)
# How long a map's pieces' settings are taken as read (s): a change to them shows that much later at most
STAMP_EVERY = 0.5


def parts_material():
    """The pieces' material: their "Col" colors (which Solid mode shows by attribute), lit, in Rendered mode"""
    import bpy
    material = bpy.data.materials.get(MATERIAL)
    if material is not None:
        return material
    material = bpy.data.materials.new(MATERIAL)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes.get("Principled BSDF")
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = "Col"
    attribute.location = (-300, 300)
    if shader is not None:
        links.new(attribute.outputs["Color"], shader.inputs["Base Color"])
        shader.inputs["Roughness"].default_value = 0.6
    return material


def node_group():
    """The level objects' node group: the pieces' meshes (the collection input's children) instanced on the object's
    points, by their "ref" (which) and "shown" attributes, each moved to its point and taken there by its "frame" (a
    4 x 4 matrix attribute, its linear part: a piece's axes times its size, which for an edge piece needn't be a
    rotation, see edge_frames())"""
    import bpy
    group = bpy.data.node_groups.get(NODE_GROUP)
    if group is not None and group.get(VERSION_KEY) != VERSION:
        bpy.data.node_groups.remove(group)
        group = None
    if group is not None:
        return group
    group = bpy.data.node_groups.new(NODE_GROUP, 'GeometryNodeTree')
    group.is_modifier = True
    group[VERSION_KEY] = VERSION
    interface = group.interface
    interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    interface.new_socket("Pieces", in_out='INPUT', socket_type='NodeSocketCollection').description = \
        "The pieces' meshes, in order: each level color's vertex piece, then its edge piece"
    nodes, links = group.nodes, group.links
    group_input = nodes.new('NodeGroupInput')
    group_output = nodes.new('NodeGroupOutput')
    collection = nodes.new('GeometryNodeCollectionInfo')
    collection.transform_space = 'ORIGINAL'
    collection.inputs["Separate Children"].default_value = True
    collection.inputs["Reset Children"].default_value = True
    links.new(group_input.outputs["Pieces"], collection.inputs["Collection"])

    def attribute(name, data_type):
        node = nodes.new('GeometryNodeInputNamedAttribute')
        node.data_type = data_type
        node.inputs["Name"].default_value = name
        return node.outputs["Attribute"]

    instance = nodes.new('GeometryNodeInstanceOnPoints')
    links.new(group_input.outputs["Geometry"], instance.inputs["Points"])
    links.new(attribute("shown", 'BOOLEAN'), instance.inputs["Selection"])
    links.new(collection.outputs["Instances"], instance.inputs["Instance"])
    instance.inputs["Pick Instance"].default_value = True
    links.new(attribute("ref", 'INT'), instance.inputs["Instance Index"])
    # Each instance's transform: to its point (the instance's position, which fade() sinks), then its frame
    position = nodes.new('GeometryNodeInputPosition')
    to_point = nodes.new('FunctionNodeCombineTransform')
    links.new(position.outputs["Position"], to_point.inputs["Translation"])
    multiply = nodes.new('FunctionNodeMatrixMultiply')
    links.new(to_point.outputs["Transform"], multiply.inputs[0])
    links.new(attribute("frame", 'FLOAT4X4'), multiply.inputs[1])
    transform = nodes.new('GeometryNodeSetInstanceTransform')
    links.new(instance.outputs["Instances"], transform.inputs["Instances"])
    links.new(multiply.outputs["Matrix"], transform.inputs["Transform"])
    links.new(transform.outputs["Instances"], group_output.inputs["Geometry"])
    for x, node in enumerate((group_input, collection, instance, transform, group_output)):
        node.location = (x * 250, 0)
    for x, node in enumerate((position, to_point, multiply)):
        node.location = (500 + x * 200, -250)
    return group


# ----- the level objects -----

def map_child(obj, name, key):
    """A new mesh object of the map's (a level's, the floor's): a child of the map's object, in its collections,
    marked as the map's (key), and clicking it selects the map (scaling_target)"""
    import bpy
    child = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    for c in obj.users_collection:
        c.objects.link(child)
    child.parent = obj
    child[key] = obj.name
    child["scaling_target"] = obj
    return child


def pool(obj):
    """The map's level objects, made the first time: children of the map's object (map_child()), points instanced by
    the node group, unselectable. Kept once found (asked every tick, and a map's children are found by going through
    every object in the file) while they're all still the map's and as many as wanted."""
    settings = obj[PROPERTY]
    wanted = int(setting(settings, "count"))
    kept = _pools.get(obj.name)
    try:
        if kept is not None and len(kept) >= wanted and all(o.parent == obj for o in kept):
            return kept
    except ReferenceError:
        pass
    objects = _pools[obj.name] = sorted((o for o in obj.children if o.get(OWNER_KEY) == obj.name),
                                        key=lambda o: o.name)
    group = node_group()
    # A file saved with an older node group (made again in node_group(), which leaves its modifiers without one)
    for level_obj in objects:
        modifier = level_obj.modifiers.get(MODIFIER)
        if modifier is not None and modifier.node_group is not group:
            collection, _phases, _stamp = references(obj, settings)
            modifier.node_group = group
            socket = group.interface.items_tree["Pieces"]
            getattr(modifier.properties.inputs, socket.identifier).value = collection
    if len(objects) >= wanted:
        return objects
    collection, _phases, _stamp = references(obj, settings)
    for k in range(len(objects), wanted):
        level_obj = map_child(obj, f"{obj.name}.parts.{k:02d}", OWNER_KEY)
        level_obj.hide_select = True
        modifier = level_obj.modifiers.new(MODIFIER, 'NODES')
        modifier.node_group = group
        socket = group.interface.items_tree["Pieces"]
        getattr(modifier.properties.inputs, socket.identifier).value = collection
        objects.append(level_obj)
    return objects


def new_exact_object(obj, name):
    """A giant levels' object of the map's: a plain mesh, a child of its object, unselectable, without shadows"""
    exact_obj = map_child(obj, name, EXACT_KEY)
    exact_obj.hide_select = True
    exact_obj.data.materials.append(parts_material())
    no_shadow(exact_obj)
    return exact_obj


_pools = {}          # map object name -> its level objects (pool())


# ----- the levels drawn, by the core -----

class Drawn:
    """What's drawn of a map's frames: the frames as the core flies them (which levels are drawn how, what was built where
    and what's to build next: a surface map's flown, whose frames_tick() they are, or a sphere's own SphereFrames), the
    stamp of the pieces they were given (references()), and the objects that hold the levels and the giant levels"""

    def __init__(self, flown, stamp):
        self.flown, self.stamp = flown, stamp
        self.levels, self.giants = {}, {}        # level -> its object


_drawn = {}          # map object name -> Drawn


def drawn_of(obj, flown, settings, stamp):
    """The map's Drawn (flown: a surface map as the core flies it, or None for a sphere), started over, nothing drawn,
    when the map or its pieces have changed (a file's objects hold the levels its last flight had)"""
    found = _drawn.get(obj.name)
    if found is None or flown is not None and found.flown is not flown or found.stamp != stamp:
        pieces, bent = json.dumps(pieces_of(settings)), stamp.endswith(BENT)
        if flown is None:
            flown = _native.SphereFrames(pieces, bent)
        else:
            flown.set_frames(pieces, bent)
        for level_obj in pool(obj):
            level_obj.pop(LEVEL_KEY, None)
            level_obj.data.clear_geometry()
            level_obj.data.update()
        for giant_obj in giant_objects(obj):
            tiling.write_laid(giant_obj, None, None)
        found = _drawn[obj.name] = Drawn(flown, stamp)
    return found


def giant_objects(obj):
    return sorted((o for o in obj.children if o.get(EXACT_KEY) == obj.name), key=lambda o: o.name)


def settle(obj, camera_world, budget=BUILD_BUDGET, view=None, flying=False):
    """At the end of a tick (flying), or when a flight starts or a map is made: the map's frames as the core has them for
    the drone's place now (frames.rs, where the rules are), carried out in the map's objects. The levels built in the
    tick (all at a flight's start) take budget seconds of it at most; view is the camera's rotation in the world: a level
    is built further on along the drone's flight as far as the view looks that way, and shown where it looks."""
    settings = obj.get(PROPERTY)
    if settings is None:
        return
    pool(obj)
    _collection, phases, stamp = references(obj, settings)
    round_ = sphere.is_sphere(obj)
    kind = sphere if round_ else _surface()
    camera = kind.map_point(obj, camera_world)
    # The drone camera's clip end in map units: nothing past it is drawn
    sees = sphere.drone_clip_end() / float(np.linalg.norm(kind.world_vector(obj, (1.0, 0.0, 0.0))))
    # The camera's right, up and back in map units (unit, as columns)
    axes = tangents = None
    if view is not None:
        axes = np.linalg.solve(np.array(obj.matrix_world.to_3x3()), np.array(view, dtype=float))
        axes = (axes / np.linalg.norm(axes, axis=0)).ravel().tolist()
        tangents = sphere.view_tangents()
    of = lambda name: float(setting(settings, name))
    fade = settings.get("fade", DEFAULTS["fade"])
    look = ((int(of("first_level")), int(of("count")), phases),
            tuple(of(name) for name in ("build", "ahead", "margin", "fine", "exact_from", "window")),
            tuple(float(cells) for cells in list(fade)[:2]) if fade else None)
    asked = (look, sees, axes, tangents, time.perf_counter(), flying, background.enabled, budget)
    if round_:
        world = sphere.world_of(obj)
        drawn = drawn_of(obj, None, settings, stamp)
        answer = drawn.flown.tick(world, camera, sphere.lifted(world, camera, sphere.lift_of(obj)), *asked)
    else:
        drawn = drawn_of(obj, kind.flown_of(obj), settings, stamp)
        answer = drawn.flown.frames_tick(obj[kind.STATE], camera, *asked)
    draw_levels(obj, drawn, settings, *answer)


def draw_levels(obj, drawn, settings, freed, written, shown, places, giants, giant_places):
    """A tick's changes to the frames (the core's frames_tick()) carried out: the levels let go, the pieces written, sunk,
    shown and hidden, the giant levels' meshes, and each one's place now"""
    from mathutils import Matrix, Vector
    for level in freed:
        level_obj = drawn.levels.pop(level, None)
        if level_obj is not None:
            level_obj.pop(LEVEL_KEY, None)
            level_obj.data.clear_geometry()
            level_obj.data.update()
    for level, positions, frames, refs in written:
        level_obj = drawn.levels.get(level)
        if level_obj is None:
            used = {o.name for o in drawn.levels.values()}
            level_obj = drawn.levels[level] = next(o for o in pool(obj) if o.name not in used)
            level_obj[LEVEL_KEY] = level
        write_points(level_obj, positions, frames, refs)
        level_obj.matrix_basis.identity()
    for level, positions, points in shown:
        mesh = drawn.levels[level].data
        if positions is not None:
            mesh.attributes["position"].data.foreach_set("vector", np.frombuffer(positions, dtype=np.float32))
        mesh.attributes["shown"].data.foreach_set("value", np.frombuffer(points, dtype=bool))
        mesh.update()
    for level, turn, mesh in giants:
        giant_obj = drawn.giants.get(level)
        if mesh is None:
            if giant_obj is not None:
                tiling.write_laid(drawn.giants.pop(level), None, None)
            continue
        if giant_obj is None:
            giant_obj = drawn.giants[level] = free_giant_object(obj, drawn)
        colors = np.array([piece_color(piece, turn) for piece in settings["pieces"]], dtype=np.float32)
        tiling.write_laid(giant_obj, mesh, drawn.flown.giant_colors(level, colors.ravel()))
    for objects, moved in ((drawn.levels, places), (drawn.giants, giant_places)):
        for level, origin, scale in moved:
            objects[level].matrix_basis = Matrix.Translation(Vector(origin)) @ Matrix.Scale(scale, 4)


def write_points(level_obj, positions, frames, refs):
    """A level's pieces as the core has them (bytes: a point each, the frame its mesh is put by, 4 x 4, column by column,
    and which of references()'s meshes), none shown yet"""
    mesh = level_obj.data
    refs = np.frombuffer(refs, dtype=np.int32)
    mesh.clear_geometry()
    mesh.vertices.add(len(refs))
    mesh.attributes["position"].data.foreach_set("vector", np.frombuffer(positions, dtype=np.float32))
    for name, kind in (("frame", 'FLOAT4X4'), ("ref", 'INT'), ("shown", 'BOOLEAN')):
        if mesh.attributes.get(name) is None:
            mesh.attributes.new(name, kind, 'POINT')
    mesh.attributes["frame"].data.foreach_set("value", np.frombuffer(frames, dtype=np.float32))
    mesh.attributes["ref"].data.foreach_set("value", refs)
    mesh.attributes["shown"].data.foreach_set("value", np.zeros(len(refs), dtype=bool))
    mesh.update()


def free_giant_object(obj, drawn):
    """An object of the map's for a giant level, one no level holds (made if there's none: one more of its children)"""
    held = {o.name for o in drawn.giants.values()}
    objects = giant_objects(obj)
    found = next((o for o in objects if o.name not in held), None)
    if found is None:
        found = new_exact_object(obj, f"{obj.name}.parts.exact" + (f".{len(objects):02d}" if objects else ""))
    no_shadow(found)
    return found


def forget(_dummy=None):
    """After loading a file: another file's levels don't apply; each is built again at its first settle"""
    _pools.clear()
    _drawn.clear()
    _stamps.clear()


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
