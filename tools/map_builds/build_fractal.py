"""Build an endless 3D fractal map for the Zero Gravity Drone add-on, from eternal_return.blend: an endless
Sierpinski tetrahedron (--shape sierpinski) or endless Cantor cubes, the gem galaxy until 23 December 2026 (--shape
gems: the files made before keep the old name).

Usage:
    Blender -b eternal_return.blend --python build_fractal.py -- <output.blend> --shape sierpinski|gems
        [--seed N | --reseed] [--overwrite-map-changes]

The 3D version of the endless Inferno. The Inferno's auto scale measures height above its floor, so you can dive at any
spot on it forever. Here auto scale measures, in all three axes, the distance to the fractal itself (mesh mode): the
closest point on the shapes it draws around the drone. Fly at any face, edge or gap and you shrink into it forever;
fly out into open space and you grow. Loops (x2 for the tetrahedron, x3 for the gems) happen wherever you are, and
there's no biggest level: the add-on keeps an exact anchor along X, Y and Z (endless.py) and builds every level's cells
around the drone from it (fractal.py), since in these fractals, unlike the Inferno, a cell is only there if every
bigger cell holding it is.

- Sierpinski tetrahedron: every tetrahedron is 4 half-size ones on its corners, with an octahedral chamber between
  them, whose 4 triangular windows open into the chambers around it. Built on a cube lattice: the 4 kept cells of
  every 2 x 2 x 2 are the alternate corners, each holding the tetrahedron on its cube's alternate corners. As you come
  within OPEN[1] of a tetrahedron's size, its octahedron sinks in and shrinks away, leaving its 4 corners, which do the
  same once you're within OPEN[0].
- Cantor cubes: every cube 8 cubes a third its size on its corners, and the cross between them (three slabs through its
  middle). As you come within OPEN[1] of a cube's size, its cross shrinks away: grooves open in its faces and it splits
  into its 8 corners, which do the same once you're within OPEN[0]. Like the tetrahedron, a real object you zoom into,
  every bigger cube exactly its corners and cross; the first version's gems (a cube and an octahedron, an 8-point star
  from along each axis) budded 8 gems out of their centers as they shrank, which the user saw as things changing as you
  came closer (2026-10-30). Their points stuck out past their parent's corners, so no gem is its 8 corners' gems put
  together.

Colors go by which corner of its parent a cell is (its digit), the same at every level, so loops don't change them;
children take on theirs as they open. With the fog (Earth's air, the template's), things fade into the blue far away.

Each map's object (Sierpinski / Gems, at the origin) holds the endless settings and the scaling config. Its level
objects (children, one per level near the drone) are points the add-on writes; their geometry nodes ("Fractal_cells")
draw each cell from where the map's eye is (an empty the add-on moves to the drone camera, see its fractal.follow()).
Clicking any of them selects the map's object (scaling_target).
"""
import bpy
import json
import math
import os
import random
import sys
from fractions import Fraction

import numpy as np
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUTPUT_PATH = os.path.abspath(ARGS[0])
OUTPUT_DIR = os.path.dirname(OUTPUT_PATH)
MAP_NAME = os.path.splitext(os.path.basename(OUTPUT_PATH))[0]
SHAPE = ARGS[ARGS.index("--shape") + 1]
HERE = os.path.dirname(os.path.realpath(__file__))     # tools/map_builds, through a link to this script too
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "tools")]

# The fog the template has: Earth's air, 23 km visibility at scale 1, a 50 km clip end. FOG_REACH visibilities is where
# the slowest color (red) is down to 1%: nothing further is drawn.
FOG_DISTANCE = 23000.0
FOG_REACH = 1.65
# The drone camera's clip at scale 1, the add-on's: the user's Default Clip Start (0.5 m since 2026-10-29) and 100,000
# times that
CLIP_START = 0.5
CLIP_END = 100000 * CLIP_START
# Each config's scale range is a little wider than its loop factor, so a loop doesn't land right on the other end and
# bounce straight back (see build_point_line_plane.py)
LOOP_MARGIN = 0.98

if SHAPE == "sierpinski":
    NAME = "Sierpinski"
    FACTOR = 2
    KEPT = [(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    CELL = 1.0                  # level 0's cells, 1 m. The drone starts at scale 1 START_DISTANCE from the nearest one.
    STEP = 1024.0               # the drone stays within this of the map's origin (level -10's cells)
    # Fully open within 12 of its cells, closed beyond 22 (children open only once their parent is fully open:
    # 22 <= 2 x (12 - 0.58)). A closed tetrahedron is at most 1/22 of its distance across.
    OPEN = (12.0, 22.0)
    CLOSED = [("tetra", 0.5)]
    MIDDLE = [("octa", 0.5)]
    BUD = False
    # Random digits from the first power of 2 steps (2^7 = 131 km cells) whose cell holds the whole window, 40 of
    # them: an even factor's corner at the anchor's 0 digits is where every level's corners nest (see endless.py)
    RANDOM_FROM, RANDOM_DEPTH = 7, 40
    # None above them: the cells around the lattice's origin are a bigger tetrahedron's 4 corners
    BACKGROUND = None
    POOL = 24
    # Each face colored by which of the 4 ways it faces (FACE_HUES, by its outward normal's signs: magenta, gold, cyan,
    # violet), so every wall of the fractal, which is flat, is one color at every scale. Coloring each tetrahedron by
    # which corner of its parent it is instead made confetti of the walls. The corners only shade it, a little.
    FACE_HUES = {(1, 1, 1): 0.92, (1, -1, -1): 0.12, (-1, 1, -1): 0.52, (-1, -1, 1): 0.74}
    CORNER_VALUES = (1.0, 0.82, 0.92, 0.74)
elif SHAPE == "gems":
    NAME = "Gems"
    FACTOR = 3
    KEPT = [(x, y, z) for x in (0, 2) for y in (0, 2) for z in (0, 2)]
    CELL = 1.0
    STEP = 729.0                # level -6's cells
    # Fully open within 8 of its cells, closed beyond 22 (children open only once their parent is fully open:
    # 22 <= 3 x (8 - 0.58)). A closed cube is at most 1/22 of its distance across when it starts to split, so it's
    # revealed small, like the tetrahedron's.
    OPEN = (8.0, 22.0)
    # The cell's whole cube; its middle, the cube less its 8 corner cubes: three slabs, a third of the cell thick
    CLOSED = [("box", 0.5)]
    MIDDLE = [("box", (1 / 6, 0.5, 0.5)), ("box", (0.5, 1 / 6, 0.5)), ("box", (0.5, 0.5, 1 / 6))]
    BUD = False
    # 3^5 = 243 steps, 177 km cells, hold the window
    RANDOM_FROM, RANDOM_DEPTH = 5, 4
    # Above them, kept digits alternating all 0 and all 2 (see the add-on's fractal.keep_background()): with 0s, the
    # lattice's origin was in sight a few climbs up, where the all-0 cells meet the all-2 ones, both kept, touching
    # mirror images of each other at every scale
    BACKGROUND, BACKGROUND_DEPTH = [[0, 0, 0], [2, 2, 2]], 12
    POOL = 16
    # Each face colored by which way it faces, so the walls facing one way are one color at every scale (as the
    # tetrahedron's): +x magenta, -x violet, +y gold, -y orange, +z cyan, -z blue. The corners only shade it, a little.
    FACE_HUES = {(1, 0, 0): 0.92, (-1, 0, 0): 0.74, (0, 1, 0): 0.12, (0, -1, 0): 0.05, (0, 0, 1): 0.52,
                 (0, 0, -1): 0.62}
    CORNER_VALUES = (1.0, 0.84, 0.92, 0.76, 0.96, 0.8, 0.88, 0.72)
else:
    raise SystemExit(f"--shape sierpinski or gems, not {SHAPE}")

MARGIN = 6.0                    # cells the drone moves before a level is rebuilt
WINDOW = 40000.0                # cells are built this far from the drone: past FOG_REACH visibilities at scale 1
FINEST = 2.0 ** -16             # 15 micrometers
START_DISTANCE = 8.0            # at scale 1, from the nearest shape: auto scale then keeps the drone 3.9 to 8 away


# --- Colors -------------------------------------------------------------------------------------------------------

def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hsv(h, s, v, a=1.0):
    import colorsys
    return tuple(srgb_to_linear(c) for c in colorsys.hsv_to_rgb(h % 1.0, s, v)) + (a,)


PALETTE = [(v, v, v, 1.0) for v in CORNER_VALUES]
ACCENT = 0.0


# --- The shapes cells draw ----------------------------------------------------------------------------------------

def tetra_mesh(half):
    """The regular tetrahedron on alternate corners of a cube half to each side, the corners whose digits are kept"""
    verts = np.array([(-1, -1, -1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)], dtype=float) * half
    faces = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
    return verts, faces


def octa_mesh(size):
    verts = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], dtype=float) * size
    faces = []
    for x in (0, 1):
        for y in (2, 3):
            for z in (4, 5):
                faces.append((x, y, z))
    return verts, faces


def box_mesh(half):
    verts = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * half
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return verts, faces


MESHES = {"tetra": tetra_mesh, "octa": octa_mesh, "box": box_mesh}


def shape_object(name, shapes, collection, shades):
    """A template object holding a cell's shapes in cell units, with a "Col" tint per face and whether it's an accent
    ("part", 1 for faces colored the accent hue): shades(part, face, outward normal) gives both. The geometry nodes
    instance it on every cell drawn, multiplying the cell's color by the tint. Named "Col" and active, since the
    realized shapes keep it as their active color attribute, the one Solid mode shows."""
    verts_all, faces_all, tints, accents = [], [], [], []
    count = 0
    for part, (kind, size) in enumerate(shapes):
        verts, faces = MESHES[kind](size)
        for f, face in enumerate(faces):
            center = verts[list(face)].mean(axis=0)
            normal = np.cross(verts[face[1]] - verts[face[0]], verts[face[2]] - verts[face[0]])
            # Wound outward, which the MatCap needs to shade it
            if normal @ center < 0:
                face = tuple(reversed(face))
            faces_all.append(tuple(i + count for i in face))
            tint, accent = shades(part, f, normal / np.linalg.norm(normal) * (1 if normal @ center >= 0 else -1))
            tints.append(tint)
            accents.append(accent)
        verts_all.append(verts)
        count += len(verts)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.concatenate(verts_all).tolist(), [], faces_all)
    tint = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'CORNER')
    corner_tints = [tints[p.index] for p in mesh.polygons for _ in p.loop_indices]
    tint.data.foreach_set("color", np.array(corner_tints, dtype=np.float32).ravel())
    mesh.color_attributes.active_color = tint
    mesh.color_attributes.render_color_index = 0
    mesh.attributes.new("part", 'FLOAT', 'FACE').data.foreach_set("value", np.array(accents, dtype=np.float32))
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.hide_viewport = obj.hide_render = True
    obj.hide_select = True
    return obj


# --- Geometry nodes -----------------------------------------------------------------------------------------------

class Nodes:
    """A small helper for building a node tree: add nodes, link sockets by name or index"""

    def __init__(self, tree):
        self.tree = tree
        self.x = 0

    def add(self, kind, inputs=None, **props):
        node = self.tree.nodes.new(kind)
        node.location = (self.x, 0)
        self.x += 200
        for key, value in props.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            socket = node.inputs[key]
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, socket)
            else:
                socket.default_value = value
        return node

    def math(self, operation, a, b=None):
        inputs = {0: a} if b is None else {0: a, 1: b}
        return self.add('ShaderNodeMath', inputs, operation=operation).outputs[0]

    def vmath(self, operation, a, b=None):
        inputs = {0: a} if b is None else {0: a, 1: b}
        node = self.add('ShaderNodeVectorMath', inputs, operation=operation)
        return node.outputs['Value' if operation in ('DISTANCE', 'LENGTH', 'DOT_PRODUCT') else 'Vector']

    def compare(self, operation, a, b):
        return self.add('FunctionNodeCompare', {0: a, 1: b}, data_type='FLOAT', operation=operation).outputs[0]

    def both(self, a, b):
        return self.add('FunctionNodeBooleanMath', {0: a, 1: b}, operation='AND').outputs[0]

    def attribute(self, name, data_type):
        return self.add('GeometryNodeInputNamedAttribute', {"Name": name}, data_type=data_type).outputs['Attribute']

    def switch(self, input_type, condition, false, true):
        return self.add('GeometryNodeSwitch', {"Switch": condition, "False": false, "True": true},
                        input_type=input_type).outputs[0]

    def mix(self, data_type, factor, a, b):
        node = self.add('ShaderNodeMix', data_type=data_type, clamp_factor=True)
        sockets = [s for s in node.inputs if s.enabled]
        kind = {'RGBA': 'RGBA', 'VECTOR': 'VECTOR', 'FLOAT': 'VALUE'}[data_type]
        factor_socket = next(s for s in sockets if s.name == "Factor")
        a_socket, b_socket = [s for s in sockets if s.name in ("A", "B") and s.type == kind]
        for socket, value in ((factor_socket, factor), (a_socket, a), (b_socket, b)):
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, socket)
            else:
                socket.default_value = value
        return next(s for s in node.outputs if s.enabled and s.type == kind)


def openness(n, r, r_in, r_out):
    """Like fractal.openness(): smoothstep from r_out (0) down to r_in (1)"""
    t = n.math('DIVIDE', n.math('SUBTRACT', r_out, r), n.math('SUBTRACT', r_out, r_in))
    t = n.add('ShaderNodeClamp', {"Value": t, "Min": 0.0, "Max": 1.0}).outputs[0]
    return n.math('MULTIPLY', n.math('MULTIPLY', t, t), n.math('SUBTRACT', 3.0, n.math('MULTIPLY', 2.0, t)))


def cells_node_group():
    """Fractal_cells: draw a level's cells, each point a cell (in its level's own cells), from where the Eye is, the
    way fractal.drawn() works it out: a cell whose parent is opening and which isn't itself draws its closed shape
    (with bud, growing out of the parent's center as it opens), and an opening cell draws its middle, shrinking away.
    Nothing beyond Reach eye-scales (as far as the fog lets you see). Colored by "col" (with the parent's "pcol" as the
    parent opens), times each shape face's tint (the shape's own "Col"), as "Col", which Solid mode and Fog_look show."""
    group = bpy.data.node_groups.new("Fractal_cells", 'GeometryNodeTree')
    interface = group.interface
    interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    for name, kind in (("Eye", 'NodeSocketObject'), ("Closed", 'NodeSocketObject'), ("Middle", 'NodeSocketObject'),
                       ("Material", 'NodeSocketMaterial'), ("R in", 'NodeSocketFloat'), ("R out", 'NodeSocketFloat'),
                       ("Factor", 'NodeSocketFloat'), ("Reach", 'NodeSocketFloat'), ("Bud", 'NodeSocketBool'),
                       ("Accent", 'NodeSocketFloat')):
        interface.new_socket(name, in_out='INPUT', socket_type=kind)
    interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    n = Nodes(group)
    inp = n.add('NodeGroupInput').outputs
    eye = n.add('GeometryNodeObjectInfo', {"Object": inp["Eye"]}, transform_space='RELATIVE').outputs
    position = n.add('GeometryNodeInputPosition').outputs[0]
    pc = n.attribute("pc", 'FLOAT_VECTOR')
    col = n.attribute("col", 'FLOAT_COLOR')
    pcol = n.attribute("pcol", 'FLOAT_COLOR')

    r = n.vmath('DISTANCE', position, eye["Location"])
    o = openness(n, r, inp["R in"], inp["R out"])
    o_parent = openness(n, n.math('DIVIDE', n.vmath('DISTANCE', pc, eye["Location"]), inp["Factor"]), inp["R in"],
                        inp["R out"])
    eye_scale = n.add('ShaderNodeSeparateXYZ', {0: eye["Scale"]}).outputs[0]
    in_reach = n.compare('LESS_THAN', r, n.math('ADD', n.math('MULTIPLY', inp["Reach"], eye_scale), 2.0))
    closed = n.both(n.both(n.compare('GREATER_THAN', o_parent, 0.0), n.compare('LESS_EQUAL', o, 0.0)), in_reach)
    middle = n.both(n.both(n.compare('GREATER_THAN', o, 0.0), n.compare('LESS_THAN', o, 1.0)), in_reach)

    # Closed shapes: colored as the parent opens, and with bud, grown out of its center
    closed_color = n.switch('RGBA', inp["Bud"], n.mix('RGBA', o_parent, pcol, col), col)
    store = n.add('GeometryNodeStoreNamedAttribute', {"Geometry": inp["Geometry"], "Name": "icol",
                                                      "Value": closed_color},
                  data_type='FLOAT_COLOR', domain='POINT')
    budded = n.switch('VECTOR', inp["Bud"], position, n.mix('VECTOR', o_parent, pc, position))
    moved = n.add('GeometryNodeSetPosition', {"Geometry": store.outputs[0], "Position": budded})
    closed_shape = n.add('GeometryNodeObjectInfo', {"Object": inp["Closed"], "As Instance": False}).outputs["Geometry"]
    closed_scale = n.switch('FLOAT', inp["Bud"], 1.0, o_parent)
    closed_instances = n.add('GeometryNodeInstanceOnPoints', {"Points": moved.outputs[0], "Selection": closed,
                                                              "Instance": closed_shape, "Scale": closed_scale})

    # Opening cells' middles, shrinking away
    store_middle = n.add('GeometryNodeStoreNamedAttribute', {"Geometry": inp["Geometry"], "Name": "icol",
                                                             "Value": col},
                         data_type='FLOAT_COLOR', domain='POINT')
    middle_shape = n.add('GeometryNodeObjectInfo', {"Object": inp["Middle"], "As Instance": False}).outputs["Geometry"]
    middle_instances = n.add('GeometryNodeInstanceOnPoints', {"Points": store_middle.outputs[0], "Selection": middle,
                                                              "Instance": middle_shape,
                                                              "Scale": n.math('SUBTRACT', 1.0, o)})

    join = n.add('GeometryNodeJoinGeometry')
    group.links.new(closed_instances.outputs[0], join.inputs[0])
    group.links.new(middle_instances.outputs[0], join.inputs[0])
    realized = n.add('GeometryNodeRealizeInstances', {"Geometry": join.outputs[0]})
    # Accent faces ("part" 1) in the cell's color turned Accent around the color wheel
    cell_color = n.attribute("icol", 'FLOAT_COLOR')
    hsv_parts = n.add('FunctionNodeSeparateColor', {"Color": cell_color}, mode='HSV').outputs
    hue = n.math('FRACT', n.math('ADD', hsv_parts[0], inp["Accent"]))
    accent = n.add('FunctionNodeCombineColor', {0: hue, 1: hsv_parts[1], 2: hsv_parts[2], 3: 1.0}, mode='HSV').outputs[0]
    cell_color = n.mix('RGBA', n.attribute("part", 'FLOAT'), cell_color, accent)
    color = n.mix('RGBA', 1.0, n.attribute("Col", 'FLOAT_COLOR'), cell_color)
    # Multiply: the shape's tint times the cell's color
    color.node.blend_type = 'MULTIPLY'
    colored = n.add('GeometryNodeStoreNamedAttribute', {"Geometry": realized.outputs[0], "Name": "Col", "Value": color},
                    data_type='FLOAT_COLOR', domain='CORNER')
    material = n.add('GeometryNodeSetMaterial', {"Geometry": colored.outputs[0], "Material": inp["Material"]})
    out = n.add('NodeGroupOutput')
    group.links.new(material.outputs[0], out.inputs[0])
    return group


def set_input(modifier, name, value):
    item = next(i for i in modifier.node_group.interface.items_tree if i.item_type == 'SOCKET' and i.in_out == 'INPUT'
                and i.name == name)
    getattr(modifier.properties.inputs, item.identifier).value = value
    return item.identifier


# --- The map ------------------------------------------------------------------------------------------------------

def load_fractal():
    """The add-on's working copy's fractal module (and endless with it), beside the installed add-on"""
    sys.path.insert(0, REPO)
    import importlib
    return importlib.import_module("eternal_return.fractal")


def build_map(collection, config_text):
    """The map's object, its eye, its level objects and their shape templates"""
    scene = bpy.context.scene
    camera = bpy.data.objects["Drone_Camera"]
    empty = bpy.data.objects.new(NAME, None)
    empty.empty_display_type = 'PLAIN_AXES'
    empty.empty_display_size = 1.0
    collection.objects.link(empty)
    empty["scaling_config"] = config_text

    # The eye: where the geometry nodes draw the cells from, the drone camera's place in the map and its scale. The
    # add-on moves it, once a frame and with every loop (fractal.follow()): driven to the camera, every level's geometry
    # nodes ran again each time the add-on brought the camera's matrix up to date, several times a tick, and the
    # viewport ran in the teens. An object of its own, so the flight harness can put it back to an earlier frame's to
    # tell what the map changed from what the camera did.
    eye = bpy.data.objects.new(NAME + "_eye", None)
    eye.empty_display_size = 0.1
    collection.objects.link(eye)
    eye.parent = empty
    eye.hide_select = True

    templates = bpy.data.collections.new(NAME + "_shapes")
    collection.children.link(templates)
    def shade(part, face, normal):
        """By which way the face faces (FACE_HUES). The tetrahedron's octahedron's inner faces, against its corner
        tetrahedra (seen as it shrinks away), face the opposite way to one of the 4, and take that one's color, darker."""
        signs = tuple(int(s) for s in np.sign(np.round(normal, 6)))
        if signs in FACE_HUES:
            return hsv(FACE_HUES[signs], 0.85, 1.0), 0.0
        return hsv(FACE_HUES[tuple(-s for s in signs)], 0.85, 0.55), 0.0
    closed = shape_object(NAME + "_closed", CLOSED, templates, shade)
    middle = closed if MIDDLE == CLOSED else shape_object(NAME + "_middle", MIDDLE, templates, shade)

    group = cells_node_group()
    material = bpy.data.materials["Fog_look"]
    reach_paths = []
    for i in range(POOL):
        mesh = bpy.data.meshes.new(f"{NAME}_level.{i:02d}")
        obj = bpy.data.objects.new(f"{NAME}_level.{i:02d}", mesh)
        collection.objects.link(obj)
        obj.parent = empty
        obj["scaling_target"] = empty
        obj["fractal_pool"] = True
        # Solid mode shows the active color attribute: the geometry nodes' "Col"
        colors = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'CORNER')
        mesh.color_attributes.active_color = colors
        mesh.color_attributes.render_color_index = 0
        mesh.materials.append(material)
        modifier = obj.modifiers.new("Fractal_cells", 'NODES')
        modifier.node_group = group
        set_input(modifier, "Eye", eye)
        set_input(modifier, "Closed", closed)
        set_input(modifier, "Middle", middle)
        set_input(modifier, "Material", material)
        set_input(modifier, "R in", OPEN[0])
        set_input(modifier, "R out", OPEN[1])
        set_input(modifier, "Factor", float(FACTOR))
        set_input(modifier, "Bud", BUD)
        set_input(modifier, "Accent", ACCENT)
        identifier = set_input(modifier, "Reach", FOG_REACH * FOG_DISTANCE)
        # How far the fog lets you see follows the scene's fog_distance (the eye's scale does the drone's)
        fcurve = obj.driver_add(f'modifiers["Fractal_cells"].properties.inputs.{identifier}.value')
        fcurve.driver.type = 'SCRIPTED'
        var = fcurve.driver.variables.new()
        var.name, var.type = "f", 'SINGLE_PROP'
        var.targets[0].id_type = 'SCENE'
        var.targets[0].id = scene
        var.targets[0].data_path = '["fog_distance"]'
        fcurve.driver.expression = f"{FOG_REACH} * max(1.0, f)"

    empty["endless"] = {
        "factor": FACTOR, "step": STEP, "axes": [0, 1, 2],
        "fractal": {"kept": [list(d) for d in KEPT], "cell": CELL, "open": list(OPEN),
                    "closed": [{"kind": k, "size": list(s) if isinstance(s, tuple) else s} for k, s in CLOSED],
                    "middle": [{"kind": k, "size": list(s) if isinstance(s, tuple) else s} for k, s in MIDDLE],
                    "bud": BUD,
                    "margin": MARGIN, "window": WINDOW, "finest": FINEST, "palette": [list(c) for c in PALETTE],
                    "eye": eye},
        "random": {"from": RANDOM_FROM, "to": RANDOM_FROM + RANDOM_DEPTH,
                   **({"background": BACKGROUND, "background_depth": BACKGROUND_DEPTH} if BACKGROUND else {})}}
    return empty


def endless_seed():
    """--seed N, or the last build's (from its snapshot) unless --reseed, or a new one"""
    if "--seed" in ARGS:
        return int(ARGS[ARGS.index("--seed") + 1])
    if "--reseed" not in ARGS:
        import user_settings
        seed = user_settings.build_record(OUTPUT_PATH).get("endless_seed")
        if seed is not None:
            return seed
    return random.randrange(2 ** 32)


def endless_start(fractal, empty, seed):
    """A random universe and a start in it: every anchor digit a random kept one up to the last made up, and a spot
    within half a step of the map's origin START_DISTANCE from the nearest shape (at scale 1), looking at the
    fractal's biggest nearby open space's far side, along a random direction that sees something within the fog"""
    rng = random.Random(seed)
    endless = fractal.endless
    anchor = [0, 0, 0]
    for p in range(RANDOM_FROM + RANDOM_DEPTH + 1):
        digit = rng.choice(KEPT)
        for a in range(3):
            anchor[a] += digit[a] * FACTOR ** p
    if BACKGROUND:
        last = RANDOM_FROM + RANDOM_DEPTH
        anchor = list(fractal.keep_background(anchor, BACKGROUND, last, last + BACKGROUND_DEPTH, FACTOR))
    endless.set_anchor(empty, tuple(anchor))
    empty[endless.HORIZON] = RANDOM_FROM + RANDOM_DEPTH
    lat = fractal.lattice(empty)
    for _ in range(2000):
        spot = np.array([rng.uniform(-STEP / 2, STEP / 2) for _axis in range(3)])
        point, distance = fractal.search(lat, spot, 1.5 * START_DISTANCE)
        if point is None or distance < 0.7 * START_DISTANCE:
            continue
        # Move along the direction from the nearest shape to exactly START_DISTANCE
        point, distance = fractal.search_near(lat, spot, distance)
        away = (spot - point) / np.linalg.norm(spot - point)
        for _try in range(40):
            spot = point + away * START_DISTANCE
            _p, distance = fractal.search_near(lat, spot, START_DISTANCE)
            if abs(distance - START_DISTANCE) < 0.05:
                break
            away = (spot - _p) / np.linalg.norm(spot - _p)
            point = _p
        # Look along a random direction that meets a shape between 30 and 300 starting distances away
        for _look in range(200):
            direction = np.array([rng.gauss(0, 1) for _axis in range(3)])
            direction /= np.linalg.norm(direction)
            hit = march(lat, fractal, spot, direction, 300 * START_DISTANCE)
            if hit is not None and hit > 30 * START_DISTANCE:
                return tuple(anchor), Vector(spot.tolist()), Vector((spot + direction * hit).tolist())
    raise RuntimeError("no start found")


def march(lat, fractal, start, direction, length):
    """How far along direction from start the first drawn shape is (as seen from start's level of detail), or None"""
    travelled, distance = 0.0, None
    for _ in range(200):
        _p, distance = fractal.search_near(lat, start + direction * travelled, distance)
        if distance < 1e-3 * START_DISTANCE:
            return travelled
        travelled += distance
        if travelled > length:
            return None
    return None


# --- Configs, scene -----------------------------------------------------------------------------------------------

def json_number(value):
    value = float(value)
    return f"{value:.6f}" if 0 < abs(value) < 0.001 else repr(value)


def config_json(loop=False, loop_factor=10.0, auto_scale=False, auto_scale_mesh=False, min_scale=0.000001,
                max_scale=33000000.0):
    """A full scaling config, laid out like eternal_return/default_config.json, with wrap off and auto scale on all
    three axes"""
    b = lambda value: "true" if value else "false"
    return f"""{{
    "loop": {b(loop)},
    "loop_factor": {json_number(loop_factor)},

    "wrap": false,
    "wrap_config": {{
        "wrap_split_axes": false,
        "wrap_range": [-10.0, 10.0],

        "wrap_split_axes_x": true,
        "wrap_range_x": [-10.0, 10.0],

        "wrap_split_axes_y": true,
        "wrap_range_y": [-10.0, 10.0],

        "wrap_split_axes_z": true,
        "wrap_range_z": [-10.0, 10.0],

        "wrap_rotation": [0.0, 0.0, 0.0],
        "wrap_pivot": null
    }},

    "auto_scale": {b(auto_scale)},
    "auto_scale_config": {{
        "auto_scale_mesh": {b(auto_scale_mesh)},
        "auto_scale_split_axes": false,

        "auto_scale_x": true,
        "auto_scale_y": true,
        "auto_scale_z": true,

        "auto_scale_rotation": [0.0, 0.0, 0.0]
    }},

    "min_scale": {json_number(min_scale)},
    "max_scale": {json_number(max_scale)}
}}
"""


CONFIG_NAME = f"{SHAPE}_config"
CONFIGS = {
    # Text name: (file name, config)
    # Free flight: nothing selected, so only the scale limits matter
    "default_config": (f"default_config_{MAP_NAME}", config_json()),
    # Auto scale by the distance to the fractal's shapes (mesh mode, all three axes), and loop by one level whenever
    # the drone leaves the 1/factor to 1 band. No wrap: the add-on keeps the drone near the map's origin itself.
    CONFIG_NAME: (CONFIG_NAME, config_json(loop=True, loop_factor=FACTOR, auto_scale=True, auto_scale_mesh=True,
                                           min_scale=LOOP_MARGIN / FACTOR, max_scale=1.0)),
}


def write_configs():
    texts = {}
    for name, (file_name, content) in CONFIGS.items():
        with open(os.path.join(OUTPUT_DIR, file_name), "w") as f:
            f.write(content)
        text = bpy.data.texts.get(name) or bpy.data.texts.new(name)
        text.clear()
        text.write(content)
        texts[name] = text
    return texts


def aim_drone(location, target, scale=1.0):
    """Put the Drone so Drone_Camera is at location, looking at target with world Z up, at scale"""
    drone = bpy.data.objects["Drone"]
    camera = bpy.data.objects["Drone_Camera"]
    camera_in_drone = (camera.matrix_parent_inverse @ camera.matrix_basis).to_3x3().normalized()
    rotation = (Vector(target) - Vector(location)).to_track_quat('-Z', 'Y').to_matrix()
    drone.rotation_euler = (rotation @ camera_in_drone.inverted()).to_euler('XYZ')
    drone.scale = (scale, scale, scale)
    camera.data.clip_start, camera.data.clip_end = CLIP_START * scale, CLIP_END * scale
    bpy.context.view_layer.update()
    drone.location += Vector(location) - camera.matrix_world.translation
    bpy.context.view_layer.update()
    return camera


def set_viewport_shading():
    """Solid mode colored by the "Col" attribute, in every 3D view and for Workbench renders, lit by the map's sun
    (tools/solid_sun.py), or a MatCap without one, then Rendered mode in the views for
    the fog. No outline around the selected object. The sky and world colors stay the
    template's, the user's."""
    shadings = [scene.display.shading for scene in bpy.data.scenes]
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                shadings.append(area.spaces[0].shading)
                area.spaces[0].overlay.show_outline_selected = False
    for shading in shadings:
        shading.type = 'SOLID'
        shading.light = 'MATCAP'
        shading.studio_light = 'basic_bright.exr'
        shading.color_type = 'VERTEX'
        shading.show_cavity = True
        shading.cavity_type = 'SCREEN'
        shading.show_object_outline = False
    import solid_sun
    if solid_sun.sun_object(bpy.context.scene):
        # Lit from the map's sun, fixed in the world, rather than by the MatCap, which turns with the view
        solid_sun.apply(bpy.context.scene)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces[0].shading.type = 'RENDERED'


def main():
    scene = bpy.context.scene
    import fog_look
    import user_settings
    # What the user changed in the map since the last build: settings are applied to the new one, changes to the map
    # stop the build (unless --overwrite-map-changes)
    kept = user_settings.user_changes(OUTPUT_PATH, allow_map_changes="--overwrite-map-changes" in ARGS)
    fractal = load_fractal()

    for name in ("TwistedTorus.002",):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name])
    for name in ("loop_config", "plane_config", "floor_config"):
        if name in bpy.data.texts:
            bpy.data.texts.remove(bpy.data.texts[name])

    texts = write_configs()
    fog_look.ensure_fog_look(scene, [], earth=True)
    collection = bpy.data.collections.new(NAME)
    scene.collection.children.link(collection)
    empty = build_map(collection, texts[CONFIG_NAME])

    for text in bpy.data.texts:
        if text.filepath.startswith("//"):
            text.filepath = bpy.path.abspath(text.filepath)

    set_viewport_shading()
    # The sky with its sun in both modes (tools/sky.py), after the fog, whose sky light it takes over; it also turns
    # Relationship Lines off (dashed lines from the map's empty to its level objects)
    import sky
    if sky.sun_object(scene):
        print(sky.apply(scene))
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.use_shadows = False
    scene.eevee.use_raytracing = False
    scene.eevee.taa_samples = 4
    scene.control_settings.default_clip_start = CLIP_START

    seed = endless_seed()
    anchor, start, target = endless_start(fractal, empty, seed)
    camera = aim_drone(start, target)
    fractal.refresh(empty, camera.matrix_world.translation, rebuild=True)
    fractal.settle(empty, camera.matrix_world)
    fractal.follow(empty, camera.matrix_world)

    for line in user_settings.apply_settings(kept):
        print("KEPT the user's", line)
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_PATH)
    for name, text in texts.items():
        text.filepath = "//" + CONFIGS[name][0]
    bpy.ops.wm.save_mainfile()
    user_settings.record_build(OUTPUT_PATH, extra={"endless_seed": seed})
    print(f"ENDLESS seed {seed}: the drone starts at {tuple(round(c, 2) for c in start)} from the map's origin, "
          f"the anchor {anchor}")
    print("SAVED", OUTPUT_PATH)
    faces = sum(len(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons)
                for o in fractal.level_objects(empty))
    print(f"faces drawn at the start: {faces:,}")

    if os.environ.get("NO_SNAPSHOT"):
        return
    import iteration_log
    iteration_log.snapshot(MAP_NAME, os.environ.get("ITERATION_NOTE", "rebuilt"), views=views(fractal, empty, start,
                                                                                            target))


def views(fractal, empty, start, target):
    """Fixed views for the iteration snapshots, each with the drone placed and the levels built for it: the start, a
    close look at the nearest shape, and looking back the other way"""
    start, target = Vector(start), Vector(target)
    lat = fractal.lattice(empty)
    point, distance = fractal.search_near(lat, np.array(start), START_DISTANCE)
    near = Vector(point.tolist())

    def view(location, look_at, scale):
        def place():
            camera = aim_drone(empty.matrix_world @ location, empty.matrix_world @ look_at, scale)
            fractal.refresh(empty, camera.matrix_world.translation, rebuild=True)
            bpy.context.view_layer.update()
            return camera
        return place

    closer = near + (start - near) * 0.3
    return {"start": view(start, target, 1.0),
            "close": view(closer, near, 0.3),
            "back": view(start, start * 2 - target, 1.0)}


if __name__ == "__main__":
    main()
