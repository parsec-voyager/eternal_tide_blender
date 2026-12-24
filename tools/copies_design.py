"""Maps made of copies of themselves (trees, a forest), designed in Blender: what a kind of piece is there, the
preview of a few generations, and the rules read for the export (export_map.py's copies_of(); the engine's
copies/rules.rs has their format, the Godot host's ErCopies flies and draws them).

A kind of piece is a collection, by its name. In it:
- One object that isn't an empty, the piece itself: where it is and how it's turned are the piece's own axes (its size
  too, one for all three). What the piece is made of is thick lines, the engine's rounded cones: a curve object with a
  bevel (its depth times each point's radius, Alt S), or a mesh of bare edges with a "radius" at each point, or neither,
  with limbs alone:
- Limbs, a modifier: a straight limb from the piece's origin to each of its copies, live. Thickness is a limb's radius
  where it starts as a share of its length; at its end it's as thick as what goes on from there.
- An empty for each smaller copy (in a collection of their own inside the kind's: "<kind> copies"). Its place, turn,
  mirror (a scale under 0) and size are the copy's, read whole: a turn round the branch counts. It holds the same kind
  again, or what its property "holds" says: a kind's name, or several with commas, one of them picked by the seed at
  every piece. Its color in the viewport (Object Properties, Viewport Display), if it isn't white, is that of what it
  holds. Its name is the copy's for good: the seed's picks go by it.

The map is told from one kind's piece, its home, which has a second modifier, Copies: how many generations of copies the
preview draws (never exported), the seed, and whether the map is endless (the home piece is itself a copy in a bigger
one, and so on up for ever). The preview is live: an empty moved, turned, added or taken away shows at once. What
refresh() writes into it: which kinds there are, what each empty "holds", and how thick another kind's limbs start.
Where the seed picks, the preview picks too, but not alike: the game's trees come out in other places.

    Blender -b <map.blend> --python tools/copies_design.py -- refresh [<home object>] [--out <other.blend>]
Writes the preview anew, after a "holds" or a kind has changed, and saves the file (or another). In an open Blender:
refresh(bpy.data.objects["<home object>"]) from its Python console or the bridge.
"""

import math
import os
import re
import sys

import bpy
import numpy as np

LIMBS, COPIES = "Limbs", "Copies"
# What a node group of ours is (its custom property ROLE)
ROLE = "copies_role"
HOLDS = "holds"
RADIUS = "radius"
SIDES = 12
# A copy whose axes are further from square, or its three sizes from one, is refused (the engine has even sizes only)
UNEVEN = 1.0e-4
# Digits kept: Blender's places are floats of 7, and the engine takes the file's numbers as exact
DIGITS = 7


def natural(name):
    """Blender's order of names (Collection Info's separate children): numbers by their size, no difference by case"""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", name.lower()) if part]


class Kind:
    """A kind of piece: its collection, the piece's object, and its copies' empties in Blender's order of names"""

    def __init__(self, collection):
        self.collection, self.name = collection, collection.name
        bodies = [o for o in collection.objects if o.type != 'EMPTY']
        if len(bodies) != 1:
            found = ", ".join(o.name for o in bodies) or "none"
            raise SystemExit(f"{self.name}: a kind has one object that isn't an empty, the piece itself, not {found}")
        self.body = bodies[0]
        # (a collection inside with objects of its own that aren't empties is another kind's)
        inside = [c for c in collection.children if all(o.type == 'EMPTY' for o in c.objects)]
        empties = [o for c in [collection, *inside] for o in c.objects if o.type == 'EMPTY']
        self.empties = sorted(empties, key=lambda o: natural(o.name))

    def holds(self, empty):
        """The names of the kinds an empty may hold"""
        value = empty.get(HOLDS)
        if value is None or value == "":
            return [self.name]
        if isinstance(value, bpy.types.Collection):
            return [value.name]
        names = [name.strip() for name in str(value).split(",") if name.strip()]
        for name in names:
            if name not in bpy.data.collections:
                raise SystemExit(f"{empty.name}: holds {name!r}, and there's no such collection")
        return names

    def places(self):
        """Each copy's place in the piece's axes, 4 x 4, by its empty's name"""
        out = np.linalg.inv(world_matrix(self.body))
        return {empty.name: out @ world_matrix(empty) for empty in self.empties}

    def thickness(self):
        """Its limbs' (their radius at their start as a share of their length), 0 without the modifier"""
        modifier = modifier_of(self.body, LIMBS)
        return max(0.0, float(value_of(modifier, "Thickness"))) if modifier is not None else 0.0

    def thickest(self):
        """The radius its thickest limb starts with, in its own units"""
        places = self.places().values()
        return self.thickness() * max((float(np.linalg.norm(m[:3, 3])) for m in places), default=0.0)


def world_matrix(obj):
    if obj.name not in bpy.context.view_layer.objects:
        raise SystemExit(f"{obj.name}: its collection is left out of the view layer, so Blender doesn't place it")
    return np.array([list(row) for row in obj.matrix_world], np.float64)


def kind_collection(body):
    """The collection a piece's object is the piece of"""
    found = [c for c in bpy.data.collections if body.name in c.objects]
    if len(found) != 1:
        raise SystemExit(f"{body.name}: a piece is in one collection, its kind, not in {len(found)}")
    return found[0]


def modifier_of(obj, role):
    return next((m for m in obj.modifiers if m.type == 'NODES' and m.node_group is not None
                 and m.node_group.get(ROLE) == role), None)


def socket_of(modifier, name):
    item = next(i for i in modifier.node_group.interface.items_tree
                if i.item_type == 'SOCKET' and i.in_out == 'INPUT' and i.name == name)
    return getattr(modifier.properties.inputs, item.identifier)


def value_of(modifier, name):
    return socket_of(modifier, name).value


def is_home(obj):
    return modifier_of(obj, COPIES) is not None


def kinds_from(home):
    """The home piece's kind and all it holds, however far down, by name, the home's first"""
    out, waiting = {}, [kind_collection(home).name]
    while waiting:
        name = waiting.pop(0)
        if name not in out:
            out[name] = kind = Kind(bpy.data.collections[name])
            waiting += [held for empty in kind.empties for held in kind.holds(empty)]
    return out


# The rules

def tidy(x):
    """A number to DIGITS, so that a size of 0.4 is written as one, not as the float nearest to it"""
    return float(f"{float(x):.{DIGITS}g}")


def tidy_place(v, size):
    """A place to DIGITS of the size of what it's in"""
    step = 10.0 ** (math.ceil(math.log10(max(size, 1.0e-30))) - DIGITS)
    return [tidy(round(float(x) / step) * step) if abs(x) > step else 0.0 for x in v]


def turn_of(m):
    """A rotation matrix's quaternion, w first"""
    # The largest of the four parts from the diagonal, the rest over it
    parts = np.array([1.0 + m[0, 0] + m[1, 1] + m[2, 2], 1.0 + m[0, 0] - m[1, 1] - m[2, 2],
                      1.0 - m[0, 0] + m[1, 1] - m[2, 2], 1.0 - m[0, 0] - m[1, 1] + m[2, 2]])
    table = np.array([[parts[0], m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]],
                      [m[2, 1] - m[1, 2], parts[1], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]],
                      [m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], parts[2], m[1, 2] + m[2, 1]],
                      [m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], parts[3]]])
    q = table[int(np.argmax(parts))]
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def srgb(color):
    return [round(float(min(max(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055, 0.0), 1.0)), 4)
            for c in list(color)[:3]]


def material_color(material):
    return srgb(material.diffuse_color) if material is not None else None


def copy_of(name, m, size, kinds, empty):
    """A copy as the rules have it: a point x of it is at position + scale turn x in its holder, x mirrored in its
    own X first with "mirror" on"""
    axes = m[:3, :3]
    determinant = float(np.linalg.det(axes))
    scale = abs(determinant) ** (1 / 3)
    square = axes.T @ axes / scale ** 2 if scale > 0 else np.zeros((3, 3))
    if np.abs(square - np.eye(3)).max() > UNEVEN:
        raise SystemExit(f"{name}: stretched or skewed: a copy has one size for all three axes")
    rotation = axes / scale
    mirror = determinant < 0
    if mirror:
        rotation = rotation @ np.diag([-1.0, 1.0, 1.0])
    out = {"id": re.sub(r"[/:]", " ", name), "kind": kinds[0] if len(kinds) == 1 else kinds,
           "position": tidy_place(m[:3, 3], size), "turn": [round(float(q), 12) for q in turn_of(rotation)]}
    if mirror:
        out["mirror"] = True
    out["scale"] = tidy(scale)
    if tuple(empty.color)[:3] != (1.0, 1.0, 1.0):
        out["color"] = srgb(empty.color)
    return out


def cone(a, b, radii, color=None):
    out = {"from": [tidy(x) for x in a], "to": [tidy(x) for x in b], "radii": [tidy(r) for r in radii]}
    if color is not None:
        out["color"] = color
    return out


def spline_points(spline, depth):
    """A spline's points and their radii, a Bezier's curve cut as Blender cuts it (its Resolution U)"""
    if spline.type == 'POLY':
        points = [(np.array(p.co[:3]), depth * p.radius) for p in spline.points]
    elif spline.type == 'BEZIER':
        from mathutils.geometry import interpolate_bezier
        ends = list(spline.bezier_points)
        pairs = list(zip(ends, ends[1:] + ends[:1]))[:None if spline.use_cyclic_u else -1]
        points = [(np.array(ends[0].co), depth * ends[0].radius)]
        for a, b in pairs:
            steps = spline.resolution_u
            straight = a.handle_right_type == 'VECTOR' and b.handle_left_type == 'VECTOR'
            between = [a.co, b.co]
            if not straight:
                between = interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, steps + 1)
            for i, at in list(enumerate(between))[1:]:
                share = i / (len(between) - 1)
                points.append((np.array(at), depth * (a.radius + share * (b.radius - a.radius))))
        return points
    else:
        raise SystemExit("a NURBS curve: make it a poly or a Bezier one (Curve, Set Spline Type)")
    return points + points[:1] if spline.use_cyclic_u else points


def body_solids(body):
    """What a piece's own object is made of, as rounded cones"""
    if body.type == 'CURVE':
        solids = []
        for spline in body.data.splines:
            points = spline_points(spline, body.data.bevel_depth)
            material = body.data.materials[spline.material_index] if spline.material_index < len(body.data.materials) \
                else None
            color = material_color(material) if material not in (None, body.active_material) else None
            solids += [cone(a, b, (ra, rb), color) for (a, ra), (b, rb) in zip(points, points[1:]) if ra > 0 or rb > 0]
        if body.data.splines and not solids:
            raise SystemExit(f"{body.name}: a curve without thickness (Bevel, Depth)")
        return solids
    if body.type != 'MESH':
        raise SystemExit(f"{body.name}: a piece is a curve or a mesh of edges, not {body.type.lower()}")
    if len(body.data.polygons):
        raise SystemExit(f"{body.name}: a mesh with faces: the engine's pieces are of thick lines, so far (a curve "
                         f'with a bevel, or edges with a "{RADIUS}" at each point)')
    if not len(body.data.edges):
        return []
    radius = body.data.attributes.get(RADIUS)
    if radius is None or radius.domain != 'POINT' or radius.data_type != 'FLOAT':
        raise SystemExit(f'{body.name}: edges without a "{RADIUS}" (an attribute: a float at each point)')
    at = [np.array(v.co) for v in body.data.vertices]
    return [cone(at[a], at[b], (radius.data[a].value, radius.data[b].value)) for a, b in
            (edge.vertices for edge in body.data.edges)]


def limb_ends(kind, kinds):
    """Each limb's end and its radii, by its empty's name: as thick at its start as its length says, and at its end as
    the thickest limb of what goes on there (of a kind with none: as this piece's own, that much smaller)"""
    thickness = kind.thickness()
    if thickness <= 0.0:
        return {}
    out, places = {}, kind.places()
    for empty in kind.empties:
        m = places[empty.name]
        size = abs(float(np.linalg.det(m[:3, :3]))) ** (1 / 3)
        ends = max(kinds[held].thickest() or kind.thickest() for held in kind.holds(empty))
        far = float(np.linalg.norm(m[:3, 3]))
        if far > 0.0:
            out[empty.name] = (m[:3, 3], (thickness * far, size * ends))
    return out


def rules_of(home):
    """The map's rules as the engine reads them (copies/rules.rs), from its home piece's object"""
    kinds = kinds_from(home)
    modifier = modifier_of(home, COPIES)
    out = {}
    for name, kind in kinds.items():
        places = kind.places()
        size = max((float(np.abs(m[:3, 3]).max()) for m in places.values()), default=1.0) or 1.0
        limbs = [cone((0.0, 0.0, 0.0), tidy_place(end, size), radii) for end, radii in limb_ends(kind, kinds).values()]
        told = {"solids": body_solids(kind.body) + limbs,
                "copies": [copy_of(empty.name, places[empty.name], size, kind.holds(empty), empty)
                           for empty in kind.empties]}
        color = material_color(kind.body.active_material)
        if color is not None:
            told["color"] = color
        out[name] = told
    return {"kinds": out, "home": next(iter(kinds)), "endless": bool(value_of(modifier, "Endless")),
            "seed": int(value_of(modifier, "Seed"))}


# The preview

class Tree:
    """A node group being written: new() adds a node, its inputs by name from another node's output or a value"""

    def __init__(self, name, role):
        self.group = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, 'GeometryNodeTree')
        self.group[ROLE] = role
        self.group.nodes.clear()
        self.count = 0

    def interface(self, inputs):
        """Its inputs (name, type, settings), kept as they are in a group that has them, for its modifiers' values"""
        sockets = self.group.interface
        had = {(i.in_out, i.name) for i in sockets.items_tree if i.item_type == 'SOCKET'}
        for name, kind, settings in [("Geometry", 'NodeSocketGeometry', {}), *inputs]:
            if ('INPUT', name) not in had:
                socket = sockets.new_socket(name, in_out='INPUT', socket_type=kind)
                for key, value in settings.items():
                    setattr(socket, key, value)
        if ('OUTPUT', "Geometry") not in had:
            sockets.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        self.inputs = self.new('NodeGroupInput')

    def new(self, kind, settings=None, **inputs):
        node = self.group.nodes.new(kind)
        # Left to right as they're written, 12 to a column
        node.location = (220 * (self.count // 12), -160 * (self.count % 12))
        self.count += 1
        for key, value in (settings or {}).items():
            setattr(node, key, value)
        for name, value in inputs.items():
            self.put(node, name.replace("_", " "), value)
        return node

    def put(self, node, name, value):
        """An input given: by its name, or its number among the ones in use ("0", "1", ...)"""
        used = [s for s in node.inputs if s.enabled and not s.is_unavailable]
        socket = used[int(name)] if name.isdigit() else next(s for s in used if s.name == name)
        if isinstance(value, bpy.types.NodeSocket):
            self.group.links.new(value, socket)
        elif isinstance(value, bpy.types.Node):
            self.group.links.new(out(value), socket)
        else:
            socket.default_value = value

    def switch(self, kind, on, no, yes):
        """yes where on, else no (either None for nothing)"""
        values = {k: v for k, v in (("0", on), ("1", no), ("2", yes)) if v is not None}
        return self.new('GeometryNodeSwitch', {"input_type": kind}, **values)

    def compare(self, kind, operation, a, b):
        return self.new('FunctionNodeCompare', {"data_type": kind, "operation": operation}, A=a, B=b)

    def math(self, operation, *values):
        return self.new('ShaderNodeMath', {"operation": operation}, **{str(i): v for i, v in enumerate(values)})

    def named(self, name, kind):
        return out(self.new('GeometryNodeInputNamedAttribute', {"data_type": kind}, Name=name), "Attribute")

    def store(self, geometry, name, kind, domain, value):
        return self.new('GeometryNodeStoreNamedAttribute', {"data_type": kind, "domain": domain}, Geometry=geometry,
                        Name=name, Value=value)

    def join(self, geometries):
        node = self.new('GeometryNodeJoinGeometry')
        for geometry in geometries:
            self.group.links.new(geometry if isinstance(geometry, bpy.types.NodeSocket) else out(geometry),
                                 node.inputs[0])
        return node

    def finish(self, geometry):
        self.new('NodeGroupOutput', Geometry=geometry)
        return self.group


def out(node, name=None):
    used = [s for s in node.outputs if s.enabled and not s.is_unavailable]
    return used[0] if name is None else next(s for s in used if s.name == name)


AT, RANK, MATRIX, KIND = "copies_at", "copies_rank", "copies_matrix", "copies_kind"


def tips(tree, kind, frame=None):
    """A point for each of a kind's empties, in Blender's order of their names, with its place in the piece's axes
    (AT). frame: the piece's place where the empties' are told from, if it isn't there"""
    empties = tree.new('GeometryNodeCollectionInfo', {"transform_space": 'RELATIVE'},
                       Collection=copies_collection(kind), Separate_Children=True, Reset_Children=False)
    at = out(tree.new('GeometryNodeInstanceTransform'))
    if frame is not None:
        back = out(tree.new('FunctionNodeInvertMatrix', Matrix=frame), "Matrix")
        at = tree.new('FunctionNodeMatrixMultiply', **{"0": back, "1": at})
    stored = tree.store(empties, AT, 'FLOAT4X4', 'INSTANCE', at)
    ranked = tree.store(stored, RANK, 'INT', 'INSTANCE', tree.new('GeometryNodeInputIndex'))
    return tree.new('GeometryNodeInstancesToPoints', Instances=ranked)


def copies_collection(kind):
    """The collection of a kind's empties alone, made if they're in the kind's own"""
    inside = [c for c in kind.collection.children if all(o.type == 'EMPTY' for o in c.objects)]
    if not inside:
        inside = [bpy.data.collections.new(f"{kind.name} copies")]
        kind.collection.children.link(inside[0])
    for empty in kind.empties:
        for collection in list(empty.users_collection):
            if collection is not inside[0]:
                collection.objects.unlink(empty)
        if empty.name not in inside[0].objects:
            inside[0].objects.link(empty)
    return inside[0]


def limbs_tree(name):
    """The Limbs modifier's node group of a kind, with its inputs and nothing in it yet"""
    tree = Tree(f"{LIMBS}: {name}", LIMBS)
    tree.interface([
        ("Thickness", 'NodeSocketFloat', {
            "default_value": 0.035, "min_value": 0.0, "max_value": 0.5, "subtype": 'FACTOR',
            "description": "A limb's radius where it starts, as a share of its length (0: no limbs)"}),
        ("Material", 'NodeSocketMaterial', {"description": "The limbs' (in the game: the piece's viewport color)"})])
    return tree


def add_limbs(body, thickness):
    """A piece given limbs to its copies (drawn once its map's refresh() has written them)"""
    modifier = give_modifier(body, LIMBS, limbs_tree(kind_collection(body).name).group)
    socket_of(modifier, "Thickness").value = thickness
    socket_of(modifier, "Material").value = body.active_material


def limbs_group(kind, kinds):
    """The Limbs modifier's nodes: a limb to each empty, and bare edges with a "radius" made thick"""
    tree = limbs_tree(kind.name)
    thickness, material = out(tree.inputs, "Thickness"), out(tree.inputs, "Material")
    points = tips(tree, kind)
    at = tree.named(AT, 'FLOAT4X4')
    end = out(tree.new('FunctionNodeSeparateTransform', Transform=at), "Translation")
    far = out(tree.new('ShaderNodeVectorMath', {"operation": 'LENGTH'}, Vector=end), "Value")
    determinant = tree.math('ABSOLUTE', tree.new('FunctionNodeMatrixDeterminant', Matrix=at))
    size = tree.math('POWER', determinant, 1 / 3)
    farthest = tree.new('GeometryNodeAttributeStatistic', {"domain": 'POINT'}, Geometry=points, Attribute=far)
    farthest = out(farthest, "Max")
    own = tree.math('MULTIPLY', farthest, thickness)
    # How thick what each empty holds starts: its own kind's live, another's as it was when this was written
    ends = own
    rows = [[held for held in kind.holds(empty) if held != kind.name and kinds[held].thickest() > 0.0]
            for empty in kind.empties]
    if any(rows):
        table = tree.new('GeometryNodeIndexSwitch', {"data_type": 'FLOAT'}, Index=tree.named(RANK, 'INT'))
        while len(table.index_switch_items) < len(rows):
            table.index_switch_items.new()
        for i, (empty, others) in enumerate(zip(kind.empties, rows)):
            thickest = max((kinds[held].thickest() for held in others), default=0.0)
            alone = others and len(others) == len(kind.holds(empty))
            tree.put(table, str(i + 1), thickest if alone else tree.math('MAXIMUM', own, thickest))
        added = tree.compare('INT', 'GREATER_EQUAL', tree.named(RANK, 'INT'), len(rows))
        ends = tree.switch('FLOAT', added, table, own)
    line = tree.new('GeometryNodeCurvePrimitiveLine')
    lines = tree.new('GeometryNodeRealizeInstances',
                     Geometry=tree.new('GeometryNodeInstanceOnPoints', Points=points, Instance=line))
    last = tree.new('GeometryNodeCurveEndpointSelection', Start_Size=0, End_Size=1)
    placed = tree.new('GeometryNodeSetPosition', Geometry=lines, Position=tree.new(
        'ShaderNodeVectorMath', {"operation": 'SCALE'}, Vector=end, Scale=last))
    radius = tree.switch('FLOAT', last, tree.math('MULTIPLY', far, thickness), tree.math('MULTIPLY', size, ends))
    circle = out(tree.new('GeometryNodeCurvePrimitiveCircle', Resolution=SIDES, Radius=1.0), "Curve")
    limbs = tree.new('GeometryNodeCurveToMesh', Curve=placed, Profile_Curve=circle, Scale=radius, Fill_Caps=True)
    limbs = tree.new('GeometryNodeSetMaterial', Geometry=limbs, Material=material)
    limbs = tree.switch('GEOMETRY', tree.compare('FLOAT', 'GREATER_THAN', thickness, 0.0), None, limbs)
    # The piece's own: bare edges thick, the rest (a curve's bevel) as it is
    bare = tree.compare('INT', 'EQUAL', tree.new('GeometryNodeInputMeshEdgeNeighbors'), 0)
    parts = tree.new('GeometryNodeSeparateGeometry', {"domain": 'EDGE'}, Geometry=out(tree.inputs, "Geometry"),
                     Selection=bare)
    thick = tree.new('GeometryNodeCurveToMesh', Curve=tree.new('GeometryNodeMeshToCurve', Mesh=out(parts, "Selection")),
                     Profile_Curve=circle, Scale=tree.named(RADIUS, 'FLOAT'), Fill_Caps=True)
    thick = tree.new('GeometryNodeSetMaterial', Geometry=thick, Material=material)
    return tree.finish(tree.join([out(parts, "Inverted"), thick, limbs]))


def copies_group(home, kinds):
    """The Copies modifier's nodes: from the home piece, Generations times over, each piece's copies"""
    names = list(kinds)
    tree = Tree(f"{COPIES}: {names[0]}", COPIES)
    tree.interface([
        ("Generations", 'NodeSocketInt', {"default_value": 3, "min_value": 0, "max_value": 10,
                                          "description": "How many the preview draws (never exported)"}),
        ("Seed", 'NodeSocketInt', {
            "default_value": 1, "min_value": 0,
            "description": "What's picked, where an empty holds one of several kinds, and an endless map's climb"}),
        ("Endless", 'NodeSocketBool', {
            "default_value": True,
            "description": "In the game: the home piece is a copy in a bigger one, and so on up for ever"})])
    seed = out(tree.inputs, "Seed")
    bodies, points = [], []
    for name, kind in kinds.items():
        frame = None
        body = out(tree.inputs, "Geometry")
        if kind.body is not home:
            frame = out(tree.new('GeometryNodeObjectInfo', {"transform_space": 'RELATIVE'}, Object=kind.body),
                        "Transform")
            body = tree.new('GeometryNodeObjectInfo', {"transform_space": 'ORIGINAL'}, Object=kind.body)
            body = out(body, "Geometry")
        bodies.append(body)
        points.append(tips(tree, kind, frame) if kind.empties else None)
    first = tree.new('GeometryNodePoints', Count=1)
    first = tree.store(first, MATRIX, 'FLOAT4X4', 'POINT', tree.new('FunctionNodeCombineTransform'))
    first = tree.store(first, KIND, 'INT', 'POINT', 0)
    # The generations: the last one's points, and all of them so far
    begin, end = tree.new('GeometryNodeRepeatInput'), tree.new('GeometryNodeRepeatOutput')
    begin.pair_with_output(end)
    end.repeat_items.clear()
    end.repeat_items.new('GEOMETRY', "Last")
    end.repeat_items.new('GEOMETRY', "All")
    tree.put(begin, "Iterations", out(tree.inputs, "Generations"))
    tree.put(begin, "Last", first)
    last, round_ = out(begin, "Last"), out(begin, "Iteration")
    # (each generation's picks are of their own)
    dice = tree.math('ADD', tree.math('MULTIPLY', seed, 101.0), round_)
    grown = []
    for k, (name, kind) in enumerate(kinds.items()):
        if points[k] is None:
            continue
        here = tree.compare('INT', 'EQUAL', tree.named(KIND, 'INT'), k)
        copies = tree.new('GeometryNodeRealizeInstances', Geometry=tree.new(
            'GeometryNodeInstanceOnPoints', Points=last, Selection=here, Instance=points[k]))
        moved = tree.new('FunctionNodeMatrixMultiply', **{"0": tree.named(MATRIX, 'FLOAT4X4'),
                                                          "1": tree.named(AT, 'FLOAT4X4')})
        copies = tree.store(copies, MATRIX, 'FLOAT4X4', 'POINT', moved)
        grown.append(tree.store(copies, KIND, 'INT', 'POINT', held_kind(tree, kind, names, k, dice)))
    grown = tree.join(grown)
    tree.put(end, "Last", grown)
    tree.put(end, "All", tree.join([out(begin, "All"), grown]))
    everything = out(end, "All")
    drawn = [out(tree.inputs, "Geometry")]
    for k, body in enumerate(bodies):
        here = tree.compare('INT', 'EQUAL', tree.named(KIND, 'INT'), k)
        pieces = tree.new('GeometryNodeInstanceOnPoints', Points=everything, Selection=here, Instance=body)
        drawn.append(tree.new('GeometryNodeSetInstanceTransform', Instances=pieces,
                              Transform=tree.named(MATRIX, 'FLOAT4X4')))
    return tree.finish(tree.join(drawn))


def held_kind(tree, kind, names, own, dice):
    """Which kind a copy holds, by its empty's rank among them (one added since: its own kind)"""
    rows = [[names.index(held) for held in kind.holds(empty)] for empty in kind.empties]
    if all(row == [own] for row in rows):
        return own
    table = tree.new('GeometryNodeIndexSwitch', {"data_type": 'INT'}, Index=tree.named(RANK, 'INT'))
    while len(table.index_switch_items) < len(rows):
        table.index_switch_items.new()
    picks = {}
    for i, row in enumerate(rows):
        if len(row) > 1 and tuple(row) not in picks:
            pick = tree.new('GeometryNodeIndexSwitch', {"data_type": 'INT'}, Index=tree.new(
                'FunctionNodeRandomValue', {"data_type": 'INT'}, Min=0, Max=len(row) - 1, Seed=dice))
            while len(pick.index_switch_items) < len(row):
                pick.index_switch_items.new()
            for j, held in enumerate(row):
                tree.put(pick, str(j + 1), held)
            picks[tuple(row)] = pick
        tree.put(table, str(i + 1), picks[tuple(row)] if len(row) > 1 else row[0])
    added = tree.compare('INT', 'GREATER_EQUAL', tree.named(RANK, 'INT'), len(rows))
    return tree.switch('INT', added, table, own)


def give_modifier(obj, role, group):
    modifier = modifier_of(obj, role) or obj.modifiers.new(role, 'NODES')
    modifier.node_group = group
    return modifier


def refresh(home):
    """The home piece's preview written anew, and the limbs of its kinds that have them"""
    kinds = kinds_from(home)
    for kind in kinds.values():
        copies_collection(kind)
    for kind in kinds.values():
        if modifier_of(kind.body, LIMBS) is not None:
            limbs_group(kind, kinds)
    return give_modifier(home, COPIES, copies_group(home, kinds))


def homes():
    return [o for o in bpy.data.objects if is_home(o)]


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not arguments or arguments[0] != "refresh":
        raise SystemExit("copies_design.py -- refresh [<home object>] [--out <other.blend>]")
    path = bpy.data.filepath
    if "--out" in arguments:
        i = arguments.index("--out")
        path = os.path.abspath(os.path.expanduser(arguments[i + 1]))
        del arguments[i:i + 2]
    found = [bpy.data.objects[arguments[1]]] if len(arguments) > 1 else homes()
    if not found:
        raise SystemExit("no home piece (an object with the Copies modifier): name one")
    for home in found:
        refresh(home)
        print(f"PREVIEW {home.name}: {', '.join(kinds_from(home))}")
    bpy.ops.wm.save_as_mainfile(filepath=path)


if __name__ == "__main__":
    main()
