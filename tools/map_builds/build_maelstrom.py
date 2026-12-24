"""Build maelstrom.blend, a hub map for the Zero Gravity Drone add-on, from eternal_return.blend.

Usage:
    Blender -b eternal_return.blend --python build_maelstrom.py -- <output.blend>

Three zones, each built so one combination of drone features is seamless:

- Maelstrom (auto scale + loop): two arms of hexagonal gates on a conical logarithmic spiral, over a funnel grid,
  winding down into a point. Each turn of the spiral is exactly LOOP_FACTOR times smaller than the one outside it, so
  the world looks the same after the loop jump. Built as one mesh holding a single turn, with linked copies scaled by
  powers of LOOP_FACTOR.
- Gyroid (wrap + mesh-mode auto scale): a block of gyroid labyrinth, which repeats every GYROID_PERIOD along X, Y and
  Z. Wrapping by one period keeps the drone in the middle of the block, and mesh-mode auto scale shrinks it near walls.
- Corkscrew (single-axis wrap + wrap rotation): a sealed, tilted hex tunnel of discs with off-center holes that turn
  60 degrees per disc. It repeats every 6 discs along its axis, which is the wrap range.

The maelstrom's funnel floor is opaque, and the gyroid and corkscrew are under it. They aren't self-similar, so if the
maelstrom could see them, they'd jump on every loop.

The scaling configs are written as extensionless JSON files next to the .blend and loaded as Text datablocks whose
filepath points to them (relative to the .blend), like the configs in vr_drone_simple.blend.

Colors are a color attribute ("Col"), shown by the viewport's Solid shading with Color set to Attribute. Colors only
repeat with the same period as the geometry, so loops and wraps don't change them.
"""
import bpy
import bmesh
import colorsys
import math
import os
import random
import sys

import numpy as np
from mathutils import Matrix, Vector

OUTPUT_PATH = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
OUTPUT_DIR = os.path.dirname(OUTPUT_PATH)

# Maelstrom
LOOP_FACTOR = 4.0                  # how much smaller each turn of the spiral is than the one outside it
SPIRAL_B = math.log(LOOP_FACTOR) / (2 * math.pi)   # rho = e^(b * theta)
MAELSTROM_BAND = 7.5               # rho where turn 0 starts. Turn 0 spans 7.5 to 30, where gates are 0.9 to 3.6 wide.
MAELSTROM_TURNS = range(-8, 6)     # turns -8 (rho ~0.0001) to 5 (rho ~30000)
GATE_ELEVATION = math.radians(20)  # gates sit on a cone this far above the horizontal plane through the apex
FUNNEL_ELEVATION = math.radians(5)
GATES_PER_TURN = 24
GATE_SIZE = 0.12                   # gate radius, as a fraction of rho
GATE_ROLL_PER_TURN = math.radians(180)  # a multiple of 60 degrees, the hexagon's symmetry, so turns still match
FUNNEL_SPOKES = 48
FUNNEL_RINGS_PER_TURN = 4
FUNNEL_WIDTH = 0.0035              # funnel line half width, as a fraction of rho
DEBRIS_PER_TURN = 140

# Gyroid (under the funnel floor, like the corkscrew)
GYROID_PERIOD = 24.0
GYROID_CELLS = 6                   # periods per side of the block. The drone wraps within the middle one.
GYROID_RESOLUTION = 20             # voxels per period
GYROID_CENTER = Vector((0.0, 0.0, -300.0))

# Corkscrew
DISC_SPACING = 12.0
DISCS_PER_WRAP = 6                 # holes turn 60 degrees per disc, so the tunnel repeats every 6 discs
WRAP_LENGTH = DISC_SPACING * DISCS_PER_WRAP
TUNNEL_DISCS = range(-12, 13)      # 2 wrap lengths each side: the holes hide everything past the 3rd disc
TUNNEL_RADIUS = 10.0               # hexagon circumradius of the tunnel's inner wall
HOLE_OFFSET = 4.8
HOLE_RADIUS = 3.4
DISC_THICKNESS = 0.8
CORKSCREW_CENTER = Vector((250.0, -60.0, -200.0))
CORKSCREW_ROTATION_DEG = (35.0, 0.0, -40.0)


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hsv(h, s, v, a=1.0):
    """An sRGB HSV color as linear RGBA, which is what color attributes store."""
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a)


class MeshBuilder:
    """Collects parts (vertices, faces and one color per face) into one mesh with a face-corner color attribute."""

    def __init__(self):
        self.verts = []
        self.faces = []
        self.face_colors = []
        self.count = 0

    def add(self, verts, faces, colors):
        verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        self.verts.append(verts)
        self.faces.extend([[i + self.count for i in face] for face in faces])
        if len(colors) == 4 and not hasattr(colors[0], "__len__"):
            colors = [colors] * len(faces)
        self.face_colors.extend(colors)
        self.count += len(verts)

    def to_mesh(self, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(np.concatenate(self.verts).tolist(), [], self.faces)
        mesh.validate()

        # Closed parts get outward normals, which the MatCap needs to shade them right
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()

        corner_colors = np.repeat(np.asarray(self.face_colors, dtype=np.float32),
                                  [len(face) for face in self.faces], axis=0)
        attribute = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'CORNER')
        attribute.data.foreach_set("color", corner_colors.ravel())
        mesh.color_attributes.active_color = attribute
        mesh.color_attributes.render_color_index = 0
        return mesh


def transform(verts, matrix, scale, offset):
    """Scale, rotate (3x3 matrix) and move an (n, 3) list of points."""
    return (np.asarray(verts) * scale) @ np.array(matrix).T + np.asarray(offset)


def frame(tangent, up):
    """Rotation whose Y axis points along tangent and Z axis as close to up as possible."""
    tangent = tangent.normalized()
    up = (up - up.dot(tangent) * tangent).normalized()
    return Matrix((tangent.cross(up), tangent, up)).transposed()


def hex_ring(r_out, r_in, depth, sides=6):
    """A ring with a square cross-section, around the Y axis."""
    verts, faces = [], []
    for i in range(sides):
        angle = math.radians(30) + 2 * math.pi * i / sides
        for r in (r_out, r_in):
            for y in (-depth / 2, depth / 2):
                verts.append((r * math.cos(angle), y, r * math.sin(angle)))
    for i in range(sides):
        a, b = 4 * i, 4 * ((i + 1) % sides)
        faces += [(a, b, b + 1, a + 1), (a + 2, a + 3, b + 3, b + 2), (a + 1, b + 1, b + 3, a + 3), (a, a + 2, b + 2, b)]
    return verts, faces


def octahedron(r):
    verts = [(r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r)]
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    return verts, faces


def tetrahedron(r):
    verts = [(r, r, r), (r, -r, -r), (-r, r, -r), (-r, -r, r)]
    faces = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]
    return verts, faces


def cube(r):
    verts = [(x, y, z) for x in (-r, r) for y in (-r, r) for z in (-r, r)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return verts, faces


def square_tube(points, ups, widths, closed):
    """A tube with a square cross-section along a polyline, half width widths[k] at points[k]."""
    points = [Vector(p) for p in points]
    n = len(points)
    verts, faces = [], []
    for k in range(n):
        if closed:
            tangent = points[(k + 1) % n] - points[k - 1]
        else:
            tangent = points[min(k + 1, n - 1)] - points[max(k - 1, 0)]
        rotation = frame(tangent, Vector(ups[k]))
        side, up = rotation.col[0], rotation.col[2]
        for sx, su in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            verts.append(points[k] + widths[k] * (sx * side + su * up))
    for k in range(n if closed else n - 1):
        a, b = 4 * k, 4 * ((k + 1) % n)
        faces += [(a + c, a + (c + 1) % 4, b + (c + 1) % 4, b + c) for c in range(4)]
    if not closed:
        faces += [(3, 2, 1, 0), (4 * n - 4, 4 * n - 3, 4 * n - 2, 4 * n - 1)]
    return verts, faces


# --- Maelstrom ---------------------------------------------------------------------------------------------------

def cone_point(rho, theta, elevation):
    return rho * Vector((math.cos(elevation) * math.cos(theta), math.cos(elevation) * math.sin(theta), math.sin(elevation)))


def cone_up(theta, elevation):
    """The cone's normal, pointing up and in."""
    return Vector((-math.sin(elevation) * math.cos(theta), -math.sin(elevation) * math.sin(theta), math.cos(elevation)))


def arm_point(theta, arm):
    """Point on spiral arm 0 or 1 (arm 1 is arm 0 turned half a turn about Z) at angle theta along the arm."""
    return cone_point(math.exp(SPIRAL_B * theta), theta + math.pi * arm, GATE_ELEVATION)


def build_maelstrom_turn():
    """One turn of the maelstrom, for rho from 1 to LOOP_FACTOR."""
    builder = MeshBuilder()

    ring_verts, ring_faces = hex_ring(1.0, 0.86, 0.12)
    nub_verts, nub_faces = octahedron(0.07)
    for arm in (0, 1):
        for i in range(GATES_PER_TURN):
            theta = 2 * math.pi * i / GATES_PER_TURN
            rho = math.exp(SPIRAL_B * theta)
            center = arm_point(theta, arm)
            tangent = arm_point(theta + 1e-4, arm) - arm_point(theta - 1e-4, arm)
            rotation = frame(tangent, cone_up(theta + math.pi * arm, GATE_ELEVATION))
            rotation = rotation @ Matrix.Rotation(GATE_ROLL_PER_TURN * theta / (2 * math.pi), 3, 'Y')

            hue = i / GATES_PER_TURN + 0.5 * arm
            size = GATE_SIZE * rho
            builder.add(transform(ring_verts, rotation, size, center), ring_faces, hsv(hue, 0.85, 1.0))
            for corner in range(6):
                angle = math.radians(30) + 2 * math.pi * corner / 6
                nub_center = center + rotation @ Vector((math.cos(angle), 0.0, math.sin(angle))) * size
                builder.add(transform(nub_verts, rotation, size, nub_center), nub_faces, hsv(0, 0, 1.0))

    # Funnel: spokes from the apex and rings around it, on a shallower cone under the gates
    for s in range(FUNNEL_SPOKES):
        theta = 2 * math.pi * s / FUNNEL_SPOKES
        points = [cone_point(1.0, theta, FUNNEL_ELEVATION), cone_point(LOOP_FACTOR, theta, FUNNEL_ELEVATION)]
        up = cone_up(theta, FUNNEL_ELEVATION)
        verts, faces = square_tube(points, [up, up], [FUNNEL_WIDTH, FUNNEL_WIDTH * LOOP_FACTOR], closed=False)
        builder.add(verts, faces, hsv(0.75, 0.35, 0.55))
    for j in range(FUNNEL_RINGS_PER_TURN):
        rho = LOOP_FACTOR ** (j / FUNNEL_RINGS_PER_TURN)
        thetas = [2 * math.pi * k / 192 for k in range(192)]
        points = [cone_point(rho, t, FUNNEL_ELEVATION) for t in thetas]
        ups = [cone_up(t, FUNNEL_ELEVATION) for t in thetas]
        verts, faces = square_tube(points, ups, [FUNNEL_WIDTH * rho] * len(points), closed=True)
        builder.add(verts, faces, hsv(0.75, 0.35, 0.55) if j else hsv(0.83, 0.6, 0.9))

    # Opaque funnel floor, so nothing below it (the gyroid and corkscrew) shows from the maelstrom: they aren't
    # self-similar, so they'd jump on every loop. Its underside is a polar checkerboard, the ceiling of the zones below.
    segments = FUNNEL_SPOKES * 4
    bands = FUNNEL_RINGS_PER_TURN
    verts = []
    for band in range(bands + 1):
        rho = LOOP_FACTOR ** (band / bands)
        for k in range(segments):
            theta = 2 * math.pi * k / segments
            top = cone_point(rho, theta, FUNNEL_ELEVATION)
            # Thicker than the grid lines reach below the top, so they don't show through underneath
            verts += [top, top - cone_up(theta, FUNNEL_ELEVATION) * FUNNEL_WIDTH * 1.6 * rho]

    def index(band, k, bottom):
        return 2 * (band * segments + k % segments) + bottom

    faces, colors = [], []
    for band in range(bands):
        for k in range(segments):
            checker = (band + k // 4) % 2
            faces.append((index(band, k, 0), index(band, k + 1, 0), index(band + 1, k + 1, 0), index(band + 1, k, 0)))
            colors.append(hsv(0.72, 0.7, 0.07 if checker else 0.1))
            faces.append((index(band, k, 1), index(band + 1, k, 1), index(band + 1, k + 1, 1), index(band, k + 1, 1)))
            colors.append(hsv(0.5 + 0.1 * checker, 0.7, 0.9 if checker else 0.45))
    for band in (0, bands):
        for k in range(segments):
            faces.append((index(band, k, 0), index(band, k, 1), index(band, k + 1, 1), index(band, k + 1, 0)))
            colors.append(hsv(0, 0, 0.05))
    builder.add(verts, faces, colors)

    # Debris: random pieces, kept away from the gates' flight path. The same pieces repeat in every turn.
    rng = random.Random(7)
    arm_samples = np.array([arm_point(t, arm) for arm in (0, 1) for t in np.linspace(-2 * math.pi, 4 * math.pi, 900)])
    shapes = [octahedron(1.0), tetrahedron(0.6), cube(0.6)]
    placed = 0
    while placed < DEBRIS_PER_TURN:
        rho = LOOP_FACTOR ** rng.random()
        # Starts above FUNNEL_ELEVATION by more than the largest piece, so no debris pokes through the floor
        center = cone_point(rho, rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(9, 55)))
        if np.min(np.linalg.norm(arm_samples - np.array(center), axis=1)) < 0.25 * rho:
            continue
        rotation = Matrix.Rotation(rng.uniform(0, 6.3), 3, Vector((rng.random() - 0.5, rng.random() - 0.5, rng.random() - 0.5)).normalized())
        verts, faces = shapes[rng.randrange(3)]
        builder.add(transform(verts, rotation, rho * rng.uniform(0.008, 0.02), center), faces, hsv(rng.random(), 0.55, 1.0))
        placed += 1

    return builder.to_mesh("maelstrom_turn")


def build_maelstrom(collection, config_text):
    mesh = build_maelstrom_turn()
    objects = []
    for n in MAELSTROM_TURNS:
        obj = bpy.data.objects.new(f"Maelstrom{n:+d}", mesh)
        obj.scale = [MAELSTROM_BAND * LOOP_FACTOR ** n] * 3
        obj["scaling_config"] = config_text
        collection.objects.link(obj)
        objects.append(obj)
    return objects


# --- Gyroid ------------------------------------------------------------------------------------------------------

def build_gyroid(collection, config_text):
    """Mesh the gyroid sin x cos y + sin y cos z + sin z cos x > 0 with a Volume Cube and Volume to Mesh. That fills
    one of the gyroid's two labyrinths and leaves the other one open to fly through."""
    obj = bpy.data.objects.new("Gyroid", bpy.data.meshes.new("Gyroid_source"))
    collection.objects.link(obj)

    tree = bpy.data.node_groups.new("Gyroid_build", 'GeometryNodeTree')
    tree.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes, links = tree.nodes, tree.links

    def math_node(operation, a, b=None):
        node = nodes.new('ShaderNodeMath')
        node.operation = operation
        for socket, value in zip(node.inputs, (a, b)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return node.outputs[0]

    separate = nodes.new('ShaderNodeSeparateXYZ')
    links.new(nodes.new('GeometryNodeInputPosition').outputs[0], separate.inputs[0])
    x, y, z = (math_node('MULTIPLY', separate.outputs[i], 2 * math.pi / GYROID_PERIOD) for i in range(3))
    gyroid = math_node('ADD', math_node('ADD',
                                        math_node('MULTIPLY', math_node('SINE', x), math_node('COSINE', y)),
                                        math_node('MULTIPLY', math_node('SINE', y), math_node('COSINE', z))),
                       math_node('MULTIPLY', math_node('SINE', z), math_node('COSINE', x)))

    half = GYROID_PERIOD * GYROID_CELLS / 2
    volume = nodes.new('GeometryNodeVolumeCube')
    links.new(gyroid, volume.inputs['Density'])
    volume.inputs['Background'].default_value = -1.0   # closes the solid where the block ends
    volume.inputs['Min'].default_value = (-half, -half, -half)
    volume.inputs['Max'].default_value = (half, half, half)
    for axis in "XYZ":
        volume.inputs[f'Resolution {axis}'].default_value = GYROID_CELLS * GYROID_RESOLUTION + 1

    to_mesh = nodes.new('GeometryNodeVolumeToMesh')   # Resolution Mode defaults to Grid, the Volume Cube's voxels
    to_mesh.inputs['Threshold'].default_value = 0.0
    links.new(volume.outputs[0], to_mesh.inputs['Volume'])
    links.new(to_mesh.outputs[0], nodes.new('NodeGroupOutput').inputs[0])

    modifier = obj.modifiers.new("Gyroid_build", 'NODES')
    modifier.node_group = tree

    # Keep the result as a plain mesh, so nothing re-evaluates while flying
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    mesh.name = "Gyroid"
    obj.modifiers.remove(modifier)
    old_mesh = obj.data
    obj.data = mesh
    bpy.data.meshes.remove(old_mesh)
    bpy.data.node_groups.remove(tree)
    mesh.shade_smooth()

    # Color by surface direction, so the colors repeat with the gyroid
    normals = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", normals)
    normals = normals.reshape(-1, 3)
    hues = (np.arctan2(normals[:, 1], normals[:, 0]) / (2 * np.pi) + 0.35 * normals[:, 2]) % 1.0
    colors = np.array([hsv(h, 0.75, 1.0) for h in hues], dtype=np.float32)
    attribute = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    attribute.data.foreach_set("color", colors.ravel())
    mesh.color_attributes.active_color = attribute
    mesh.color_attributes.render_color_index = 0

    obj.location = GYROID_CENTER
    obj["scaling_config"] = config_text
    return obj


# --- Corkscrew ---------------------------------------------------------------------------------------------------

def hexagon_hit(origin, direction, radius):
    """Where a ray in the XZ plane, from inside a hexagon of circumradius radius, leaves it."""
    corners = [radius * np.array((math.cos(math.radians(30 + 60 * i)), math.sin(math.radians(30 + 60 * i)))) for i in range(6)]
    for i in range(6):
        a, b = corners[i], corners[(i + 1) % 6]
        edge = b - a
        det = direction[0] * -edge[1] - direction[1] * -edge[0]
        if abs(det) < 1e-12:
            continue
        rel = a - origin
        t = (rel[0] * -edge[1] - rel[1] * -edge[0]) / det
        s = (direction[0] * rel[1] - direction[1] * rel[0]) / det
        if t > 0 and -1e-9 <= s <= 1 + 1e-9:
            return origin + t * direction
    raise ValueError("ray missed the hexagon")


def build_disc(builder, y, hole_angle, hue):
    """A hexagonal disc at height y along the tunnel, with a round hole HOLE_OFFSET from the axis."""
    disc_radius = TUNNEL_RADIUS + 0.3   # reaches into the wall, so there's no seam
    center = HOLE_OFFSET * np.array((math.cos(hole_angle), math.sin(hole_angle)))

    # Rays from the hole's center: evenly spaced, plus one through each hexagon corner so the edge stays straight
    angles = [2 * math.pi * k / 48 for k in range(48)]
    for i in range(6):
        corner = disc_radius * np.array((math.cos(math.radians(30 + 60 * i)), math.sin(math.radians(30 + 60 * i))))
        angles.append(math.atan2(*(corner - center)[::-1]) % (2 * math.pi))
    angles = sorted(set(round(a, 9) for a in angles))

    rings = []   # per ray: hole edge, iris edge, disc edge, as (x, z)
    for angle in angles:
        direction = np.array((math.cos(angle), math.sin(angle)))
        rings.append((center + HOLE_RADIUS * direction, center + (HOLE_RADIUS + 0.9) * direction,
                      hexagon_hit(center, direction, disc_radius)))

    verts = []
    for points in rings:
        for x, z in points:
            for dy in (-DISC_THICKNESS / 2, DISC_THICKNESS / 2):
                verts.append((x, y + dy, z))

    # Per ray, 6 vertices: (hole, iris, edge) x (back, front)
    faces, colors = [], []
    iris = hsv(0, 0, 1.0)
    for k in range(len(rings)):
        a, b = 6 * k, 6 * ((k + 1) % len(rings))
        sector = hsv(hue, 0.8, 1.0 if k % 2 == 0 else 0.6)
        for side in (0, 1):   # back, front
            faces += [(a + side, a + 2 + side, b + 2 + side, b + side), (a + 2 + side, a + 4 + side, b + 4 + side, b + 2 + side)]
            colors += [iris, sector]
        faces += [(a, b, b + 1, a + 1), (a + 4, a + 5, b + 5, b + 4)]   # hole wall, outer rim
        colors += [hsv(hue, 0.3, 1.0), hsv(0, 0, 0.1)]
    builder.add(verts, faces, colors)


def build_tunnel_wall(builder):
    """The tunnel's hexagonal wall, with stripes that twist along with the holes."""
    y_start = TUNNEL_DISCS.start * DISC_SPACING - DISC_THICKNESS
    y_end = (TUNNEL_DISCS.stop - 1) * DISC_SPACING + DISC_THICKNESS
    rows = int(round((y_end - y_start) / 0.5))
    ys = np.linspace(y_start, y_end, rows + 1)
    columns_per_side = 8
    columns = 6 * columns_per_side

    def wall_point(radius, column):
        side, step = divmod(column, columns_per_side)
        a = math.radians(30 + 60 * side)
        b = math.radians(30 + 60 * (side + 1))
        t = step / columns_per_side
        return radius * ((1 - t) * np.array((math.cos(a), math.sin(a))) + t * np.array((math.cos(b), math.sin(b))))

    verts = []
    for radius in (TUNNEL_RADIUS, TUNNEL_RADIUS + 0.6):
        for y in ys:
            for c in range(columns):
                x, z = wall_point(radius, c)
                verts.append((x, y, z))

    def index(layer, row, column):
        return (layer * (rows + 1) + row) * columns + column % columns

    faces, colors = [], []
    for row in range(rows):
        y = (ys[row] + ys[row + 1]) / 2
        for c in range(columns):
            angle = math.atan2(*wall_point(TUNNEL_RADIUS, c + 0.5)[::-1])
            # 6 stripes around, each following the holes' helix
            phase = (6 * (angle / (2 * math.pi) - y / WRAP_LENGTH)) % 1.0
            hue = angle / (2 * math.pi) - y / WRAP_LENGTH
            faces.append((index(0, row, c), index(0, row, c + 1), index(0, row + 1, c + 1), index(0, row + 1, c)))
            colors.append(hsv(hue, 0.7, 0.9 if phase < 0.5 else 0.25))
            faces.append((index(1, row, c), index(1, row + 1, c), index(1, row + 1, c + 1), index(1, row, c + 1)))
            colors.append(hsv(hue, 0.6, 0.5 if phase < 0.5 else 0.12))
    for row in (0, rows):
        for c in range(columns):
            faces.append((index(0, row, c), index(1, row, c), index(1, row, c + 1), index(0, row, c + 1)))
            colors.append(hsv(0, 0, 0.15))
    builder.add(verts, faces, colors)


def build_corkscrew(collection, config_text):
    builder = MeshBuilder()
    build_tunnel_wall(builder)
    for k in TUNNEL_DISCS:
        build_disc(builder, k * DISC_SPACING, math.radians(60 * k), (k % DISCS_PER_WRAP) / DISCS_PER_WRAP)

    obj = bpy.data.objects.new("Corkscrew", builder.to_mesh("Corkscrew"))
    obj.location = CORKSCREW_CENTER
    obj.rotation_euler = [math.radians(a) for a in CORKSCREW_ROTATION_DEG]
    obj["scaling_config"] = config_text
    collection.objects.link(obj)
    return obj


# --- Scaling configs ---------------------------------------------------------------------------------------------

def json_number(value):
    value = float(value)
    return f"{value:.6f}" if 0 < abs(value) < 0.001 else repr(value)


def json_vector(values):
    return "[" + ", ".join(json_number(v) for v in values) + "]"


def config_json(loop=False, loop_factor=10.0, wrap=False, wrap_split_axes=False, wrap_range=(-10.0, 10.0),
                wrap_axes=(True, True, True), wrap_ranges=((-10.0, 10.0),) * 3, wrap_rotation=(0.0, 0.0, 0.0),
                wrap_pivot=None, auto_scale=False, auto_scale_mesh=False, auto_scale_split_axes=False,
                auto_scale_axes=(True, True, True), auto_scale_rotation=(0.0, 0.0, 0.0), min_scale=0.000001,
                max_scale=33000000.0):
    """A full scaling config, laid out like eternal_return/default_config.json."""
    b = lambda value: "true" if value else "false"
    pivot = "null" if wrap_pivot is None else json_vector(wrap_pivot)
    return f"""{{
    "loop": {b(loop)},
    "loop_factor": {json_number(loop_factor)},

    "wrap": {b(wrap)},
    "wrap_config": {{
        "wrap_split_axes": {b(wrap_split_axes)},
        "wrap_range": {json_vector(wrap_range)},

        "wrap_split_axes_x": {b(wrap_axes[0])},
        "wrap_range_x": {json_vector(wrap_ranges[0])},

        "wrap_split_axes_y": {b(wrap_axes[1])},
        "wrap_range_y": {json_vector(wrap_ranges[1])},

        "wrap_split_axes_z": {b(wrap_axes[2])},
        "wrap_range_z": {json_vector(wrap_ranges[2])},

        "wrap_rotation": {json_vector(wrap_rotation)},
        "wrap_pivot": {pivot}
    }},

    "auto_scale": {b(auto_scale)},
    "auto_scale_config": {{
        "auto_scale_mesh": {b(auto_scale_mesh)},
        "auto_scale_split_axes": {b(auto_scale_split_axes)},

        "auto_scale_x": {b(auto_scale_axes[0])},
        "auto_scale_y": {b(auto_scale_axes[1])},
        "auto_scale_z": {b(auto_scale_axes[2])},

        "auto_scale_rotation": {json_vector(auto_scale_rotation)}
    }},

    "min_scale": {json_number(min_scale)},
    "max_scale": {json_number(max_scale)}
}}
"""


CONFIGS = {
    # Text name: (file name, config)
    # Free flight between zones: nothing is selected, so only the scale limits matter
    "default_config": ("default_config_maelstrom", config_json()),
    # Auto scale toward the apex, and loop by one turn of the spiral whenever the drone leaves the 1/4x to 1x band
    "maelstrom_config": ("maelstrom_config", config_json(loop=True, loop_factor=LOOP_FACTOR, auto_scale=True,
                                                         min_scale=1 / LOOP_FACTOR, max_scale=1.0)),
    # Wrap one gyroid period on every axis around the block's center, and shrink toward the nearest wall
    "gyroid_config": ("gyroid_config", config_json(wrap=True, wrap_range=(-GYROID_PERIOD / 2, GYROID_PERIOD / 2),
                                                   auto_scale=True, auto_scale_mesh=True, min_scale=0.005)),
    # Wrap 6 discs along the tunnel's own Y axis only, turned like the tunnel
    "corkscrew_config": ("corkscrew_config", config_json(wrap=True, wrap_split_axes=True,
                                                         wrap_axes=(False, True, False),
                                                         wrap_ranges=((-10.0, 10.0), (-WRAP_LENGTH / 2, WRAP_LENGTH / 2), (-10.0, 10.0)),
                                                         wrap_rotation=CORKSCREW_ROTATION_DEG)),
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


# --- Scene -------------------------------------------------------------------------------------------------------

def aim_drone(location, target):
    """Put the Drone at location, turned so Drone_Camera looks at target with world Z up."""
    drone = bpy.data.objects["Drone"]
    camera = bpy.data.objects["Drone_Camera"]
    camera_in_drone = (camera.matrix_parent_inverse @ camera.matrix_basis).to_3x3().normalized()
    camera_rotation = (target - location).to_track_quat('-Z', 'Y').to_matrix()
    drone.rotation_euler = (camera_rotation @ camera_in_drone.inverted()).to_euler('XYZ')
    drone.location = location


def set_viewport_shading():
    """Solid mode with a MatCap, colored by the "Col" attribute, on a black background, in every 3D view and for
    Workbench renders."""
    shadings = [scene.display.shading for scene in bpy.data.scenes]
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                shadings.append(area.spaces[0].shading)
    for shading in shadings:
        shading.type = 'SOLID'
        shading.light = 'MATCAP'
        shading.studio_light = 'basic_bright.exr'
        shading.color_type = 'VERTEX'
        shading.background_type = 'VIEWPORT'
        shading.background_color = (0.0, 0.0, 0.0)
        # Screen-space cavity looks the same at every scale. World-space cavity has a fixed size, so it would change on
        # the maelstrom's loop jumps.
        shading.show_cavity = True
        shading.cavity_type = 'SCREEN'
        shading.show_object_outline = False
    for scene in bpy.data.scenes:
        if scene.world:
            scene.world.color = (0.0, 0.0, 0.0)


def main():
    scene = bpy.context.scene

    # The template's sample torus would sit inside the maelstrom, and its configs aren't used here
    for name in ("TwistedTorus.002",):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name])
    for name in ("loop_config", "plane_config"):
        if name in bpy.data.texts:
            bpy.data.texts.remove(bpy.data.texts[name])

    texts = write_configs()

    collections = {}
    for name in ("maelstrom", "gyroid", "corkscrew"):
        collections[name] = bpy.data.collections.new(name)
        scene.collection.children.link(collections[name])

    build_maelstrom(collections["maelstrom"], texts["maelstrom_config"])
    build_gyroid(collections["gyroid"], texts["gyroid_config"])
    build_corkscrew(collections["corkscrew"], texts["corkscrew_config"])

    # The template's own external Texts are relative to its folder. Made absolute, they still resolve after saving
    # somewhere else.
    for text in bpy.data.texts:
        if text.filepath.startswith("//"):
            text.filepath = bpy.path.abspath(text.filepath)

    set_viewport_shading()
    aim_drone(Vector((95.0, -130.0, 95.0)), Vector((0.0, 0.0, 10.0)))

    params = scene.control_settings
    print("flight_mode", params.flight_mode, "auto_deselect", params.auto_deselect, "keep_drone_at_origin", params.keep_drone_at_origin)

    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_PATH)

    # Point the Texts at their files only now, so the paths can be relative to the saved .blend
    for name, (file_name, _content) in CONFIGS.items():
        texts[name].filepath = "//" + file_name
    bpy.ops.wm.save_mainfile()

    stats = {obj.name: len(obj.data.polygons) for obj in scene.objects if obj.type == 'MESH'}
    print("SAVED", OUTPUT_PATH)
    print("faces", sum(stats[o.name] for o in collections["maelstrom"].objects[:1]), "per maelstrom turn,",
          stats["Gyroid"], "gyroid,", stats["Corkscrew"], "corkscrew")


main()
