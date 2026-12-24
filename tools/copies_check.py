"""The design of maps made of copies of themselves (copies_design.py) checked, on designs made up at random: several
kinds of piece that hold each other, placed, turned and sized anywhere in the scene, their copies turned every way,
some mirrored, some colored.

    Blender -b --factory-startup --python-exit-code 1 --python tools/copies_check.py -- [--seeds 20]
        [--record <folder>]

- The preview against the rules: every piece Blender draws for 3 generations is where the exported rules put one, turn,
  mirror and size included, and none's left over.
- Each limb Blender draws against its rounded cone, and a bent curve's and bare edges' thickness against theirs.
- Live: an empty moved, one added and one taken away show with nothing run.
- What the engine can't do is refused, with the name of what's at fault: a stretched copy, a kind that isn't there, a
  mesh with faces, edges without a thickness.
- --record: a design's rules and where Blender has each piece, for the engine's own test (copies_blender.json, in
  eternal_tide's vectors/engine/).
"""

import argparse
import json
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copies_design  # noqa: E402

GENERATIONS = 3
# Blender's floats, 3 generations of products of them, against the rules' numbers, as a share of the piece's size
CLOSE = 1.0e-4


def empty_file():
    # (not read_factory_settings(): it deletes the add-ons' libraries, AGENTS.md)
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)


def spun(dice):
    return Quaternion([dice.gauss(0, 1) for _ in range(4)]).normalized()


def add_kind(name, dice, held, limbs):
    """A kind anywhere in the scene, its copies' empties holding held's kinds: its piece's object"""
    kind = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(kind)
    body = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    if not limbs:
        ends = [(0.0, 0.0, 0.0), (0.1, 0.2, 1.0), (0.3, 0.0, 1.8)]
        body.data.from_pydata(ends, [(0, 1), (1, 2)], [])
        radius = body.data.attributes.new("radius", 'FLOAT', 'POINT')
        for i, r in enumerate((0.2, 0.15, 0.05)):
            radius.data[i].value = r
    size = dice.uniform(0.5, 2.0)
    place = (Matrix.Translation([dice.uniform(-6, 6) for _ in range(3)]) @ spun(dice).to_matrix().to_4x4()
             @ Matrix.Diagonal((size, size, size, 1.0)))
    body.matrix_basis = place
    kind.objects.link(body)
    material = bpy.data.materials.new(name)
    material.diffuse_color = [dice.random() for _ in range(3)] + [1.0]
    body.data.materials.append(material)
    for i, other in enumerate(held):
        empty = bpy.data.objects.new(f"{name} to {other} {i + 1}", None)
        scale = dice.uniform(0.2, 0.55)
        flip = -1.0 if dice.random() < 0.3 else 1.0
        way = Vector([dice.gauss(0, 1), dice.gauss(0, 1), dice.uniform(0.5, 2)]).normalized() * dice.uniform(1.0, 3.0)
        empty.matrix_basis = (place @ Matrix.Translation(way) @ spun(dice).to_matrix().to_4x4()
                              @ Matrix.Diagonal((flip * scale, scale, scale, 1.0)))
        if other != name:
            empty["holds"] = other
        if dice.random() < 0.3:
            empty.color = [dice.random() for _ in range(3)] + [1.0]
        # (beside the piece: refresh() gives them a collection of their own)
        kind.objects.link(empty)
    return body


def design(seed):
    """A design of 1 to 3 kinds, each holding 2 to 4 copies of any of them: its home piece's object"""
    empty_file()
    dice = random.Random(seed)
    names = [f"kind {k}" for k in range(dice.randint(1, 3))]
    bodies = []
    for k, name in enumerate(names):
        held = [dice.choice(names) for _ in range(dice.randint(2, 4))]
        # (the first holds each of the others: the map has them all)
        held[:len(names) - 1] = names[1:] if k == 0 else held[:len(names) - 1]
        bodies.append(add_kind(name, dice, held, limbs=dice.random() < 0.7))
    bpy.context.view_layer.update()
    for body in bodies:
        # (bare edges are drawn thick by the same modifier, limbs or none)
        limbs = not len(body.data.edges) or dice.random() < 0.5
        copies_design.add_limbs(body, dice.uniform(0.02, 0.1) if limbs else 0.0)
    modifier = copies_design.refresh(bodies[0])
    copies_design.socket_of(modifier, "Generations").value = GENERATIONS
    copies_design.socket_of(modifier, "Endless").value = False
    return bodies[0]


# Blender's side

def evaluated(obj):
    bpy.context.view_layer.update()
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()


def warned(obj):
    """What the preview's nodes complain of"""
    bpy.context.view_layer.update()
    found = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [warning.message for m in found.modifiers if m.type == 'NODES' for warning in m.node_warnings]


def drawn_pieces(home):
    """Each piece the preview draws: its kind's number and its place in the home piece, 4 x 4"""
    # (kept while it's read: its parts go with it)
    geometry = evaluated(home)
    cloud = geometry.instances_pointcloud()
    if cloud is None:
        return []
    count = len(cloud.points)
    places, kinds = np.empty(16 * count, np.float32), np.empty(count, np.int32)
    # (a matrix is told column by column)
    cloud.attributes["instance_transform"].data.foreach_get("value", places)
    cloud.attributes[copies_design.KIND].data.foreach_get("value", kinds)
    return list(zip(kinds.tolist(), places.reshape(count, 4, 4).transpose(0, 2, 1).astype(np.float64)))


# The rules' side

def matrix_of(copy):
    """A copy's place in its holder, 4 x 4, by the format's words alone"""
    w, x, y, z = copy["turn"]
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    if copy.get("mirror"):
        turn = turn @ np.diag([-1.0, 1.0, 1.0])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = copy["scale"] * turn, copy["position"]
    return out


def told_pieces(rules, generations):
    """Each piece the rules put within so many generations of the home piece, but for itself: its ids down from there,
    its kind's number and its place"""
    names, out = list(rules["kinds"]), []
    last = [((), rules["home"], np.eye(4))]
    for _ in range(generations):
        last = [((*ids, copy["id"]), copy["kind"], place @ matrix_of(copy))
                for ids, kind, place in last for copy in rules["kinds"][kind]["copies"]]
        out += [(ids, names.index(kind), place) for ids, kind, place in last]
    return out


def compare(home, rules, generations=GENERATIONS):
    """The two sides, each piece of one found in the other: the most a place is off, as a share of the piece's size"""
    drawn, told = drawn_pieces(home), told_pieces(rules, generations)
    assert len(drawn) == len(told), f"{len(drawn)} pieces drawn, {len(told)} told"
    most = 0.0
    for kind in range(len(rules["kinds"])):
        ours = np.array([m for k, m in drawn if k == kind]).reshape(-1, 16)
        theirs = np.array([m for _, k, m in told if k == kind]).reshape(-1, 16)
        assert len(ours) == len(theirs), f"kind {kind}: {len(ours)} pieces drawn, {len(theirs)} told"
        left = np.ones(len(ours), bool)
        for m in theirs:
            off = np.abs(ours - m).max(axis=1)
            off[~left] = np.inf
            i = int(np.argmin(off))
            left[i] = False
            # (a place's own rounding goes by how far out it is)
            size = max(np.linalg.norm(m[[0, 4, 8]]), 0.05 * np.linalg.norm(m[[3, 7, 11]]))
            most = max(most, off[i] / size)
    return most


def off_cones(body, solids):
    """How far the corners of a piece's own mesh are off its rounded cones at the most, as a share of the thickest:
    the rings round a limb's ends (a bend's corners are cut askew, so they're left to be a little out)"""
    geometry = evaluated(body)
    corners = np.array([v.co for v in geometry.mesh.vertices], np.float64)
    least = np.full(len(corners), np.inf)
    for solid in solids:
        a, b = np.array(solid["from"]), np.array(solid["to"])
        axis = b - a
        t = np.clip((corners - a) @ axis / (axis @ axis), 0.0, 1.0)
        radius = solid["radii"][0] + t * (solid["radii"][1] - solid["radii"][0])
        least = np.minimum(least, np.abs(np.linalg.norm(corners - a - t[:, None] * axis, axis=1) - radius))
    return least.max() / max(max(solid["radii"]) for solid in solids)


def refused(what, change, because):
    """A design changed for the worse, whose rules must be refused with a word about why"""
    home = design(1)
    change(home)
    bpy.context.view_layer.update()
    try:
        copies_design.rules_of(home)
    except SystemExit as error:
        assert because in str(error), f"{what}: refused for something else: {error}"
        print(f"  refused: {error}")
        return
    raise AssertionError(f"{what}: not refused")


def first_empty(home):
    return copies_design.Kind(copies_design.kind_collection(home)).empties[0]


def check_random(seeds):
    most, pieces = 0.0, 0
    for seed in seeds:
        home = design(seed)
        complaints = warned(home)
        assert not complaints, f"seed {seed}: the preview's nodes say {complaints}"
        rules = json.loads(json.dumps(copies_design.rules_of(home)))
        off = compare(home, rules)
        assert off < CLOSE, f"seed {seed}: a piece {off:.1e} of its size off"
        for name, kind in rules["kinds"].items():
            body = copies_design.Kind(bpy.data.collections[name]).body
            thick = off_cones(body, kind["solids"])
            assert thick < 0.03, f"seed {seed}: {name}'s limbs {thick:.3f} of their thickness off"
        most, pieces = max(most, off), pieces + len(drawn_pieces(home))
    print(f"  {pieces} pieces of {len(seeds)} designs where the rules put them, at most {most:.1e} of their size off")


def compare_now(home):
    bpy.context.view_layer.update()
    return compare(home, copies_design.rules_of(home))


def check_live():
    home = design(3)
    kind = copies_design.Kind(copies_design.kind_collection(home))
    empty = kind.empties[-1]
    turn = Euler((0.4, 0.1, 1.0)).to_matrix().to_4x4()
    empty.matrix_basis = empty.matrix_basis @ Matrix.Translation((0.3, -0.2, 0.5)) @ turn
    moved = compare_now(home)
    # A copy of an empty of the home's own kind, as Shift D makes it, its name the last
    added = bpy.data.objects.new(f"{home.name} to zz", None)
    added.matrix_basis = empty.matrix_basis @ Matrix.Translation((0.1, 0.4, 0.2))
    empty.users_collection[0].objects.link(added)
    more = compare_now(home)
    bpy.data.objects.remove(added)
    fewer = compare_now(home)
    assert max(moved, more, fewer) < CLOSE, (moved, more, fewer)
    print("  live: an empty moved, one added, one taken away")


def check_curve():
    """A piece of a tapering curve: a straight poly line's rings on its cones, a bent Bezier's cut as Blender cuts it"""
    for bent in (False, True):
        empty_file()
        dice = random.Random(5)
        home = add_kind("bent", dice, ["bent", "bent"], limbs=True)
        curve = bpy.data.curves.new("bent", 'CURVE')
        curve.dimensions, curve.bevel_depth, curve.resolution_u = '3D', 0.2, 12
        spline = curve.splines.new('BEZIER' if bent else 'POLY')
        points = spline.bezier_points if bent else spline.points
        points.add(2 if bent else 1)
        for i, point in enumerate(points):
            at = (0.4 * i, 0.3 * (i % 2), 1.0 * i)
            point.co = at if bent else (*at, 1.0)
            point.radius = 1.0 - 0.3 * i
            if bent:
                point.handle_left_type = point.handle_right_type = 'AUTO'
        body = bpy.data.objects.new("bent curve", curve)
        body.matrix_basis = home.matrix_basis
        collection = copies_design.kind_collection(home)
        bpy.data.objects.remove(home)
        collection.objects.link(body)
        bpy.context.view_layer.update()
        copies_design.refresh(body)
        solids = copies_design.rules_of(body)["kinds"]["bent"]["solids"]
        off = off_cones(body, solids)
        assert off < (0.05 if bent else 1.0e-4), f"a curve's rings {off:.4f} of their thickness off"
        print(f"  a {'Bezier' if bent else 'poly'} curve: {len(solids)} cones, rings {off:.1e} of its thickness off")


def check_refusals():
    def stretch(home):
        first_empty(home).matrix_basis = first_empty(home).matrix_basis @ Matrix.Diagonal((1.0, 1.0, 1.2, 1.0))

    def unknown(home):
        first_empty(home)["holds"] = "no such kind"

    def faces(home):
        home.data.clear_geometry()
        home.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])

    def bare(home):
        home.data.clear_geometry()
        home.data.from_pydata([(0, 0, 0), (1, 0, 0)], [(0, 1)], [])

    refused("a stretched copy", stretch, "stretched")
    refused("an unknown kind", unknown, "no such collection")
    refused("a mesh with faces", faces, "faces")
    refused("bare edges", bare, "radius")


def record(folder):
    """A design's rules and Blender's places of its pieces, each beside the ids that lead there: the engine's test"""
    # (the first with three kinds and a mirrored copy)
    for seed in range(1000):
        home = design(seed)
        rules = json.loads(json.dumps(copies_design.rules_of(home)))
        if len(rules["kinds"]) == 3 and any(c.get("mirror") for k in rules["kinds"].values() for c in k["copies"]):
            break
    assert compare(home, rules) < CLOSE
    drawn = drawn_pieces(home)
    rows = []
    for ids, kind, place in told_pieces(rules, GENERATIONS):
        mine = min((m for k, m in drawn if k == kind), key=lambda m: np.abs(m - place).max())
        rows.append({"ids": ids, "kind": list(rules["kinds"])[kind], "place": [float(x) for x in mine[:3].ravel()]})
    path = os.path.join(folder, "copies_blender.json")
    with open(path, "w") as f:
        json.dump({"rules": rules, "pieces": rows}, f)
    print(f"RECORDED {path}: {len(rules['kinds'])} kinds, {len(rows)} pieces")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--record")
    a = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    check_random(range(a.seeds))
    check_live()
    check_curve()
    check_refusals()
    if a.record is not None:
        record(a.record)
    print("COPIES DESIGN PASS")


if __name__ == "__main__":
    main()
