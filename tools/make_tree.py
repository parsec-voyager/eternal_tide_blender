"""Make a tree map to design on in Blender: one branching piece whose limbs end in smaller trees like it, for ever
(copies_design.py says how such a map is laid out, export_map.py exports it).

    Blender -b eternal_return.blend --python tools/make_tree.py -- <out.blend> [--name nine_branches]
        [--from <a tree's .blend> --root <object> --tips <name>] [--shrink 0.4] [--alike] [--thickness 0.035]

It adds to the file it's run on (the template, whose sample torus it takes away) and saves it as <out.blend>.

- The limbs' ends are NINE's, a tree's of nine branches, or with --from another file's: its object --root is where the
  limbs start, and its objects whose names start with --tips where each ends. That file is only read.
- What grows from a limb's end is a tree as big as the limb is long: --shrink (0.4) of the whole at the longest limb's,
  and less at a shorter one's, or with --alike --shrink at every one's. It goes on the way the limb went.
- Its scaling config, tree_config, turns on auto scale to its surface and loops, and lets the drone grow past the size
  it starts at: the map has no biggest tree.
"""

import argparse
import json
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copies_design  # noqa: E402

NINE = [(-5, 0, 5), (0, 5, 5), (5, 0, 5), (0, -5, 5), (0, 0, 15), (-5, -5, 10), (5, 5, 10), (5, -5, 10), (-5, 5, 10)]
UP = Vector((0.0, 0.0, 1.0))
BARK = (0.578, 0.552, 0.503, 1.0)
CONFIG = {
    "loop": True, "loop_factor": 8.0,
    "auto_scale": True, "auto_scale_config": {"auto_scale_mesh": True, "auto_scale_split_axes": False,
                                              "auto_scale_max_distance": 0.0, "auto_scale_max_at_start": False},
    "tidal_lock": False, "tidal_lock_config": {"tidal_lock_mesh": True, "tidal_lock_split_axes": False},
    "horizon": True, "horizon_config": {"horizon_mesh": True}, "wrap": False, "min_scale": 0.125, "max_scale": 1.0}


def tips_in(path, root, names):
    """Where another file's tree has its limbs' ends, from its root (the file is only read)"""
    with bpy.data.libraries.load(path, link=True) as (theirs, ours):
        ours.objects = [name for name in theirs.objects if name == root or name.startswith(names)]
    found = {o.name: o for o in ours.objects if o is not None}
    if root not in found:
        raise SystemExit(f"{path}: no object {root}")
    scratch = bpy.data.collections.new("read")
    bpy.context.scene.collection.children.link(scratch)
    for obj in found.values():
        scratch.objects.link(obj)
    bpy.context.view_layer.update()
    back = found[root].matrix_world.inverted()
    ends = [back @ found[name].matrix_world.translation for name in sorted(found, key=copies_design.natural)
            if name != root]
    library = found[root].library
    bpy.data.collections.remove(scratch)
    bpy.data.libraries.remove(library)
    # (one left on the root is no limb's)
    longest = max((end.length for end in ends), default=0.0)
    return [end for end in ends if end.length > 1.0e-3 * longest]


def add_tree(name, ends, shrink=0.4, alike=False, thickness=0.035, at=(0.0, 0.0, 0.0)):
    """A kind of its own in the scene, its limbs' ends given: its piece's object, with the preview"""
    kind = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(kind)
    body = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    body.location = at
    bark = bpy.data.materials.new(f"{name} bark")
    bark.diffuse_color = BARK
    body.data.materials.append(bark)
    kind.objects.link(body)
    copies = bpy.data.collections.new(f"{name} copies")
    kind.children.link(copies)
    longest = max(Vector(end).length for end in ends)
    for i, end in enumerate(ends):
        end = Vector(end)
        size = shrink if alike else shrink * end.length / longest
        empty = bpy.data.objects.new(f"{name} {i + 1}", None)
        empty.empty_display_type = 'ARROWS'
        empty.empty_display_size = 0.2 * longest
        empty.rotation_mode = 'QUATERNION'
        empty.matrix_basis = (Matrix.Translation(Vector(at) + end) @ UP.rotation_difference(end).to_matrix().to_4x4()
                              @ Matrix.Diagonal((size, size, size, 1.0)))
        copies.objects.link(empty)
    bpy.context.view_layer.update()
    copies_design.add_limbs(body, thickness)
    copies_design.refresh(body)
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--name", default="nine_branches")
    parser.add_argument("--from", dest="path")
    parser.add_argument("--root", default="curve")
    parser.add_argument("--tips", default="branch")
    parser.add_argument("--shrink", type=float, default=0.4)
    parser.add_argument("--alike", action="store_true")
    parser.add_argument("--thickness", type=float, default=0.035)
    a = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ends = NINE
    if a.path is not None:
        ends = tips_in(os.path.abspath(os.path.expanduser(a.path)), a.root, a.tips)
    sample = bpy.data.objects.get("TwistedTorus.002")
    if sample is not None:
        bpy.data.objects.remove(sample)
    body = add_tree(a.name, ends, a.shrink, a.alike, a.thickness)
    config = bpy.data.texts.new("tree_config")
    config.write(json.dumps(CONFIG, indent=4))
    body["scaling_config"] = config
    # The drone in front of it, half as high as the longest limb is long, all of the tree in its view
    drone = bpy.data.objects.get("Drone")
    if drone is not None:
        longest = max(Vector(end).length for end in ends)
        drone.location = (0.0, -1.9 * longest, 0.6 * longest)
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.expanduser(a.out)), relative_remap=False)
    empties = copies_design.Kind(copies_design.kind_collection(body)).empties
    print(f"MADE {a.out}: {len(ends)} limbs, sizes {', '.join(sorted({f'{e.scale.x:.3g}' for e in empties}))}")


if __name__ == "__main__":
    main()
