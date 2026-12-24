"""Flight harness probe (tools/flight_sim.py --probe): the Drone parented, before the flight, to a Carrier that moves,
turns and (CARRIER=grow) grows as the timeline plays, as a drone riding on something animated, for Fly by the Core
(core_flight.CoreDrone.ride()) against the add-on's own flight. CARRIER in the environment: move (an empty, moved 6, -4,
3 and turned 60 degrees in 2 s), grow (the same, to 1.5 times the size), vertex (the Drone parented to a vertex of a
mesh that moves so), bone (to an armature's bone), still (an empty turned and half the size, which doesn't move, the
Drone's own scale twice the world's in it), let_go (move, and the Drone let go after a second, where it is), turn (an
empty that only turns), slow and slow_bone (an empty, or an armature's bone, that creeps along X at 6 cm/s: 1 mm a frame,
some float roundings of the drone's place when it's a thousand units out); vertex_again and bone_again (as vertex and
bone, the Drone parented to it anew after a second, where it is: another parent's inverse, as Ctrl P takes it)."""
import math
import os

import bpy
from mathutils import Matrix

CARRIER = os.environ.get("CARRIER", "move")
AGAIN = {"on": CARRIER.endswith("_again")}
KIND = CARRIER.removesuffix("_again")
SECONDS = 2.0


def setup(m):
    scene = bpy.context.scene
    data = None
    if KIND == "vertex":
        data = bpy.data.meshes.new("Carrier")
        data.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
    if KIND in ("bone", "slow_bone"):
        data = bpy.data.armatures.new("Carrier")
    carrier = bpy.data.objects.new("Carrier", data)
    scene.collection.objects.link(carrier)
    if KIND in ("bone", "slow_bone"):
        active = bpy.context.view_layer.objects.active
        bpy.context.view_layer.objects.active = carrier
        bpy.ops.object.mode_set(mode='EDIT')
        bone = data.edit_bones.new("Bone")
        bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 1.0, 0.5)
        bpy.ops.object.mode_set(mode='OBJECT')
        # (the selection as it was)
        carrier.select_set(False)
        bpy.context.view_layer.objects.active = active
    # (out of the click's way: the harness selects by name, a ray would hit the mesh)
    carrier.hide_select = True
    if KIND == "still":
        carrier.location, carrier.rotation_euler, carrier.scale = (2.0, 1.0, 0.0), (0.0, 0.0, 0.5), (0.5,) * 3
    else:
        start = scene.frame_current
        slow = KIND.startswith("slow")
        for frame, share in ((start, 0.0), (start + round(SECONDS * scene.render.fps / scene.render.fps_base), 1.0)):
            way = (0.12, 0.0, 0.0) if slow else (0.0, 0.0, 0.0) if KIND == "turn" else (6.0, -4.0, 3.0)
            carrier.location = [share * x for x in way]
            carrier.rotation_euler = (0.0, 0.0, 0.0 if slow else share * math.pi / 3.0)
            carrier.scale = (1.0 + (0.5 * share if KIND == "grow" else 0.0),) * 3
            for path in ("location", "rotation_euler", "scale"):
                carrier.keyframe_insert(data_path=path, frame=frame)
    scene.frame_set(scene.frame_current)
    bpy.context.view_layer.update()
    drone = m.drone_obj
    world = drone.matrix_world.copy()
    drone.parent = carrier
    if KIND == "vertex":
        drone.parent_type, drone.parent_vertices = 'VERTEX', (0, 0, 0)
    elif KIND in ("bone", "slow_bone"):
        drone.parent_type, drone.parent_bone = 'BONE', "Bone"
    bpy.context.view_layer.update()
    # Kept where it was: by the parent's inverse, as Blender's Object (Keep Transform) does it, or for the one that
    # doesn't move, by its own transform, which is then in a space half the world's size
    if KIND == "still":
        drone.matrix_world = world
    else:
        space = drone.matrix_world @ drone.matrix_basis.inverted()
        drone.matrix_parent_inverse = space.inverted()
    bpy.context.view_layer.update()
    off = (drone.matrix_world.translation - world.translation).length
    print(f"CARRIER {CARRIER}: parented, {off:.2g} from where it was")


def frame(t, number, m, scene):
    if KIND == "let_go" and t >= 1.0 and m.drone_obj.parent is not None:
        world = m.drone_obj.matrix_world.copy()
        m.drone_obj.parent = None
        m.drone_obj.matrix_parent_inverse = Matrix.Identity(4)
        m.drone_obj.matrix_world = world
        bpy.context.view_layer.update()
    if AGAIN["on"] and t >= 1.0:
        AGAIN["on"] = False
        drone = m.drone_obj
        world = drone.matrix_world.copy()
        drone.matrix_parent_inverse = drone.matrix_parent_inverse @ (world @ drone.matrix_basis.inverted()).inverted()
        bpy.context.view_layer.update()
        drone.matrix_world = world
        bpy.context.view_layer.update()
