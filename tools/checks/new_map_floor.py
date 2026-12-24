"""A map made by Tile Selected Object: is its floor drawn where the shape was, before the drone has moved? 10 s:

    Blender -b --factory-startup --addons bl_ext.user_default.eternal_return --python tools/checks/new_map_floor.py

(the add-on installed by tools/install_test.sh <profile>, Blender run with BLENDER_USER_RESOURCES=<profile>). A torus
and a monkey, each seen from its middle and from 28 away. The floor and each level's bars are pushed apart from the
drone by up to a few hundredths of the distance, so they may be off by that. Until 23 December 2026 the floor was off
by the drone's whole distance from the map, till the map's origin moved or a new floor was built.
Prints a NEW MAP FLOOR line a case, then NEW MAP FLOOR PASS or FAIL."""
import os
import sys

import bpy
from mathutils import Vector

# How far off a floor may be, as a share of the drone's distance (surface_substitution.PUSH_STEP a level)
PUSHED = 0.05


def middle(obj):
    """The middle of obj's bounding box where it's drawn, its drivers run"""
    placed = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
    return sum((placed @ Vector(corner) for corner in obj.bound_box), Vector()) / 8


def off(shape, away):
    """How far a new map's floor is from the shape it was made of, and how far it may be"""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.er.add_to_scene()
    bpy.data.objects["Drone"].location = (0.0, -away, 0.0)
    if shape == "torus":
        bpy.ops.mesh.primitive_torus_add(major_radius=3)
    else:
        bpy.ops.mesh.primitive_monkey_add(size=4)
    bpy.context.view_layer.update()
    wanted = middle(bpy.context.object)
    bpy.ops.er.tile_object('EXEC_DEFAULT', tiles=200)
    bpy.context.view_layer.update()
    floor = next(obj for obj in bpy.data.objects if obj.name.endswith(".floor"))
    # (the map's tiles are laid over the shape: a monkey's middle moves by a tenth or so)
    return (middle(floor) - wanted).length, 0.2 + PUSHED * away


def main():
    passed = True
    for shape in ("torus", "monkey"):
        for away in (0.0, 28.0):
            found, allowed = off(shape, away)
            passed &= found <= allowed
            print(f"NEW MAP FLOOR {shape}, the drone {away:g} away: {found:.3f} off (at most {allowed:.3f})")
    print("NEW MAP FLOOR", "PASS" if passed else "FAIL")
    sys.stdout.flush()
    os._exit(0 if passed else 1)


main()
