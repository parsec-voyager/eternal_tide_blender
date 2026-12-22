"""Small maps to fly where there's no ~/blender_tests (a cloud machine): the add-on's own kinds, made by its own code in
a few seconds, for tools/core_flight_check.py's map flights.

    Blender -b --factory-startup --python tools/make_test_maps.py -- <folder>

It writes <folder>/sphere/sphere_cube.blend (a sphere map, no planet), <folder>/darb_surface/darb_torus.blend (a torus
made endless by Tile Selected Object, its own faces) and <folder>/mandelbrot/mandelbrot_exact.blend, the places
core_flight_check.py reads with TEST_MAPS=<folder>. They fly as the maps of ~/blender_tests do, not the same numbers:
compare flights over one set of maps. Blender needs PySDL2 and the core's wheel to be found (the add-on's own wheels).
"""
import os
import sys

import bpy
from mathutils import Matrix, Vector

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

FOLDER = os.path.abspath(sys.argv[sys.argv.index("--") + 1])


def fresh_scene():
    """An empty scene with the drone in it"""
    bpy.ops.wm.read_factory_settings()
    import eternal_return
    if not hasattr(bpy.types.Scene, "control_settings"):
        eternal_return.register()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.er.add_to_scene()
    bpy.context.scene.drone_physics.gravity = 0.0
    return bpy.context.scene


def config(obj, name, settings):
    """obj given a scaling config of its own (scaling_settings.py): settings, "name = value" lines or JSON"""
    text = bpy.data.texts.new(name)
    text.write(settings)
    obj["scaling_config"] = text


def aim(place, at):
    """The drone put with its camera at place, looking at at"""
    drone, camera = bpy.data.objects["Drone"], bpy.data.objects["Drone_Camera"]
    bpy.context.view_layer.update()
    held = drone.matrix_world.inverted() @ camera.matrix_world
    turn = (Vector(at) - Vector(place)).to_track_quat('-Z', 'Y').to_matrix().to_4x4()
    drone.matrix_world = Matrix.Translation(place) @ turn @ held.inverted()


def save(*path):
    path = os.path.join(FOLDER, *path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print("MAP", path)


def make_sphere():
    """The globe, a meter across, the drone 3 m off it"""
    from eternal_return import designs, tiling
    scene = fresh_scene()
    obj = bpy.data.objects.new("Sphere", None)
    scene.collection.objects.link(obj)
    world = tiling._native.SphereWorld("0 1 0 0", 1.0)
    obj["sphere"] = {"rho": 1.0, "motif": "sierpinski", "auto_resolution": False}
    obj["sphere_state"] = world.text()
    config(obj, "Sphere config", designs.scaling_config(2))
    aim((3.0, 0.4, 0.8), (0.0, 0.0, 0.0))
    save("sphere", "sphere_cube.blend")


def make_torus():
    fresh_scene()
    bpy.ops.mesh.primitive_torus_add(major_radius=60.0, minor_radius=20.0, major_segments=24, minor_segments=12)
    torus = bpy.context.active_object
    torus.name = "Torus"
    bpy.ops.er.tile_object(layout_kind='FACES')
    made = bpy.context.active_object
    made.name = "DarbTorus"
    aim((0.0, -160.0, 60.0), (0.0, -60.0859430858067, 8.782375786985668))     # (what darb_dive's plan tracks)
    save("darb_surface", "darb_torus.blend")


def make_mandelbrot():
    from eternal_return import designs, mandelbrot
    scene = fresh_scene()
    bpy.ops.mesh.primitive_plane_add(size=20000.0)
    floor = bpy.context.active_object
    floor.name = "Mandelbrot"
    mandelbrot.Mapping.write_new(floor, complex(-0.743643887037151, 0.13182590420533), 0.1)
    scene[mandelbrot.SCENE_KEY] = floor.name
    config(floor, "Mandelbrot config", designs.scaling_config(2))
    save("mandelbrot", "mandelbrot_exact.blend")


for make in (make_sphere, make_torus, make_mandelbrot):
    make()
