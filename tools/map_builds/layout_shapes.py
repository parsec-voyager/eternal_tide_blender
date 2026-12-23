"""Shapes for build_surface_map.py --mesh pretzel|knot (and the layout tests): make(name) -> (a new object, whether
layout.laid_out() merges its overlapping parts). The pretzel: two tori overlapping, made one by voxels (genus 2: 24
corners of 3 or 5 faces at about 1,000 faces); the knot: a trefoil's tube (genus 1, laid out without odd corners)."""
import bpy, math
def make(name):
    if name == "pretzel":
        objs = []
        for x in (-0.8, 0.8):
            bpy.ops.mesh.primitive_torus_add(location=(x, 0, 0), major_radius=1.0, minor_radius=0.35, major_segments=96, minor_segments=32)
            objs.append(bpy.context.active_object)
        with bpy.context.temp_override(active_object=objs[0], selected_editable_objects=objs, selected_objects=objs):
            bpy.ops.object.join()
        o = objs[0]; o.name = "Pretzel"; o.scale = (20, 20, 20); return o, True
    if name == "knot":
        curve = bpy.data.curves.new("Knot", 'CURVE'); curve.dimensions = '3D'
        spline = curve.splines.new('POLY'); n = 400
        spline.points.add(n - 1)
        for i in range(n):
            t = 2 * math.pi * i / n
            spline.points[i].co = (math.sin(t) + 2 * math.sin(2 * t), math.cos(t) - 2 * math.cos(2 * t), -math.sin(3 * t), 1)
        spline.use_cyclic_u = True
        curve.bevel_depth, curve.bevel_resolution = 0.45, 8
        o = bpy.data.objects.new("Knot", curve); bpy.context.scene.collection.objects.link(o); o.scale = (10, 10, 10)
        return o, False
    if name == "monkey":
        bpy.ops.mesh.primitive_monkey_add(size=32); o = bpy.context.active_object
        m = o.modifiers.new("s", 'SUBSURF'); m.levels = 2
        return o, False
    if name == "cube":
        bpy.ops.mesh.primitive_cube_add(size=32); return bpy.context.active_object, False
    raise ValueError(name)
