"""An edit for batch_update.py: an endless plane of triangles' top made up again by the add-on's rule as it is now
(surface.retop(): the anchor's point at the middle of its triangle at every level; before 10 December 2026 it settled
a fifth in from a side, and the drone started inside a coarse level's beam: the user's go for this map, that day).

For each endless triangle plane (a surface map with the "endless" setting whose source is one triangle): its world set
back to the build's (level 0, the anchor on the source's first vertex) and its top made up RETOP_LEVELS levels over
it, with the map's own seed; the floor and the frames drawn for where the drone is, so the file opens with them. A
map whose top is already the rule's changes nothing."""
import bpy


def edit(addon):
    surface, parts = addon("surface"), addon("parts")
    changes = []
    for obj in bpy.data.objects:
        if surface.PROPERTY not in obj.keys() or not surface.setting(obj, "endless"):
            continue
        if len(surface.source_mesh(obj).polygons[0].vertices) != 3:
            continue
        before = obj[surface.STATE]
        obj[surface.STATE] = surface.top_state(0)
        after = obj[surface.STATE] = surface.retop(obj, surface.RETOP_LEVELS)
        if after == before:
            continue
        scene = next((s for s in bpy.data.scenes if obj.name in s.objects), bpy.context.scene)
        rig = getattr(scene, "drone_rig", None)
        camera = (rig.camera if rig is not None else None) or scene.objects.get("Drone_Camera")
        if camera is not None:
            bpy.context.view_layer.update()
            at = camera.matrix_world.translation
            surface.settle(obj, at)
            parts.settle(obj, at, budget=10.0)
        _face, i, j = surface.flown_of(obj).anchor(after)
        n = surface.factor(obj) ** surface.depth(after)
        changes.append(f"{obj.name}: its top made up again, the anchor {i / n:.4f}, {j / n:.4f} of its triangle "
                       f"(the world's text {len(before)} -> {len(after)} characters)")
    return changes
