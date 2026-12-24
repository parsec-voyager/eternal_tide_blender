"""An edit for batch_update.py: the round arch under every beam of the 3D frames taken out, the posts and the beams left
as they are (the user's, 24 December 2026: "remove the circular arch portion of this design, i want there to only be
vertical and horizontal bars. keep everything else the same"). The add-on's designs.frames_settings() is without it
since that day; a map keeps the frames it was built with, in its object's "parts" property.

For each map with frames: the ring goes out of its pieces, and the frames are drawn for where the drone is, so the file
opens with them. Frames of another design (an older wall with an arch cut into it, say) are noted and left. Run on maps
already edited, it changes nothing."""
import json

import bpy


def is_ring(piece):
    """Whether a piece is the shared design's horseshoe ring: along an edge, standing up, an outer arc's corners and then
    as many of an inner one's, both round one point at the middle of the edge"""
    corners = piece["polygon"]
    half = len(corners) // 2
    if piece["on"] != "edge" or piece["axes"] != "xz" or half < 6 or len(corners) != 2 * half:
        return False
    outer, inner = corners[:half], corners[half:]
    radius = 0.5 * (max(x for x, _z in outer) - min(x for x, _z in outer))
    middle = max(z for _x, z in outer) - radius
    far = [[((x - 0.5) ** 2 + (z - middle) ** 2) ** 0.5 for x, z in arc] for arc in (outer, inner)]
    return all(max(arc) - min(arc) < 0.02 * radius for arc in far) and max(far[1]) < min(far[0])


def edit(addon):
    parts = addon("parts")
    changes = []
    for obj in bpy.data.objects:
        if not parts.is_parts(obj):
            continue
        settings = obj[parts.PROPERTY]
        # (the pieces as they're stored, every key kept)
        pieces = json.loads(json.dumps(list(settings["pieces"]), default=parts._plain))
        plain = parts.pieces_of(settings)
        kept = [piece for piece, whole in zip(pieces, plain) if not is_ring(whole)]
        left = [(whole["on"], len(whole["polygon"])) for whole in plain if not is_ring(whole)]
        if left != [("vertex", 8), ("edge", 4)]:
            shapes = ", ".join(f"{on} of {corners} corners" for on, corners in left)
            changes.append(f"note: {obj.name}: its frames aren't one post and one beam but {shapes}")
        if len(kept) == len(pieces):
            continue
        settings["pieces"] = kept
        scene = next((s for s in bpy.data.scenes if obj.name in s.objects), bpy.context.scene)
        rig = getattr(scene, "drone_rig", None)
        camera = (rig.camera if rig is not None else None) or scene.objects.get("Drone_Camera")
        if camera is not None:
            bpy.context.view_layer.update()
            parts.settle(obj, camera.matrix_world.translation, budget=10.0)
        changes.append(f"{obj.name}: no arches, its posts and beams as they were"
                       + ("" if camera is not None else " (no drone camera: drawn anew when it's flown)"))
    return changes
