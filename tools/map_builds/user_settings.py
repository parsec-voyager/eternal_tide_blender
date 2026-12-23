"""Keep the user's changes to a map when a build script rebuilds it.

A build makes the map from scratch, so anything the user changed in the file since (the Solid mode sky color, say)
was lost. So each build records a snapshot of what it saved, next to the .blend (<map>.build.json), and before the
next build compares the file as it is now with that snapshot:
- settings the user changed (snapshot_settings(): viewport shading and overlays, the world color, the fog, color
  management, EEVEE, the add-on's parameters) are applied again to the new build (apply_settings())
- changes to the map itself (objects added, removed, moved, hidden, given other materials) aren't merged: the build
  stops and lists them, so the user can be asked first

Run in Blender on a file to dump its snapshot as JSON:
    Blender -b <map.blend> --factory-startup --python user_settings.py -- --dump <out.json>
"""

import json
import os
import shutil
import subprocess
import sys
import time

import bpy

# Not the shading type: a 3D view saved in Rendered mode loads in Solid in a background Blender, so it can't be told
# from the file
SHADING = ("light", "studio_light", "color_type", "single_color", "background_type", "background_color",
           "show_cavity", "cavity_type", "cavity_ridge_factor", "cavity_valley_factor", "curvature_ridge_factor",
           "curvature_valley_factor", "show_object_outline", "object_outline_color", "show_xray", "xray_alpha",
           "show_shadows", "shadow_intensity", "show_specular_highlight", "use_dof", "use_scene_world",
           "use_scene_lights", "studiolight_intensity", "studiolight_background_alpha", "studiolight_rotate_z")
OVERLAY = ("show_overlays", "show_outline_selected", "show_floor", "show_axis_x", "show_axis_y", "show_axis_z",
           "show_cursor", "show_object_origins", "show_extras", "show_relationship_lines", "show_stats",
           "show_text", "show_bones", "show_wireframes", "wireframe_threshold")
VIEW = ("clip_start", "clip_end", "lens")
VIEW_SETTINGS = ("view_transform", "look", "exposure", "gamma")
EEVEE = ("taa_samples", "taa_render_samples", "use_shadows", "use_raytracing")
SCENE_PROPERTIES = ("fog_distance", "fog_color", "sun_light")
# Parts of the drone rig and what flying changes, which aren't the user's edits to the map
RIG = {"Drone", "Drone_Camera", "clip_start", "clip_end"}
FLIGHT_PROPERTIES = ("endless_", "dissolve")


def plain(value):
    """A property value as JSON: floats rounded, so a value read back from a file compares equal"""
    if hasattr(value, "__len__") and not isinstance(value, str):
        return [plain(v) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def read(owner, names):
    return {name: plain(getattr(owner, name)) for name in names if hasattr(owner, name)}


def rna_properties(owner):
    """Every plain property of an add-on's property group"""
    names = [p.identifier for p in owner.bl_rna.properties
             if p.identifier != "rna_type" and p.type in {'BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'}]
    return read(owner, names)


def views():
    """Every 3D view, as (key, space): its screen, its area's index on it, and the space's index in the area"""
    for screen in bpy.data.screens:
        for a, area in enumerate(screen.areas):
            for s, space in enumerate(area.spaces):
                if space.type == 'VIEW_3D':
                    yield f"{screen.name}/{a}/{s}", space


def snapshot_settings():
    settings = {}
    for key, space in views():
        settings[f"view|{key}"] = {**read(space, VIEW), **{"shading." + k: v for k, v in read(space.shading, SHADING).items()},
                                   **{"overlay." + k: v for k, v in read(space.overlay, OVERLAY).items()}}
    for scene in bpy.data.scenes:
        prefix = f"scene|{scene.name}|"
        settings[prefix + "display"] = read(scene.display.shading, SHADING)
        settings[prefix + "view_settings"] = read(scene.view_settings, VIEW_SETTINGS)
        settings[prefix + "render"] = {"engine": scene.render.engine, **read(scene.eevee, EEVEE)}
        settings[prefix + "properties"] = {k: plain(scene[k]) for k in SCENE_PROPERTIES if k in scene}
        settings[prefix + "world"] = {"name": scene.world.name, "color": plain(scene.world.color)} if scene.world else {}
        for group in ("control_settings", "flight_options"):
            if hasattr(scene, group):
                settings[prefix + group] = rna_properties(getattr(scene, group))
    return settings


def snapshot_objects():
    """The map's objects as the user could change them: transforms that no driver moves, visibility, parent,
    materials. Not the drone rig, and not what flying changes."""
    objects = {}
    for obj in bpy.data.objects:
        if obj.name in RIG:
            continue
        driven = {(f.data_path, f.array_index) for f in obj.animation_data.drivers} if obj.animation_data else set()
        transform = {}
        # An endless fractal's level objects are moved and scaled by the add-on as the drone flies (fractal.py)
        flown = "fractal_pool" in obj
        for path in ("location", "rotation_euler", "scale"):
            for i, value in enumerate(getattr(obj, path)):
                if (path, i) not in driven and not flown:
                    transform[f"{path}[{i}]"] = plain(value)
        objects[obj.name] = {
            "type": obj.type, "parent": obj.parent.name if obj.parent else None, "transform": transform,
            "hide_viewport": obj.hide_viewport, "hide_render": obj.hide_render,
            "materials": [slot.material.name if slot.material else None for slot in obj.material_slots],
            "collections": sorted(c.name for c in obj.users_collection),
        }
    return objects


def snapshot():
    return {"settings": snapshot_settings(), "objects": snapshot_objects()}


def differences(before, after):
    """{section: {key: (before, after)}} for everything that differs between two snapshots' settings"""
    changed = {}
    for section in set(before) | set(after):
        a, b = before.get(section, {}), after.get(section, {})
        keys = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        if keys:
            changed[section] = {k: (a.get(k), b.get(k)) for k in sorted(keys)}
    return changed


def object_differences(before, after):
    """Lines describing how the map's objects changed between two snapshots"""
    lines = []
    for name in sorted(set(after) - set(before)):
        lines.append(f"added {name} ({after[name]['type']})")
    for name in sorted(set(before) - set(after)):
        lines.append(f"removed {name}")
    for name in sorted(set(before) & set(after)):
        for key, (old, new) in differences({"o": before[name]}, {"o": after[name]}).get("o", {}).items():
            if key == "transform":
                moved = [k for k in set(old) | set(new) if old.get(k) != new.get(k)]
                lines.append(f"moved {name} ({', '.join(sorted(moved))})")
            else:
                lines.append(f"changed {name} {key}: {old} -> {new}")
    return lines


def apply_settings(changes):
    """Set the user's values (the "after" side of differences()) in the open file, where it has the same view, scene or
    property. Returns the lines it applied."""
    applied = []
    spaces = dict(views())
    # Which studio lights there are depends on the light, and the background color only shows with its type
    first = ("shading.light", "light", "shading.background_type", "background_type")
    for section, values in changes.items():
        kind, key, *rest = section.split("|")
        for name, (_old, new) in sorted(values.items(), key=lambda item: item[0] not in first):
            if new is None:
                continue
            try:
                if kind == "view":
                    if key not in spaces:
                        continue
                    owner, attr = spaces[key], name
                    if "." in name:
                        part, attr = name.split(".", 1)
                        owner = getattr(owner, part)
                    setattr(owner, attr, new)
                else:
                    scene = bpy.data.scenes.get(key)
                    part = rest[0]
                    if scene is None:
                        continue
                    if part == "display":
                        setattr(scene.display.shading, name, new)
                    elif part == "view_settings":
                        setattr(scene.view_settings, name, new)
                    elif part == "render":
                        setattr(scene.render if name == "engine" else scene.eevee, name, new)
                    elif part == "properties":
                        scene[name] = new
                    elif part == "world":
                        if name == "name" and new in bpy.data.worlds:
                            scene.world = bpy.data.worlds[new]
                        elif name == "color" and scene.world:
                            scene.world.color = new
                    else:
                        setattr(getattr(scene, part), name, new)
                applied.append(f"{section}: {name} = {new}")
            except (AttributeError, TypeError, ValueError) as error:
                applied.append(f"{section}: {name} not applied ({error})")
    return applied


def state_path(blend_path):
    return os.path.splitext(blend_path)[0] + ".build.json"


def dump_file(blend_path):
    """The snapshot of a .blend on disk, from a separate Blender, since this one has the build open"""
    out = os.path.join(bpy.app.tempdir or "/tmp", f"user_settings_{os.getpid()}.json")
    subprocess.run([bpy.app.binary_path, "-b", blend_path, "--factory-startup", "--python", os.path.abspath(__file__),
                    "--", "--dump", out], check=True, capture_output=True)
    with open(out) as f:
        result = json.load(f)
    os.remove(out)
    return result


def user_changes(blend_path, allow_map_changes=False):
    """Before rebuilding blend_path: the settings the user changed since the last build, to apply to the new one with
    apply_settings(). If the user changed the map itself, or there's no snapshot of the last build to tell what they
    changed, it raises, unless allow_map_changes. Either way, a file changed since the last build is copied to a
    backups folder first. Nothing to keep if there's no file yet."""
    if not os.path.exists(blend_path):
        return {}
    state_file = state_path(blend_path)
    built = json.load(open(state_file)) if os.path.exists(state_file) else None
    if built and abs(os.path.getmtime(blend_path) - built["saved"]) < 1.0:
        return {}
    backups = os.path.join(os.path.dirname(blend_path), "backups")
    os.makedirs(backups, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(os.path.getmtime(blend_path)))
    backup = os.path.join(backups, f"{os.path.splitext(os.path.basename(blend_path))[0]}_{stamp}.blend")
    shutil.copy2(blend_path, backup)
    print("USER CHANGES: the file was saved after the last build; copied it to", backup)
    if built is None:
        # Built before this kept snapshots: there's no telling the user's changes from the last build's
        if not allow_map_changes:
            raise RuntimeError(f"{blend_path} has no snapshot of its last build, so the user's changes to it can't be "
                               f"told apart and would be lost: ask first (their file is backed up at {backup})")
        return {}
    now = dump_file(blend_path)
    map_changes = object_differences(built["objects"], now["objects"])
    if map_changes and not allow_map_changes:
        raise RuntimeError("the user changed the map itself since the last build, which a rebuild would lose:\n  "
                           + "\n  ".join(map_changes) + f"\n(their file is backed up at {backup})")
    for line in map_changes:
        print("USER CHANGES (map, not kept):", line)
    return differences(built["settings"], now["settings"])


def record_build(blend_path, extra=None):
    """After a build saves blend_path: the snapshot to compare the next build with. Read back from the saved file, as
    the next build reads the user's: a 3D view in Rendered mode loads in Solid, so a snapshot of what was in memory
    differed from the file itself, which read as the user's change. extra: what else the build wants to find next
    time (read it back with build_record())."""
    with open(state_path(blend_path), "w") as f:
        json.dump({"saved": os.path.getmtime(blend_path), "extra": extra or {}, **dump_file(blend_path)}, f, indent=1)


def build_record(blend_path):
    """What the last build of blend_path recorded as extra, or {}"""
    path = state_path(blend_path)
    return json.load(open(path)).get("extra", {}) if os.path.exists(path) else {}


if __name__ == "__main__" and "--dump" in sys.argv:
    with open(sys.argv[sys.argv.index("--dump") + 1], "w") as f:
        json.dump(snapshot(), f)
