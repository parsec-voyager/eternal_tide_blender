"""An edit for batch_update.py: the fog distance driver's divisor guarded. The Fog shader group's distance
(fog_look.py's FOG_DISTANCE_DRIVER) divided by the scene's Clip Start unguarded, and Clip Start reads 0 where the
add-on isn't loaded (Blender started with --factory-startup: no control_settings): Blender printed "Division by Zero
in Driver" and switched the driver off for the session, the fog's distance then left where it was. The expression
now guards the divisor too; with the add-on loaded (Clip Start 1) the fog's distance is the same as before (23,000 on
plane_penrose_frames, before and after). Run on maps already edited, it changes nothing. Saved into 53 maps on 21
December 2026 (52 test maps and the user's template), each then checked by tools/checks/drivers_valid.py both ways."""
import bpy

OLD = "max(0.000001, f * e / (c * 100000))"
NEW = "max(0.000001, f * e / (max(0.000001, c) * 100000))"


def edit(addon):
    changes = []
    for group in bpy.data.node_groups:
        drivers = group.animation_data.drivers if group.animation_data else []
        for fcurve in drivers:
            driver = fcurve.driver
            if driver.expression != OLD:
                continue
            was_valid = driver.is_valid
            driver.expression = NEW
            changes.append(f"{group.name}'s fog distance driver: divisor guarded"
                           + ("" if was_valid else " (it had been switched off)"))
    return changes
