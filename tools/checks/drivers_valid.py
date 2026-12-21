"""Names every driver of a .blend that Blender has switched off: a driver whose expression errored once (a division
by 0, the log of 0, NaN) is marked invalid and not evaluated again for the session, and a map's look then stops
following the drone (a fog that no longer moves with the lens clip, faders frozen into jump cuts). The file is
loaded and a few frames evaluated, then each driver's state read. Run it both ways, since a driver may read a
property only the add-on registers:

    Blender -b <map.blend> --python tools/checks/drivers_valid.py
    Blender -b --factory-startup <map.blend> --python tools/checks/drivers_valid.py     (the add-on not loaded)

Without the add-on, a driver that reads a property only the add-on registers is switched off whatever its
expression, the property unresolved (the camera's tilt reads the drone's): that alone isn't a fault, as nothing flies
there. Such a driver fails only if its expression errors with those properties read as 0, as Blender reads them
(the fog's distance divided by Clip Start that way until 21 December 2026).

Prints "DRIVERS VALID <n>" and exits 0, or for each fault "DRIVER INVALID <datablock> <path>: <expression>" (or
"DRIVER ERRORS ... with <variables> read as 0") and exits 1. Drivers off only for a missing property are named on
"DRIVER UNRESOLVED" lines, not counted as faults. Blender's own "Error in Driver" messages go to its output too."""
import math
import os
import sys

import bpy


def drivers():
    """Every (datablock, fcurve) with a driver, over every kind of datablock that can carry one"""
    for collection_name in dir(bpy.data):
        collection = getattr(bpy.data, collection_name, None)
        if not isinstance(collection, bpy.types.bpy_prop_collection):
            continue
        for block in collection:
            animation = getattr(block, "animation_data", None)
            if animation is None:
                continue
            for fcurve in animation.drivers:
                yield block, fcurve
            # A material's or world's node tree carries its own animation data
            tree = getattr(block, "node_tree", None)
            if tree is not None and tree.animation_data is not None:
                for fcurve in tree.animation_data.drivers:
                    yield tree, fcurve


def unresolved_names(driver):
    """The driver's variables whose property doesn't resolve (one only the add-on registers, the add-on not loaded),
    or None when a variable isn't a single property (its value can't be read back here)"""
    names = []
    for variable in driver.variables:
        if variable.type != 'SINGLE_PROP':
            return None
        target = variable.targets[0]
        try:
            target.id.path_resolve(target.data_path)
        except (AttributeError, ValueError):
            names.append(variable.name)
    return names


def errors_with_zeros(driver, names):
    """The error the driver's expression raises with the named variables read as 0, as Blender reads an unresolved
    property, the others as they are; None if it evaluates"""
    values = dict(vars(math))
    values.update(bpy.app.driver_namespace)
    for variable in driver.variables:
        if variable.name in names:
            values[variable.name] = 0.0
        else:
            target = variable.targets[0]
            values[variable.name] = target.id.path_resolve(target.data_path)
    try:
        eval(driver.expression, {"__builtins__": {"max": max, "min": min, "abs": abs, "round": round}}, values)
    except (ArithmeticError, ValueError) as error:
        return error
    return None


def main():
    scene = bpy.context.scene
    for frame in (scene.frame_current, scene.frame_current + 1, scene.frame_current):
        scene.frame_set(frame)
    bpy.context.view_layer.update()
    invalid = []
    count = 0
    seen = set()
    for block, fcurve in drivers():
        key = (block.as_pointer(), fcurve.data_path, fcurve.array_index)
        if key in seen:
            continue
        seen.add(key)
        count += 1
        if not fcurve.driver.is_valid:
            invalid.append((block, fcurve))
    faults = 0
    for block, fcurve in invalid:
        driver = fcurve.driver
        where = f"{block.name} {fcurve.data_path}[{fcurve.array_index}]: {driver.expression}"
        names = unresolved_names(driver)
        if not names:
            print(f"DRIVER INVALID {where}")
            faults += 1
            continue
        error = errors_with_zeros(driver, names)
        if error is not None:
            print(f"DRIVER ERRORS {where} with {', '.join(names)} read as 0 ({type(error).__name__})")
            faults += 1
        else:
            print(f"DRIVER UNRESOLVED {where} (reads {', '.join(names)}, the add-on's)")
    if not faults:
        print(f"DRIVERS VALID {count}")
    sys.stdout.flush()
    os._exit(1 if faults else 0)


main()
