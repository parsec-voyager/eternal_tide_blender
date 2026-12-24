"""The add-on, installed and enabled (CI: .github/workflows/addon.yml), registered as it should be, then off and on again
without an error: its operators (er.fly among them) and the scene's settings groups there when it's on and gone when
it's off. And a new scene's Drone Sound is none, each sound under the number scenes have it saved by. And turned on with
another version of the core in memory than the one installed, as after an update in an open Blender, it's a panel that
asks for a restart, not an error, and nothing of the add-on's is left out of the preferences (restart.py). Run in
Blender with --python-exit-code 1:

    Blender -b --python-exit-code 1 --python tools/ci_register.py

Prints REGISTER ok or raises."""

import sys

import addon_utils
import bpy

GROUPS = ("drone_rig", "control_settings", "control_axes", "stick_rates", "flight_options", "drone_physics", "drone_hud")
OPERATORS = ("fly", "add_to_scene")
# Drone Sound's sounds as scenes save them (sound.py's SLOTS): a new one goes at the end. The fourth's first name is a
# file of the pilot's own, if it's there
SOUNDS = (("propellers.wav",), ("spaceship.wav",), ("ufo_8bit.wav",), ("oggggm-power_176-93513.mp3", "breakbeat.wav"),
          ("alien.wav",))


def check(on):
    for group in GROUPS:
        assert hasattr(bpy.types.Scene, group) == on, f"scene.{group} {'missing' if on else 'left behind'}"
    for name in OPERATORS:
        assert (name in dir(bpy.ops.er)) == on, f"er.{name} {'missing' if on else 'left behind'}"


def check_sounds():
    """Every sound off until the pilot picks one, and a saved choice still the sound it was"""
    options = bpy.context.scene.flight_options
    assert options.drone_sound == "NONE", f"a new scene's Drone Sound is {options.drone_sound}"
    numbers = {item.value: item.identifier for item in options.bl_rna.properties["drone_sound"].enum_items}
    for number, files in enumerate(SOUNDS):
        assert numbers.get(number) in files, f"Drone Sound {number} is {numbers.get(number)}, not {files[-1]}"


def turned(on, name):
    """The add-on turned off or on, its modules forgotten when off, as Blender does for an update"""
    if on:
        assert addon_utils.enable(name) is not None, "the add-on didn't turn on"
        return
    addon_utils.disable(name)
    for module in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module]


def check_restart(name):
    """The add-on turned on over an older core, then over its own again"""
    native = sys.modules["eternal_return_core"]._native
    version = native.__version__
    turned(False, name)
    native.__version__ = "0.1.0"
    turned(True, name)
    check(False)
    assert hasattr(bpy.types, "ER_PT_Restart") and not hasattr(bpy.types, "ER_PT_UI"), "no panel asks for a restart"
    assert name in bpy.context.preferences.addons, "the add-on is out of the preferences"
    turned(False, name)
    assert not hasattr(bpy.types, "ER_PT_Restart"), "the restart's panel is left behind"
    native.__version__ = version
    turned(True, name)
    check(True)
    assert hasattr(bpy.types, "ER_PT_UI") and not hasattr(bpy.types, "ER_PT_Restart"), "the add-on's panel is missing"


names = [name for name in bpy.context.preferences.addons.keys() if name.endswith("eternal_return")]
assert names, f"the add-on isn't enabled: {list(bpy.context.preferences.addons.keys())}"
name = names[0]
check(True)
check_sounds()
addon_utils.disable(name, default_set=True)
check(False)
addon_utils.enable(name, default_set=True)
check(True)
check_restart(name)
print(f"REGISTER ok: {name}, {len(GROUPS)} settings groups and {len(OPERATORS)} operators, off and on again, and over "
      "an older core")
