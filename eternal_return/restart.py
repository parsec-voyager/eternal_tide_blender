"""An update that brings another version of the core, in a Blender that already runs the old one: the add-on's stand-in
until Blender starts again, a panel that says so. Blender swaps the add-on's files and the core's wheel in place and
turns the add-on on again, but Python keeps the core it has loaded (a compiled module can't be loaded anew over itself),
and the new add-on on the old core failed on its first import. Blender then took the add-on out of the preferences, the
controls stored there with it, and its wheels off the disk: updating from core 0.32.0 to 0.33.0 left no core at all."""
import importlib.metadata
import pathlib
import sys

import bpy

CORE = "eternal_return_core"


def needed():
    """Whether Python runs another version of the core than the wheel now installed in its place. Not for a core that no
    wheel put there (a build of the engine's repo)"""
    core = sys.modules.get(CORE)
    loaded = getattr(getattr(core, "_native", None), "__version__", None)
    if loaded is None or not getattr(core, "__file__", None):
        return False
    folder = pathlib.Path(core.__file__).parent.parent
    installed = [d.version for d in importlib.metadata.distributions(name=CORE, path=[str(folder)])]
    return bool(installed) and loaded not in installed


class ER_PT_Restart(bpy.types.Panel):
    """What's left to do, where the add-on's panel is"""
    bl_label = "Eternal Tide"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Eternal Tide"

    def draw(self, context):
        self.layout.label(text="Restart Blender to finish the update", icon='INFO')


def register():
    bpy.utils.register_class(ER_PT_Restart)
    print("Eternal Tide is updated: restart Blender to finish")


def unregister():
    bpy.utils.unregister_class(ER_PT_Restart)
