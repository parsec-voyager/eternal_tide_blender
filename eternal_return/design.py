"""The Design subpanel: the open map's design settings that get changed often, as sliders in one place. Every map's fog
and sunlight (tools/fog_look.py's scene properties) are there by themselves; any other setting, a map's own above all,
is added by name, by the script that builds the map or by an agent through the live bridge (bridge.py's slider()):

    slider("Arch Height", 'objects["Arches"]["arch_height"]')

The path is the setting's from bpy.data, as Copy Full Data Path gives it. The list is the scene's, saved with it. A
slider's range is its setting's own (a custom property's: id_properties_ui()). One whose setting is gone (its object
deleted or renamed) isn't drawn.
"""

import bpy

# The scene's custom properties every map with the fog has, and their names in the panel
LOOK = (("fog_distance", "Fog Distance"), ("fog_color", "Fog Color"), ("sun_light", "Sunlight"))


class DesignSlider(bpy.types.PropertyGroup):
    """One more slider: name (its label), and its setting's path from bpy.data"""
    path: bpy.props.StringProperty(name="Path", description="The setting's full data path, without bpy.data")


def split(path):
    """A setting's path as its owner's path and its own name there, as a layout's prop() takes them:
    'objects["A"]["height"]' -> ('objects["A"]', '["height"]'), 'objects["A"].location' -> ('objects["A"]',
    'location')"""
    if path.endswith('"]'):
        at = path.rindex('["')
        return path[:at], path[at:]
    owner, _dot, name = path.rpartition(".")
    return owner, name


def setting(path):
    """The owner and name a slider is drawn from, or None if there's no such setting (now)"""
    owner_path, name = split(path)
    try:
        owner = bpy.data.path_resolve(owner_path)
        owner.path_resolve(name)
    except (ValueError, AttributeError, TypeError):
        return None
    return owner, name


def add_slider(label, path, scene=None):
    """A slider called label for the setting at path in the scene's Design panel (the open one's, unless given), in
    place of the one of that name if there is one. Raises ValueError if there's no such setting."""
    path = path.removeprefix("bpy.data.").removeprefix("D.")
    if setting(path) is None:
        raise ValueError(f"no setting at bpy.data.{path}")
    sliders = (scene or bpy.context.scene).design_sliders
    slider = sliders.get(label) or sliders.add()
    slider.name, slider.path = label, path


class ER_OT_RemoveDesignSlider(bpy.types.Operator):
    """Take this slider out of the panel. The setting itself stays as it is"""
    bl_idname = "er.remove_design_slider"
    bl_label = "Remove Slider"
    bl_options = {'REGISTER', 'UNDO'}

    name: bpy.props.StringProperty(options={'HIDDEN'})

    def execute(self, context):
        sliders = context.scene.design_sliders
        index = sliders.find(self.name)
        if index < 0:
            return {'CANCELLED'}
        sliders.remove(index)
        return {'FINISHED'}


class ER_PT_UI_Design(bpy.types.Panel):
    """Design Subpanel: the open map's own settings, there if it has any"""
    bl_label = "Design"
    bl_idname = "ER_PT_UI_Design"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_context = "scene"
    bl_parent_id = "ER_PT_UI"

    @classmethod
    def poll(cls, context):
        return len(context.scene.design_sliders) > 0 or any(name in context.scene for name, _label in LOOK)

    def draw(self, context):
        scene = context.scene
        column = self.layout.column()
        for name, label in LOOK:
            if name in scene:
                column.prop(scene, f'["{name}"]', text=label)
        for slider in scene.design_sliders:
            found = setting(slider.path)
            if found is not None:
                row = column.row(align=True)
                row.prop(*found, text=slider.name)
                row.operator(ER_OT_RemoveDesignSlider.bl_idname, text="", icon='X').name = slider.name


# Without the panel, which panels.PANELS places among the others
CLASSES = (DesignSlider, ER_OT_RemoveDesignSlider)


def register():
    bpy.types.Scene.design_sliders = bpy.props.CollectionProperty(type=DesignSlider)


def unregister():
    del bpy.types.Scene.design_sliders
