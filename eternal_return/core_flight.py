"""Fly by the Core (flight_options.core_flight: experimental, off by default): the drone flown by the core's flight,
the one Godot's host flies (the eternal_return_flight crate, the binding's Scene and Drone), in place of flight.py's own
pose math and the physics' frame steps (physics.py): scenes of plain objects, sphere, surface and endless maps (fractals
among them), a Mandelbrot floor and an Earth of 3D tiles, recorded (Record) or not, the Drone parented or not. TODO.md
section 9's thin caller (its c).

On a map, the map's own moves stay the host's, as Godot's host keeps its maps' worlds: the core's Scene is made as a
surface map's (its scene loop off: the map's world loops, not the scene's), and after each of its frames the add-on's
own code decides the map's loops (flight.FlightFeatures.scale(): the drone's scale against the limits, the map's
loop() or endless.scale_anchor()) and recenters (recenter_endless()), the drone's part of each given to the core's drone
as a relabel (Drone.rescale(): relabel()), as the core repo's shadow probe (tools/core_shadow_probe.py) proved them
tick by tick. A Mandelbrot floor is such a world too, whatever is selected (host_loops()): its mapping follows every
loop (mandelbrot.loop(), from the add-on's own _loop_scale()), so the add-on loops, about the point below, and the
core's drone is relabeled with it. The core measures the map through the add-on (Surroundings): a sphere's or surface
map's center and the nearest point of its surface (always its surface, as the add-on measures it), an endless
fractal's nearest shape, the map's or mesh's crossing of a step for stop at surface, and the floor (the core's floor
hook), which the drone glides along: an Earth of 3D tiles' over their ground (sphere.floor_move()), and the Drone
panel's Ground; the tiles' valley level (sphere.follow_base()) is followed at the add-on's ticks. Off a map, the core
keeps the add-on's scale limits, looping or not (held_limits(), the Scene's hold_limits): Blender draws the drone in
float32. On a map, so does it where the host can't loop the drone now, as the add-on's own flight holds it there
(flight.FlightFeatures.core_held_limits(): Loop off, a sphere's or surface map's top, 3D tiles past their detail, the
surface out of sight), its Scene then made as a scene's with those limits held (CoreDrone.flight()).

What the core does, a frame at a time (flight.fly_core_frame(): its fixed 0.01 s steps, the pose shown between the last
two at the frame's time): the physics, the brake, the scale and zoom controls, the camera control, lens clip, auto
scale, stop at surface, tidal lock, gravity, orbit, wrap, loop, and the HUD's readouts (shown in the add-on's meters,
an Earth's or those earlier flights' loops left the scene in: CoreDrone.readings()). What stays the add-on's, a tick
at a time (flight.FlightFeatures.core_tick()): reading the controller, the click and Select Nearest, the selection and
its scaling configs (which change the scene's settings: the core's Scene is made again from them), the HUD's gimbals,
horizon and velocity marker, the readouts the core has no numbers for (host_readings()), Keep Drone at Origin (the pose
is float64, but Blender draws in float32, so the world is still moved round a drone kept near the origin), Record
Camera and the sound. The panel's Reset Scale and Reset Locations, pressed mid-flight, move the core's drone with the
rig (CoreDrone.rescaled(), and flight.move_world_origin() for any move of the world), or its next frame would put it
back.

A Drone moved by anything else rides with it: its parent (an animated object, a bone, a vertex), or a hand. Before each
tick and frame, the core's drone is carried by however the Drone object has moved since it was last put on the rig
(CoreDrone.ride()), so the core flies in the world and the parent's moves come on top. With Record on, the recording is
the one the add-on's physics replays (physics.Recording): the core's own inputs of each frame, trimmed so that those
physics, a step a frame, turn and move as the core's drone did, and the rest in the Drone object's keyed transform
(CoreDrone.record()).

The core's pose (its camera's place, the drone's turn, the physics' frame's turn and the drone's scale: world units, a
drone meter) goes onto the rig as the add-on's own flight lays it out: the Drone object at the drone's place, turned as
the frame (auto leveling and gravity go by its Z), at the drone's scale; the physics' triangle on it at the object's
origin, turned by the rest of the drone's turn, with the velocity the HUD's marker reads; the Drone_Camera follows the
triangle, the camera control's scale its own, and its clip planes the core's. A flight that ends goes on from the
triangle and the object either way: the next flight, the add-on's or the core's, takes over from them.
"""
import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import endless
from . import flight_settings
from . import fractal
from . import mandelbrot
from . import physics
from . import scaling_settings
from . import sphere
from . import surface

# The core's binding to fly by, in place of the installed wheel's own (eternal_return_core._native): None for the
# wheel's. The flight harness's probes set the core repo's own build here, to fly a core not yet released.
NATIVE = None

# The core's drone flying this flight (a CoreDrone), else None: flight.py leaves the flight to it while there is one
current = None

# How far (a share of the drone's size, or of its distance from the world's origin) the Drone object can be from where
# the core's drone was put on it before it counts as moved (CoreDrone.ride()): some float32 roundings
ROUNDING = 2e-6

# A scale limit the core never reaches (JSON has no infinity): a map's side the host loops at, not held (flight())
UNBOUNDED = 1e300

# How often (frames) the scene's settings are looked at for the panel's changes, between a selection's (0.1 s at 60
# fps): writing them out to compare takes 0.4 ms, most of a frame's flight by the core
SETTINGS_EVERY = 6


def native():
    """The core's binding with the flight in it (Scene, Drone), a parented drone's rides and what a recording keys
    (Drone.carry(), Drone.flown: 0.33.0), or None if the installed core is older than that"""
    module = NATIVE if NATIVE is not None else getattr(physics.core, "_native", None)
    return module if hasattr(getattr(module, "Drone", None), "flown") else None


def wanted(scene):
    """Whether the scene asks to fly by the core (an add-on registered before the switch was has no such setting)"""
    return bool(getattr(scene.flight_options, "core_flight", False))


def is_map(selected):
    """Whether the selection is a map whose world loops (a sphere, surface or endless map, fractals among them): the
    core's Scene for it is a surface map's, its scene loop off, and the map's loops are the host's"""
    return isinstance(selected, bpy.types.Object) and (sphere.is_sphere(selected) or surface.is_surface(selected)
                                                      or endless.is_endless(selected))


def host_loops(scene, selected):
    """Whether the add-on loops the world under the drone, not the core: a map whose world loops selected (is_map()),
    or, while the scene loops, anything selected over a Mandelbrot floor, whose mapping follows the drone's every loop,
    about whatever point (mandelbrot.loop(), from flight.FlightFeatures._loop_scale(): the set isn't self-similar, so
    only that keeps the view the same). The core's own loop would leave the floor behind. The core's Scene for it is a
    surface map's, its scene loop off; the add-on's own code loops the drone at its scale's limits, the floor with it,
    and relabels the core's drone alike (flight.rig_moved()), as Godot's host loops its Mandelbrot floor's world. Over
    a floor that doesn't loop, the core holds the drone at the limits (held_limits()), nothing for the floor to follow."""
    if is_map(selected):
        return True
    settings = scene.control_settings
    return (selected is not None and settings.loop and settings.loop_factor > 1.0
            and mandelbrot.floor_object(scene) is not None)


def parent_space(drone_obj):
    """The space the Drone's own location, rotation and scale are in, as a float64 matrix: its parent's (world without
    one). Parented to an object as a whole, worked out from the parent's matrix, exactly the same while the parent is
    still; to its vertices or a bone, from the Drone's own matrices as last evaluated, to float32's rounding."""
    parent = drone_obj.parent
    if parent is None:
        return np.identity(4)
    if drone_obj.parent_type == 'OBJECT':
        return (np.array(parent.matrix_world, dtype=np.float64)
                @ np.array(drone_obj.matrix_parent_inverse, dtype=np.float64))
    drone_eval = drone_obj.evaluated_get(bpy.context.view_layer.depsgraph)
    basis = np.array(drone_eval.matrix_basis, dtype=np.float64)
    if size_of(basis) == 0.0:
        return np.identity(4)
    return np.array(drone_eval.matrix_world, dtype=np.float64) @ np.linalg.inv(basis)


def parent_link(drone_obj):
    """What the Drone is parented to and how, without where that is: another is another space, not a move of its parent"""
    return (drone_obj.parent, drone_obj.parent_type, drone_obj.parent_bone, tuple(drone_obj.parent_vertices),
            tuple(map(tuple, drone_obj.matrix_parent_inverse)))


def size_of(matrix):
    """How many times bigger a matrix makes things (4 x 4; the mean of its three axes' for one that stretches)"""
    return abs(float(np.linalg.det(matrix[:3, :3]))) ** (1.0 / 3.0)


def wrap_pivot(surroundings):
    """Where the add-on measures Wrap's ranges from with no Pivot set (flight.FlightFeatures.get_wrap_pivot()), where
    that isn't what the core takes, else None. The core's is the selection's origin, right for an object, whose own it
    is. A sphere or surface map's there is its center, which zoom and orbit go about (Surroundings.measure()): as far
    off as the map is deep, 1e60 units over an endless plane, and the drone, wrapped to there, had no place left in the
    map, its camera at NaN. The add-on's is the map's object, the anchor's point, near the drone. With nothing selected
    the core's is the origin of the coordinates as they are, elsewhere once Keep Drone at Origin has moved the world: the
    add-on's is the world's first."""
    selected = surroundings.selected
    if selected is None:
        return tuple(-x for x in bpy.context.scene.drone_rig.world_offset)
    return tuple(selected.matrix_world.translation) if surroundings.anchored is not None else None


# How far off (world units) a map's center may be for zoom and orbit to go about it (map_pivot()): turned about a point
# this far, float64 still holds the drone's height to a ten-thousandth of a unit; past it the height goes in the rounding
PIVOT_REACH = 1e12


def map_center(anchored, selected, camera, reach=PIVOT_REACH):
    """From a camera (world space) to a sphere or surface map's center (anchored, its module; world units, float64), a
    planet's or a torus's, or None where there's none to go about: over an endless plane, whose mesh's origin is a corner
    of a top cell made up hundreds of levels above it, and on a map so deep that its center is past reach"""
    if anchored is surface and surface.is_endless(selected):
        return None
    center = np.array(anchored.center_vector(selected, camera), dtype=np.float64)
    # (inf past float64's range, 1,024 levels down a sphere)
    return center if np.all(np.abs(center) < reach) else None


def map_pivot(anchored, selected, camera):
    """From a camera (world space) to the point zoom and orbit go about on a sphere or surface map: its center, or the
    point straight below where there's none within PIVOT_REACH (2^40 units; map_center()). About a point far past that, a
    touch of zoom or orbit took the drone out of float32's range, the camera at NaN: over an endless plane at once, on a
    sphere from some 64 levels down."""
    center = map_center(anchored, selected, camera)
    return np.array(anchored.surface_vector(selected, camera), dtype=np.float64) if center is None else center


def held_limits(control_settings, camera_scale):
    """The scale's limits as the add-on keeps them on a scene of plain objects (flight.FlightFeatures.fly_tick() and
    scale()), put into the core's settings (control_settings, the scene_settings() group, changed in place): min_scale
    and max_scale within the add-on's own (scaling_settings.DEFAULT_MIN_SCALE and DEFAULT_MAX_SCALE), min_scale raised
    with Maintain Ratio so the clip start stays at the default's share of it (camera_scale: the Drone_Camera's own
    size). The core's Scene is made to hold the drone at them where the scene doesn't loop (Scene(hold_limits=True):
    a float64 host needs no limits there, so the core keeps none by default), as the add-on holds it. Without them, the
    scale control held down for 10 s took the drone to 1.7e-8, its clip planes pinned at Blender's least (1e-6, the
    clip end too by 15 s: nothing drawn) and its float32 matrix to a scale of 0 by 25 s, while the core's float64 drone
    went on shrinking (2e-47 at 60 s)."""
    least, most = scaling_settings.DEFAULT_MIN_SCALE, scaling_settings.DEFAULT_MAX_SCALE
    min_scale = min(max(least, control_settings["min_scale"]), most)
    max_scale = max(min(most, control_settings["max_scale"]), least)
    rest = control_settings["default_clip_start"]
    if control_settings["maintain_ratio"] and rest > 0.0 and camera_scale > 0.0 and min_scale < least / rest:
        min_scale = max(min_scale, min_scale / camera_scale / rest)
    control_settings["min_scale"], control_settings["max_scale"] = min_scale, max_scale


def stop():
    """The flight's end (or a new one's start): the core's drone let go. The rig stays where it left it."""
    global current
    current = None


def exact(values):
    """Numbers as a flight state writes them (the core's exact()): each as the text that reads back to the same
    float64 (Python's repr): a number, or a list of them (any sequence: a Vector, an array)"""
    if isinstance(values, (int, float)):
        return repr(float(values))
    return [repr(float(v)) for v in values]


class Surroundings:
    """The selection as the add-on measures it, for the core's steps (its Surroundings): the selected object's origin,
    the nearest point of its mesh (flight.get_closest_point_on_mesh(), as auto scale's, tidal lock's and gravity's Mesh
    settings measure), its turn, and which object it is (its session id: a new selection starts auto scale over).
    Nothing while nothing is selected. A map measures itself (flight.get_selected_object_diff_vector()): a sphere or
    surface map (anchored: its module, sphere or surface) its center, the pivot zoom and orbit go about, and the nearest
    point of its surface, which it's always measured to; an endless fractal, which has no mesh of its own, the nearest
    point of the shapes it draws round the drone.

    turning: whether zoom or orbit is held. On a map whose center is too far off to go about (map_pivot()) they go about
    the point straight below, which is the core's origin then (below, for a frame from camera on). Only then: tidal lock
    with its Mesh off keeps the way to the same origin, and a torus's far-off center is what makes it smooth."""

    def __init__(self, features, selected, anchored=None, turning=False, camera=None):
        self.features = features
        self.selected = selected
        self.anchored = anchored
        self.below = bool(turning and anchored is not None
                          and map_center(anchored, selected, np.array(camera, dtype=np.float64)) is None)

    def measure(self, p):
        selected = self.selected
        if selected is None:
            return None
        if isinstance(selected, Vector):
            # A point selected in an object's place (the add-on's measures take one too): its own nearest point
            return (tuple(selected), tuple(selected), False, (1.0, 0.0, 0.0, 0.0), 0)
        world = selected.matrix_world
        anchored = self.anchored
        if anchored is not None:
            # In float64 from the drone: a sphere's center can be millions of drone sizes away
            camera = np.array(p, dtype=np.float64)
            below = np.array(anchored.surface_vector(selected, Vector(p)), dtype=np.float64)
            center = None if self.below else map_center(anchored, selected, camera, math.inf)
            center = below if center is None else center
            return (tuple((camera + center).tolist()), tuple((camera + below).tolist()), True,
                    tuple(world.to_quaternion()), selected.session_uid)
        nearest = None
        if fractal.is_fractal(selected):
            nearest = tuple(fractal.closest_point(selected, Vector(p)))
        elif selected.type == 'MESH':
            nearest = tuple(self.features.get_closest_point_on_mesh(selected, Vector(p)))
        return (tuple(world.translation), nearest, False, tuple(world.to_quaternion()), selected.session_uid)

    def crossing(self, a, b):
        """Stop at surface's crossing of a step from a to b by the selected object's surface, as
        flight.get_surface_crossing() has it (the signed distances of its ends, or None): a sphere's or surface map's
        always, an endless fractal's or a mesh's with auto scale's Mesh setting. None for an Earth of 3D tiles with a
        floor over their ground, which floor() keeps the drone off instead (as flight.stop_at_surface() has it)."""
        selected = self.selected
        if self.tiles_floor() or not isinstance(selected, bpy.types.Object):
            return None
        a, b = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
        if self.anchored is not None:
            return self.anchored.crossing(selected, a, b)
        if not bpy.context.scene.control_settings.auto_scale_mesh:
            return None
        if fractal.is_fractal(selected):
            return fractal.crossing(selected, Vector(a), Vector(b))
        return self.features.mesh_crossing(selected, a, b)

    def tiles_floor(self):
        """Whether the selection is an Earth of 3D tiles with a floor over their ground (sphere.floor_of()) that keeps
        the drone off it, with auto scale on, as flight.stop_at_surface() keeps it"""
        selected = self.selected
        return (self.anchored is sphere and sphere.floor_of(selected) > 0.0
                and bpy.context.scene.control_settings.auto_scale)

    def floor(self, p):
        """The core's floor hook (each step, after its physics): the least move of the drone at p out of what it may not
        be in (floor_move()), as (a point, how near the drone may come to it), or None while it's in nothing. The core
        keeps the drone that far off the point, along the line from it, and takes away its velocity into it: the point
        is back along the move from where the move ends, twice the move's length, and the drone the move's length from
        it, so it's put where the move ends (as Godot's host gives the core its Earth's)."""
        move = self.floor_move(p)
        if move is None:
            return None
        move = np.array(move, dtype=np.float64)
        far = float(np.linalg.norm(move))
        if not far > 0.0 or not math.isfinite(far):
            return None
        return tuple((np.array(p, dtype=np.float64) - move).tolist()), 2.0 * far

    def floor_move(self, p):
        """An Earth of 3D tiles' floor over their ground, where they're drawn (sphere.floor_move(), which the drone
        glides along, up and down slopes and along cliffs), and the scene's Ground: straight up to Ground Height, in the
        scene's first coordinates (Keep Drone at Origin's moves left out)"""
        move = sphere.floor_move(self.selected, Vector(p)) if self.tiles_floor() else None
        scene = bpy.context.scene
        if move is None and scene.drone_physics.ground:
            under = scene.drone_physics.ground_height - scene.drone_rig.world_offset[2] - p[2]
            move = (0.0, 0.0, under) if under > 0.0 else None
        return move


class CoreDrone:
    """The core's drone flying the add-on's (current): its Scene, made from the scene's settings as the exporters write
    them (flight_settings.py) and made again whenever they change (a click's scaling config, the panel), its Drone,
    and how the rig carries the drone (the camera's turn and place on the drone, the turn following Camera Tilt).
    features is the Fly operator (its measures of the selection), now the flight's clock (perf_counter()) as the drone
    is made."""

    def __init__(self, module, features, drone_obj, drone_camera, camera_matrix, now):
        self.native = module
        self.features = features
        self.drone_camera = drone_camera
        scene = bpy.context.scene
        # The controller's raw axes as the last tick read them (none yet: at rest), when the last frame was flown, and
        # the error last said (flight.fly_core_frame(), flight.FlightFeatures.core_tick())
        self.axes = []
        self.frame_time = now
        # The selected object and its world matrix at the last frame (follow_selection())
        self.selection = None
        self.error_said = None

        # The drone as the rig has it: the Drone object's turn is the physics' frame, the triangle's state on it the
        # rest of the drone's turn (the core's state: the add-on's last flight, or the flight harness's rest). From
        # its location, rotation and scale as they are now (matrix_basis, in its parent's space if it has one), as
        # flight.get_camera_matrix() takes the camera's: its matrix_world is the depsgraph's last evaluation's, and a
        # drone moved since (Keep Drone at Origin or Reset Locations just before the flight) was still where it had
        # been there, the camera where it is now, and the way between them taken for the camera's place on the drone:
        # it grew with the drone's scale, the drawn camera 28 units off the core's after a second of scaling up
        # The Drone object where the core's drone last knew it (placed(), ride()), its parent's space then, and its size
        self.parent_scale = 1.0
        self.put = self.placed(drone_obj)
        self.put_space, self.link = self.space, parent_link(drone_obj)
        world = Matrix(self.put.tolist())
        location, frame, scale = world.decompose()
        state = physics.state if physics.state is not None else physics.at_rest()
        frame = tuple(frame.normalized())
        turn = physics.quaternion_multiply(frame, tuple(state.orientation))
        s = max(scale)
        # The drone in the Drone object's space as a recording's replay has it (record()), its triangle there: where
        # the recording starts, until the first frame
        self.local = state
        triangle = world @ Vector(state.position)
        camera = camera_matrix.translation

        # The camera on the drone: its turn (the triangle's own and the camera's on it; Camera Tilt) and its place on
        # the triangle (drone meters, the drone's axes: none on a rig Add Drone built), measured once, at the start,
        # with the Camera Tilt it was measured at: a change of the tilt turns it from there (tilted())
        view = camera_matrix.to_3x3().normalized().to_quaternion()
        self.on_drone = physics.quaternion_multiply(physics.conjugate(turn), tuple(view))
        self.offset = physics.rotation_matrix(turn).T @ np.array(camera - triangle, dtype=np.float64) / s
        self.tilt = scene.drone_physics.camera_tilt
        self.measured = (self.on_drone, self.tilt)

        # The rig the core's Scene is made with, as the exporters write it, but the camera's turns as measured here
        # (the exporter's assume the triangle at rest on the Drone object), its turn on the drone following the tilt
        self.rig = flight_settings.rig(Matrix.Identity(4))
        self.rig["camera"] = list(self.on_drone)
        self.rig["camera_rotation"] = list(view)
        self.key = None
        self.scene = None
        self.error = None
        # The meters a unit is to the core, as log2s (readings()): its Scene's unit scale's, and how much the relabels
        # given its drone (relabel(): the host's loops) have made a unit fewer meters since the flight's start
        self.unit_log2 = 0.0
        self.relabeled = 0.0
        # Whether the settings may have changed since the core's flight was made from them (stale: the tick's selection
        # changed, and with it its config), and how many frames since they were last looked at (flight())
        self.stale = True
        self.unchecked = 0
        # Whether the flight was made for a map whose world loops (is_map(): the selection's, at the frames), and the
        # limits it holds the drone at there, where the host can't loop it now (flight())
        self.surface = False
        self.hold, self.below = None, False
        self.flight(False)
        if self.scene is None:
            return
        # (Looked at again at the first frame, which has the selection)
        self.stale = True

        # The drone where the rig has it, going on as it was: its velocity in the world's axes, its clip planes and
        # lens clip, its camera's own size (the camera control's)
        velocity = physics.rotation_matrix(frame) @ np.array(state.velocity, dtype=np.float64)
        self.drone = module.Drone(self.scene, tuple(camera), s)
        rest = scene.control_settings.default_clip_start
        self.drone.follow(json.dumps({
            "position": exact(camera), "orientation": exact(turn), "frame": exact(frame), "scale": exact(s),
            "clip": exact((drone_camera.data.clip_start, drone_camera.data.clip_end)), "clip_rest": exact(rest),
            "camera_scale": exact(drone_camera.scale.z), "velocity": exact(velocity)}))
        # What write() last put on the rig (the state's pose, clip, velocity and camera scale), and the camera's world
        # matrix as the core has it, which flight.get_camera_matrix() gives while the core flies
        self.written = None
        self.on_rig = self.camera_on_rig()
        self.camera_matrix = camera_matrix.copy()
        self.shown = None

    def flight(self, surface, hold=None, pivot=None, below=False):
        """The core's Scene for the scene's settings as they are now, made again when they've changed (Keep Drone at
        Origin's offset among them: a wrap's pivot is in the scene's first coordinates), and with surface, a map whose
        world loops selected (is_map()): a surface map's flight, the scene's loop off. Looked at when they're stale (a
        new selection's config) or surface or hold changed, else every SETTINGS_EVERY frames, for the panel's changes.
        A change the core can't fly (a setting out of its range) keeps the last Scene, and says why (error).

        pivot is where Wrap's ranges are measured from with no Pivot set (wrap_pivot()), None for the core's own. below:
        zoom or orbit go about the point straight below a deep map's drone (Surroundings.below), the core's origin
        meanwhile, so tidal lock keeps the way to that as with its Mesh on: the core takes a switch of Mesh for no
        flight, where the origin's jump from the map's center to there, and back, would turn the view with it.

        hold, on such a map, is where the host can't loop it now (flight.FlightFeatures.core_held_limits(): Loop off,
        a sphere's globe, 3D tiles past their detail, the surface out of sight): (the least scale the add-on's own
        flight holds the drone at, the most), each None where the host loops instead, or None for neither. The core's
        Live keeps no limits on a surface map (its loops at them are the host's), so there the Scene is made as a
        scene's, its loop off and its limits held (hold_limits), a side the host loops at left unbounded (0, or
        UNBOUNDED). Without it, Loop turned off on sphere_cube with the scale control held down, the add-on's drone held
        at the config's 0.125, the core's went on shrinking (2e-4 at 4 s, 1.6e-7 at 8 s), past Blender's float32.

        Camera Tilt is looked at every frame (a float read): the rig's tilt driver turns the camera Blender draws at
        the frame's evaluation, and the add-on's own flight reads it from there (flight.get_camera_matrix()), so the
        core's camera on the drone (the Scene's rig, on_drone) turns the same frame, not up to SETTINGS_EVERY later."""
        self.unchecked += 1
        scene = bpy.context.scene
        tilt = scene.drone_physics.camera_tilt
        if (not self.stale and self.unchecked < SETTINGS_EVERY and surface == self.surface and hold == self.hold
                and tilt == self.tilt and below == self.below):
            return self.scene
        self.stale, self.unchecked, self.surface, self.hold, self.below = False, 0, surface, hold, below
        if tilt != self.tilt:
            # (The tilt is in the settings too, so the key below changes with it: the Scene is made with this rig)
            self.tilt, self.on_drone = tilt, self.tilted(tilt)
            self.rig["camera"] = list(self.on_drone)
        settings = flight_settings.scene_settings()
        control_settings = settings["control_settings"]
        if below:
            control_settings["tidal_lock_mesh"] = True
        held = not surface or hold is not None
        if surface and held:
            # (The host's loops, not the core's; the limits the add-on holds the drone at, max_scale's in place of the
            # setting's at a map's top)
            least, most = hold
            control_settings["loop"] = False
            control_settings["min_scale"] = control_settings["min_scale"] if least is None else least
            control_settings["max_scale"] = control_settings["max_scale"] if most is None else most
        if held:
            # (Blender draws the drone in float32, its clip planes no nearer than 1e-6: the add-on's limits kept)
            held_limits(control_settings, min(self.drone_camera.scale))
        if surface and held:
            control_settings["min_scale"] = 0.0 if least is None else control_settings["min_scale"]
            control_settings["max_scale"] = UNBOUNDED if most is None else control_settings["max_scale"]
        offset = tuple(scene.drone_rig.world_offset)
        if pivot is not None and control_settings["wrap"] and not control_settings["wrap_custom_pivot"]:
            # (the Pivot is in the scene's first coordinates)
            control_settings["wrap_custom_pivot"] = True
            control_settings["wrap_pivot"] = [x + o for x, o in zip(pivot, offset)]
        # (The limits are the Drone's own scale's, in its parent's space: the core's drone has the world's. Its scale comes
        # back from that space a rounding off, so with some slack: exactly at its most, the drone looped at once)
        if self.parent_scale != 1.0:
            control_settings["min_scale"] *= self.parent_scale * (1.0 - ROUNDING)
            control_settings["max_scale"] *= self.parent_scale * (1.0 + ROUNDING)
        settings = json.dumps(settings)
        surface = surface and not held
        key = (settings, offset, surface)
        if key == self.key:
            return self.scene
        self.key = key
        made = self.native.Scene(settings, json.dumps(self.rig), json.dumps({"world_offset": list(offset)}), surface,
                                 hold_limits=held)
        if made.error is not None:
            self.error = made.error
            return self.scene
        self.error = None
        self.scene = made
        unit = scene.unit_settings.scale_length
        self.unit_log2 = math.log2(unit) if unit > 0.0 else 0.0
        return made

    def tilted(self, tilt):
        """The camera's turn on the drone at Camera Tilt tilt (radians), from the one measured at the start: the rig's
        tilt driver (rig.drive_camera_tilt()) sets the camera's X rotation to 90 degrees and the tilt, the first of its
        XYZ Euler's turns (before Y's, Z's and any delta rotation's), so a change of the tilt turns the camera about
        its own X by as much. Only its turn: its place on the triangle stays, and with it the core's pose (the camera's
        place and the drone's turn), as the add-on's own flight keeps the drone flying on while the camera tilts."""
        on_drone, measured_at = self.measured
        half = 0.5 * (tilt - measured_at)
        return physics.quaternion_multiply(on_drone, (math.cos(half), math.sin(half), 0.0, 0.0))

    def frame(self, axes, dt, surroundings, surface, hold=None, controls=None):
        """A frame of dt seconds flown by the controller's raw axes, the selection measured through surroundings; with
        surface, a map whose world loops selected, held at hold's limits where the host can't loop it (flight());
        controls, by name, are what the add-on holds a control at in the stick's place (0: at rest)"""
        scene = self.flight(surface, hold, wrap_pivot(surroundings), surroundings.below)
        self.follow_selection(surroundings.selected)
        self.drone.frame(scene, [float(a) for a in axes], controls or {}, dt, surroundings)
        self.shown = json.loads(self.drone.state())

    def follow_selection(self, selected):
        """The selected object moved since the last frame: where stop at surface checks the next step's flight from
        (Drone.surface_start) goes with it, so an object that moves over the drone stops it, as in the add-on's own
        flight (flight.stop_at_surface())"""
        now = ((selected.session_uid, np.array(selected.matrix_world, dtype=np.float64))
               if isinstance(selected, bpy.types.Object) else None)
        was, self.selection = self.selection, now
        if was is None or now is None or was[0] != now[0] or np.array_equal(was[1], now[1]) or size_of(was[1]) == 0.0:
            return
        start = self.drone.surface_start
        if start is not None:
            self.drone.surface_start = tuple((now[1] @ np.linalg.inv(was[1]) @ np.array((*start, 1.0)))[:3].tolist())

    def placed(self, drone_obj):
        """The Drone object's world matrix as of now, in float64 from its own location, rotation and scale in its
        parent's space (its matrix_world is the last evaluation's). Notes that space, and its parent's size
        (parent_scale), which its scale's limits are of (flight())."""
        space = parent_space(drone_obj)
        size = size_of(space)
        size = 1.0 if abs(size - 1.0) < 1e-6 or not size > 0.0 else size
        if size != self.parent_scale:
            self.parent_scale, self.stale = size, True
        self.space = space
        return space @ np.array(drone_obj.matrix_basis, dtype=np.float64)

    def ride(self, drone_obj):
        """The Drone object moved since write() last put it (its parent moved: its animation, a driver, by hand; or the
        Drone itself was moved, or let go by its parent): the core's drone carried with it (Drone.carry()), and the
        camera's matrix. Before the ticks and the frames, so each measures and flies from where the drone is drawn. A
        ride counts as flight, as in the add-on's own: auto scale scales the drone by it."""
        now = self.placed(drone_obj)
        link, self.link = self.link, parent_link(drone_obj)
        if np.array_equal(now, self.put):
            if link != self.link:
                self.put_space = self.space
            return
        before_size, now_size = size_of(self.put), size_of(now)
        if not (before_size > 0.0 and now_size > 0.0 and np.isfinite(now).all()):
            # (a parent with no size has nowhere for a drone: it stays, for the parent's next move)
            return
        off = np.abs(now - self.put)
        # (The space of a parent object is exactly the same while it's still (parent_space()), so any change is a move)
        moved = drone_obj.parent_type == 'OBJECT' and not np.array_equal(self.space, self.put_space)
        if (not moved and off[:3, :3].max() <= ROUNDING * before_size
                and off[:3, 3].max() <= ROUNDING * max(before_size, np.abs(self.put[:3, 3]).max())):
            # (as it was, to float32's rounding: the keyframes of a recording read back, a bone's or vertices' space)
            if link != self.link:
                # (given to another bone, say, where it is, or its parent's inverse taken anew: the space it's in now)
                self.put, self.put_space = now, self.space
            return
        move, s = now @ np.linalg.inv(self.put), now_size / before_size
        self.put, self.put_space = now, self.space
        turn = Matrix((move[:3, :3] / s).tolist()).to_quaternion()
        self.drone.carry(tuple(turn), s, tuple(move[:3, 3].tolist()))
        self.shown = json.loads(self.drone.state())
        self.camera_matrix = Matrix((move @ np.array(self.camera_matrix, dtype=np.float64)).tolist())

    def camera_on_rig(self):
        """The Drone_Camera's own scale and its clip planes, as the rig has them (float32)"""
        data = self.drone_camera.data
        return tuple(self.drone_camera.scale), data.clip_start, data.clip_end

    def edited(self, drone_obj):
        """The camera's own scale or its clip planes set on the rig since write() last did (the panel's Reset Scale for
        the camera, Reset Lens Clip, the camera's own properties): the core's drone takes them, or its next frame put
        its own back"""
        if self.camera_on_rig() != self.on_rig:
            self.rescaled(drone_obj, self.drone_camera)

    def record(self, recording, at, hud_values):
        """Record on: the frame the core just flew (frame at of the scene) put into the recording (physics.Recording),
        whose replay steps the add-on's physics (physics.advance()) once a frame from its keyed inputs, on the Drone
        object's keyed transform. The inputs are the core's own of its last step (Drone.flown: gravity's pull, the
        brake's air and the flight mode's among them), trimmed for the replay's longer steps to go at the core's
        velocity and turn with it (physics.trimmed()). The replay's drone is kept here (local), and write() puts the
        Drone object where that drone, on it, is where the core shows its own: so the flight drawn is the replay's, to
        the bit, and what the replay's steps don't do (the features' scaling and moves, the last of the longer steps'
        error) is in the object's transform, as in the recordings of the add-on's own flight."""
        flown = self.drone.flown
        if flown is None:
            # (Frames shorter than the core's step, and none flown yet: coasting)
            scene = bpy.context.scene.drone_physics
            flown = (physics.core.Commands(), physics.core.DroneParams(
                mass=scene.mass, gravity=(0.0, 0.0, 0.0), drag_coefficient=scene.drag_coefficient,
                air_density=scene.air_density, reference_area=scene.reference_area), 1.0)
        commands, params, share = flown
        inputs = {
            "thrust": commands.thrust, "pitch_rate": commands.pitch_rate, "roll_rate": commands.roll_rate,
            "yaw_rate": commands.yaw_rate, "gravity": params.gravity, "mass": params.mass,
            "drag_coefficient": params.drag_coefficient, "air_density": params.air_density,
            "reference_area": params.reference_area, "ground": physics.NO_GROUND,
            "auto_level": params.auto_level_strength,
            "angle_limit": physics.NO_ANGLE_LIMIT if params.angle_limit is None else params.angle_limit,
            "approach": share,
        }
        turn, frame = (tuple(float(v) for v in self.shown[key]) for key in ("orientation", "frame"))
        velocity = physics.rotation_matrix(frame).T @ np.array(self.drone.shown_velocity())
        inputs = recording.key_inputs(at, physics.trimmed(self.local, inputs, recording.dt, velocity,
                                                          physics.quaternion_multiply(physics.conjugate(frame), turn)))
        self.local, shift = physics.advance(self.local, inputs, recording.dt, recording.recenter_distance)
        if shift is not None:
            physics.recentered = at, shift
        recording.key_hud(at, hud_values)

    def relabel(self, s, offset):
        """The host's world relabeled under the drone (a map's loop or recenter, Keep Drone at Origin): every point p
        is now s * p + offset, the core's drone with it (Drone.rescale(): its pose, the pose it shows, its clip planes
        and what its features keep, auto scale's reference and the readouts' meters among them), and the camera's
        matrix, which the host's next moves read (flight.get_camera_matrix()) before write() puts the drone on the rig"""
        self.drone.rescale(float(s), tuple(float(x) for x in offset))
        # (As the core's features count it, every relabel: a unit is now s times fewer meters)
        self.relabeled -= math.log2(s)
        self.shown = json.loads(self.drone.state())
        matrix = np.array(self.camera_matrix, dtype=np.float64)
        matrix[:3, :3] *= s
        matrix[:3, 3] = s * matrix[:3, 3] + np.array(offset, dtype=np.float64)
        self.camera_matrix = Matrix(matrix.tolist())

    def rescaled(self, drone_obj, drone_camera):
        """The host scaled the drone about its camera on the rig, not a relabel of the world (Reset Scale pressed
        mid-flight: the Drone object to a scale of 1, the camera's own size and clip planes as it leaves them): the
        core's drone followed to it, its place, turns, velocity and clip start's rest as they were, and put on the rig.
        Else the core's next frame put its old scale back."""
        state = dict(self.shown)
        state["scale"] = exact(max(drone_obj.matrix_basis.to_scale()) * self.parent_scale)
        state["camera_scale"] = exact(drone_camera.scale.z)
        state["clip"] = exact((drone_camera.data.clip_start, drone_camera.data.clip_end))
        self.drone.follow(json.dumps(state))
        self.shown = json.loads(self.drone.state())
        self.write(drone_obj, drone_camera)

    def world_moved(self, drone_obj, shift):
        """Keep Drone at Origin moved the world by -shift (and the Drone object with it): the core's drone relabeled
        alike, and the camera's matrix"""
        if drone_obj.parent is not None:
            # Its parent moved with the world, which is no ride: evaluated now, for write() to put the Drone in its
            # space
            self.ride(drone_obj)
            bpy.context.view_layer.update()
            self.put_space = parent_space(drone_obj)
        self.relabel(1.0, tuple(-x for x in shift))
        if self.selection is not None:
            # (The selected object moved with it, no move of its own: the relabel took what the core checks from along)
            self.selection[1][:3, 3] -= shift
        self.stale = True

    def write(self, drone_obj, drone_camera):
        """The drone as the core shows it now (between its last two steps) put on the rig: the Drone object, the
        physics' triangle on it, the camera's scale and clip planes. Nothing's written while nothing changed (the
        drone at rest), so a hovering drone doesn't have Blender evaluate it again every tick. Recording, the triangle
        on the Drone object is where the replay has it (record()), and the object under it, its transform keyed at once:
        the depsgraph's next update (a map's loop's, flight.FlightFeatures.scale()) reads it back from its keys, and
        put a drone moved but not keyed back where it was before the move."""
        self.put_on_rig(drone_obj, drone_camera)
        if physics.recording is not None:
            physics.recording.key_transform(physics.frame)

    def put_on_rig(self, drone_obj, drone_camera):
        """write()'s own part of it, without the keys"""
        state = self.shown
        floats = lambda key: tuple(float(v) for v in state[key])
        position, turn, frame = floats("position"), floats("orientation"), floats("frame")
        s, camera_scale = float(state["scale"]), float(state["camera_scale"])
        clip, velocity = floats("clip"), floats("velocity")
        # (The camera's turn on the drone too: a Camera Tilt change at rest moves nothing of the drone's, but the
        # camera's matrix below, what flight.get_camera_matrix() gives, must turn with it. Left out, it kept the old
        # tilt for good: 0.52 rad off every frame after a 90 -> 60 degree change, the drone hovering at zero gravity.)
        local = self.local if physics.recording is not None else None
        written = (position, turn, frame, s, camera_scale, clip, velocity, self.on_drone, local, self.parent_scale)
        if written == self.written:
            return
        self.written = written

        # The triangle on the Drone object: the rest of the drone's turn, at the object's origin, carrying the velocity
        # (in the object's axes) the HUD's marker reads. The physics' state with it, which the next flight takes over
        # from.
        to_drone = physics.rotation_matrix(turn)
        if local is None:
            local = physics.core.DroneState(
                (0.0, 0.0, 0.0), tuple((physics.rotation_matrix(frame).T @ np.array(velocity)).tolist()),
                physics.quaternion_multiply(physics.conjugate(frame), turn))
        else:
            frame = physics.quaternion_multiply(turn, physics.conjugate(local.orientation))
        physics.state = local
        physics.write(drone_obj, local)

        # The Drone object: with the triangle at its place (the camera's less its place on the drone), turned as the
        # frame, at the drone's scale; float64 until Blender keeps it
        to_frame = physics.rotation_matrix(frame) * s
        matrix = np.identity(4)
        matrix[:3, :3] = to_frame
        matrix[:3, 3] = np.array(position) - s * (to_drone @ self.offset) - to_frame @ np.array(local.position)
        drone_obj.matrix_world = Matrix(matrix.tolist())
        # (In the parent's space as it was at the last ride: a move of it too small to tell from a rounding is part of the
        # next, or a drone on a slow bone was left behind, each frame's move forgotten here)
        self.put = self.put_space @ np.array(drone_obj.matrix_basis, dtype=np.float64)

        if tuple(drone_camera.scale) != (camera_scale,) * 3:
            drone_camera.scale = (camera_scale,) * 3
        drone_camera.data.clip_start, drone_camera.data.clip_end = clip
        self.on_rig = self.camera_on_rig()

        # The camera's world matrix as the core has it: what the depsgraph will make of the rig, worked out now
        camera = np.identity(4)
        camera[:3, :3] = physics.rotation_matrix(physics.quaternion_multiply(turn, self.on_drone)) * (s * camera_scale)
        camera[:3, 3] = position
        self.camera_matrix = Matrix(camera.tolist())

    def readings(self, shown_lines, unit_log2):
        """The HUD's readouts the core measured, as hud.set_readings() takes them (those shown, by name), or None
        before its first measure: but for Scale, the camera's (the camera control's size and all), which the host reads
        off the rig (flight.FlightFeatures.host_readings()): the core's is its drone's, up to 0.1 s old, and beside the
        camera's own scale of now, Scale Camera off, it read 0.92x for a camera that stayed at 1.

        In the add-on's meters (unit_log2: log2 of the meters a Blender unit is now, flight.FlightFeatures.
        get_unit_log2()): the core measures in its own, the Scene's unit scale (the scene's Unit Scale) and the
        relabels this flight gave its drone (relabeled), which know nothing of the meters earlier flights' loops left
        the scene in (odometer.UNIT_KEY) nor of an Earth's own (sphere.meters_log2()). On a sphere map dived 2^20 deep
        before the flight, it read Altitude 25.3 m and Scale 0.178x where the add-on reads 24.2 um and 1.69e-7x. Altitude,
        and Speed are each a length's log10 in the unit's meters, so the difference of the two units makes them the
        add-on's; Scale Speed, a change of the scale, is the same in any."""
        readings = self.shown.get("readings") if self.shown else None
        if not readings:
            return None
        shift = (unit_log2 - self.unit_log2 - self.relabeled) * math.log10(2.0)
        number = lambda key: None if readings.get(key) is None else float(readings[key]) + shift
        values = {"Altitude": (number("altitude"), -1 if readings.get("below") else 1), "Speed": number("speed"),
                  "Scale Speed": float(readings["scale_speed"])}
        return {name: values[name] for name in shown_lines if name in values}
