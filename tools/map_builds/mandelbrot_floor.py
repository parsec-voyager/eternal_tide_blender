"""Mandelbrot floor (prototype): paints the floor of mandelbrot.blend with the Mandelbrot set, per pixel on the GPU, in
every 3D view, in Solid and Rendered mode. Run it (Text Editor > Run Script) to start drawing, and again to stop.

The floor is the plane through the "Mandelbrot" object's origin, its real axis along world X and its imaginary axis
along Y. The plane mesh there is what auto scale measures to (mandelbrot_config: mesh mode, so loops happen about the
point below the drone). This script draws the set in its place through a viewport draw handler, with the same fog as
the map's materials. While it runs, the plane shows only as its bounding box: drawn, it fought the floor for depth
whenever auto scale changed the camera's clip between Blender drawing the plane and this script drawing the floor, and
on about one frame in ten the plane showed through (two floors flickering). Clicking still selects it: the script
wraps the add-on's click, and a click that hits nothing while looking at the floor selects the Mandelbrot object.

How deep it zooms: each pixel's c is a reference point's plus a small offset. The GPU iterates, in float32, only how
far the pixel's orbit is from the reference's (perturbation), and Python computes the reference orbit in float64 near
the drone. So float32's 7 digits go to the view itself rather than to where it is in the set, and the zoom reaches
about 1e-13 of the set's width instead of float32's 1e-6. With the reference in exact arithmetic (like endless.py's
anchor) it would have no limit; that's for the add-on version.

Loops: the set isn't self-similar, so after a loop (the add-on scaling the drone up or down by the loop factor) the
same floor would look a loop factor smaller or bigger. So the floor's mapping scales by the same amount about the same
point, and the view stays the same. The script hears about each loop from the add-on itself: while it runs, it wraps
ER_OT_Fly.loop_scale (in memory only; stopping puts it back), which tells it the loop's exact scaling. Without
the add-on loaded, it tells loops by the drone camera's scale jumping instead, which lets a frame of flight slip in.
Keep Drone at Origin moves the world under the drone and adds the move to scene.drone_rig.world_offset, so positions
here are kept in the map's frame, world location + world_offset.

The mapping lives on the Mandelbrot object, as float64 custom properties, so it carries over from flight to flight and
saves with the file. A point p on the floor (in the map's frame) is
    c = mandelbrot_center + mandelbrot_units_per_meter * (p - mandelbrot_anchor)
Settings, also custom properties of the Mandelbrot object:
- iterations, iterations_per_decade: the iteration limit, raised by iterations_per_decade for every factor of 10 of
  zoom, since the set's detail takes more iterations to tell apart the deeper you go. That's the limit right under the
  drone, where a pixel covers the least of the set; a pixel covering 10 times more gets iterations_per_decade fewer.
- color_density: color cycles per iteration
- color_speed: palette cycles per second, for color cycling (0 for still colors)
- filament_glow: the color of the set's filaments and color bands thinner than a pixel, from the palette's gray
  average (0) to white (1)
- smooth_filaments: tell those filaments by the distance estimate, which fades them in smoothly, rather than by how
  fast the iteration count climbs across a pixel, which works in 2 x 2 pixel blocks; it costs about a quarter more
- resolution: the share of the view's pixels, across and down, the set is worked out at, then scaled up to fill the
  view. Every pixel costs up to the iteration limit, so 0.5 (a quarter of the pixels) is four times as fast as 1.
- auto_resolution: lower the resolution, down to MIN_RESOLUTION, while frames miss the display's refresh, and raise
  it back up to resolution once they've kept up for a while
- show_info: the zoom, iteration limit and frame time in the corner of each view
"""

import collections
import math
import os
import sys
import time
import types

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

# Running the script stops a floor this version started, and replaces one an older version of it started
VERSION = 6
FILE_PREFIX = "mandelbrot"
OBJECT_NAME = "Mandelbrot"
CAMERA_NAME = "Drone_Camera"
# The drone rig, which a click may select without having hit the map
RIG_NAMES = {"Drone", "Drone_Camera", "clip_start", "clip_end"}
# Kept in a module of its own, which outlives this script's namespace and file loads, so running the script again
# finds the running floor to stop it
STATE_MODULE = "_mandelbrot_floor_state"

# The reference orbit is a texture this many texels wide, one complex number per texel
ORBIT_WIDTH = 1024
# Escaping beyond this radius (squared) rather than 2 makes the smooth iteration count smooth
BAILOUT = 1.0e6
# How far toward the camera the floor is drawn, as a share of its distance: in front of the plane mesh by more than a
# depth step at the clip end (1/0.6% for the add-on's 100,000x clip ratio), so the mesh never shows through. The floor
# looks the same, since every point moves along its own view ray.
PULL = 0.99
# The fog's per-channel extinction distances, in fog distances: Earth's air, as tools/fog_look.py (EARTH_EXTINCTION)
EXTINCTION = (0.349, 0.256, 0.179)
# Fully fogged beyond this many fog distances (red is down to 1e-4 there), so those pixels skip the set
FOG_CUTOFF = 9.0 * max(EXTINCTION)
# The reference search: candidates in a disk this many drone heights across around the point below the drone, and
# iterations per frame it spends on them
SEARCH_CANDIDATES = 64
SEARCH_RADIUS = 8.0
SEARCH_STEPS = 250
# A reference further than this many heights from the point below the camera is too far to keep
REFERENCE_REACH = 30.0
# auto_resolution: a frame slower than MISSED_FRAME missed the display's refresh (it took two, 33 ms at 60 Hz; flight
# jitters a few ms around 16.7 without missing any). MISSED_TO_LOWER of the last RECENT_FRAMES lower the resolution a
# step (a lone hitch doesn't; missed frames come between ones that make it, so not in a row), and FAST_FRAMES_TO_RAISE
# in a row without a miss raise it a step. A step up that turns out too slow doubles the wait before trying it again
# (up to MAX_RAISE_WAIT), so a resolution on the edge doesn't pulse.
MISSED_FRAME = 0.025
RECENT_FRAMES = 12
MISSED_TO_LOWER = 2
FAST_FRAMES_TO_RAISE = 60
MAX_RAISE_WAIT = 480
RESOLUTION_STEP = 0.05
MIN_RESOLUTION = 0.2
# The set is about this wide, for the zoom shown and the iteration limit
SET_WIDTH = 3.0
# Past this zoom, float64 (the reference orbit, and where the drone is in the set) runs out of digits: the floor goes
# grainy, then blocky, then still. The add-on version would keep both exactly.
PRECISION_ZOOM = 1.0e12
MAX_ITERATIONS = 50000

DEFAULTS = {"iterations": 200, "iterations_per_decade": 250, "color_density": 0.03, "color_speed": 0.0,
            "filament_glow": 1.0, "smooth_filaments": False, "resolution": 0.5, "auto_resolution": True,
            "show_info": True}

VERTEX_SOURCE = """
void main()
{
    offset = pos;
    gl_Position = viewProjection * vec4(pos * (height * PULL), -height * PULL, 1.0);
}
"""

# Scales the floor, worked out at a lower resolution, up to the view, drawing the same rings so the depth is the floor's
COMPOSITE_VERTEX_SOURCE = """
void main()
{
    gl_Position = viewProjection * vec4(pos * (height * PULL), -height * PULL, 1.0);
    clip = gl_Position;
}
"""

COMPOSITE_FRAGMENT_SOURCE = """
void main()
{
    // Bilinear by hand: the offscreen texture is sampled nearest, which scaled up in blocks that crawled in flight
    ivec2 size = textureSize(floorColor, 0);
    vec2 p = (clip.xy / clip.w * 0.5 + 0.5) * vec2(size) - 0.5;
    ivec2 i = ivec2(floor(p));
    vec2 f = p - floor(p);
    ivec2 top = size - 1;
    vec3 a = texelFetch(floorColor, clamp(i, ivec2(0), top), 0).rgb;
    vec3 b = texelFetch(floorColor, clamp(i + ivec2(1, 0), ivec2(0), top), 0).rgb;
    vec3 c = texelFetch(floorColor, clamp(i + ivec2(0, 1), ivec2(0), top), 0).rgb;
    vec3 d = texelFetch(floorColor, clamp(i + ivec2(1, 1), ivec2(0), top), 0).rgb;
    fragColor = vec4(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), 1.0);
}
"""

FRAGMENT_SOURCE = """
vec2 cmul(vec2 a, vec2 b)
{
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

vec2 orbit_at(int m)
{
    return texelFetch(orbit, ivec2(m % ORBIT_WIDTH, m / ORBIT_WIDTH), 0).xy;
}

void main()
{
    // Where this pixel's floor point is, from the camera, in camera heights; only its distance decides the fog
    float distance = height * sqrt(1.0 + dot(offset, offset));
    vec3 transmission = exp(-distance / (fogDistance * EXTINCTION));

    // This pixel's c, from the reference point's
    vec2 dc = cameraFromReference + offset * unitsPerHeight;
    // A pixel covers this much of the complex plane. Derivatives before any branching: they're undefined where
    // neighboring pixels take different branches.
    float pixel = length(fwidth(offset)) * unitsPerHeight;
    // The iterations this pixel needs: the limit under the drone, where a pixel covers the least of the set (pixelRef),
    // less iterationsPerDecade for every factor of 10 more it covers. Far away, a pixel covers a stretch of the set
    // whose finer detail it can't show anyway.
    int cap = clamp(maxIterations - int(iterationsPerDecade * log(max(pixel / pixelRef, 1.0)) / log(10.0)),
                    min(minIterations, maxIterations), maxIterations);

    int n = 0;
    float r2 = 0.0;
    float edge = 1.0e9;        // the distance from the set, in pixels (smooth filaments)
    if (distance < fogDistance * FOG_CUTOFF) {
        vec2 d = vec2(0.0);    // the pixel's z minus the reference orbit's
        vec2 Z = vec2(0.0);    // the reference orbit's z at m
        vec2 z = vec2(0.0);
#if SMOOTH_FILAMENTS
        vec2 dz = vec2(0.0);   // dz/dc, for the distance estimate
#endif
        int m = 0;
        for (; n < cap; n++) {
#if SMOOTH_FILAMENTS
            dz = 2.0 * cmul(z, dz) + vec2(1.0, 0.0);
#endif
            d = 2.0 * cmul(Z, d) + cmul(d, d) + dc;
            m++;
            Z = orbit_at(m);
            z = Z + d;
            r2 = dot(z, z);
            if (r2 > BAILOUT) {
                break;
            }
            // Rebasing (Zhuoran): once the pixel's orbit is closer to 0 than to the reference's, follow it from the
            // start of the reference orbit instead, where Z is 0, so d stays small next to Z. Also at the reference
            // orbit's end, if it escaped before this pixel.
            if (r2 < dot(d, d) || m >= orbitLength - 1) {
                d = z;
                m = 0;
                Z = vec2(0.0);
            }
        }
#if SMOOTH_FILAMENTS
        if (n < cap) {
            edge = 0.5 * sqrt(r2) * log(r2) / max(length(dz), 1.0e-30) / max(pixel, 1.0e-37);
        }
#endif
    }

    // The smooth iteration count, continuous from band to band, and how many color bands a pixel spans, worked out for
    // every pixel (derivatives again)
    bool escaped = n < cap && r2 > BAILOUT;
    float nu = escaped ? float(n) + 1.0 - log2(0.5 * log(r2) / log(2.0)) : 0.0;
    float t = nu * colorDensity + colorPhase;
    float bands = fwidth(t);
    // Near the set the iteration count climbs steeply: many iterations across a pixel means filaments finer than it.
    // (This used to be the distance estimate, whose derivative cost a third of every iteration.)
#if SMOOTH_FILAMENTS
    float filaments = exp(-edge);
#else
    float filaments = smoothstep(1.0, 6.0, fwidth(nu));
#endif
    // An inside pixel next to escaped ones is most likely a sample that happened to land on a long-lived point among
    // filaments finer than a pixel: far away, these were black specks twinkling over the frost as the drone moved
    bool inside = n >= cap;
    float insideEdge = min(1.0, fwidth(inside ? 1.0 : 0.0));
    vec3 fine = vec3(0.5 + 0.5 * filamentGlow);

    vec3 color;
    if (inside) {
        color = mix(INSIDE, fine, insideEdge);
    }
    else {
        color = 0.5 + 0.5 * cos(6.2831853 * (t + vec3(0.0, 0.33, 0.67)));
        // Color bands and filaments finer than a pixel would flicker as noise: they fade to one color instead, the
        // palette's gray average or white (filament_glow)
        color = mix(color, fine, max(smoothstep(0.3, 1.0, bands), filaments));
    }
    fragColor = vec4(color * transmission + fogColor * (1.0 - transmission), 1.0);
}
"""


def state():
    module = sys.modules.get(STATE_MODULE)
    if module is None:
        module = sys.modules[STATE_MODULE] = types.ModuleType(STATE_MODULE)
        module.floor = None
    return module


def is_mandelbrot_file():
    """The prototype's map: not one built for the add-on's mandelbrot.py (exact mapping), which draws its own floor"""
    obj = bpy.data.objects.get(OBJECT_NAME)
    return (os.path.basename(bpy.data.filepath).startswith(FILE_PREFIX) and obj is not None
            and "mandelbrot_center" in obj and "mandelbrot_c" not in obj)


def setting(obj, name):
    return obj.get(name, DEFAULTS[name])


def world_offset(scene):
    """Where the world origin is in the map's frame (see Keep Drone at Origin), as Python floats"""
    references = getattr(scene, "drone_rig", None)
    return tuple(references.world_offset) if references else (0.0, 0.0, 0.0)


def ring_mesh():
    """The floor around the camera, in camera heights: a fan right below it, then rings sqrt(2) apart out to 2^24
    heights, past any clip end. Each triangle spans less than a factor of sqrt(2) in distance from the camera, so
    float32 interpolates the floor point closely everywhere; one big quad, its corners kilometers away, would blur the
    pattern under the drone."""
    segments = 96
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], 1)
    radii = [2.0 ** (k / 2) for k in range(-12, 49)]
    positions = [(0.0, 0.0)] + [tuple(r * v) for r in radii for v in ring]
    indices = [(0, 1 + i, 1 + (i + 1) % segments) for i in range(segments)]
    for k in range(len(radii) - 1):
        inner, outer = 1 + k * segments, 1 + (k + 1) * segments
        for i in range(segments):
            j = (i + 1) % segments
            indices += [(inner + i, outer + i, outer + j), (inner + i, outer + j, inner + j)]
    return positions, indices


def make_shader(smooth_filaments=False):
    info = gpu.types.GPUShaderCreateInfo()
    info.define("SMOOTH_FILAMENTS", "1" if smooth_filaments else "0")
    info.define("PULL", repr(PULL))
    info.define("ORBIT_WIDTH", str(ORBIT_WIDTH))
    info.define("BAILOUT", repr(BAILOUT))
    info.define("FOG_CUTOFF", repr(FOG_CUTOFF))
    info.define("EXTINCTION", "vec3(%r, %r, %r)" % EXTINCTION)
    info.define("INSIDE", "vec3(0.0, 0.0, 0.0)")
    info.push_constant('MAT4', "viewProjection")
    info.push_constant('VEC2', "cameraFromReference")
    info.push_constant('FLOAT', "height")
    info.push_constant('FLOAT', "unitsPerHeight")
    info.push_constant('FLOAT', "fogDistance")
    info.push_constant('FLOAT', "colorDensity")
    info.push_constant('FLOAT', "colorPhase")
    info.push_constant('FLOAT', "filamentGlow")
    info.push_constant('INT', "maxIterations")
    info.push_constant('INT', "minIterations")
    info.push_constant('INT', "orbitLength")
    info.push_constant('FLOAT', "iterationsPerDecade")
    info.push_constant('FLOAT', "pixelRef")
    info.push_constant('VEC3', "fogColor")
    info.sampler(0, 'FLOAT_2D', "orbit")
    info.vertex_in(0, 'VEC2', "pos")
    interface = gpu.types.GPUStageInterfaceInfo("mandelbrot_floor_interface")
    interface.smooth('VEC2', "offset")
    info.vertex_out(interface)
    info.fragment_out(0, 'VEC4', "fragColor")
    info.vertex_source(VERTEX_SOURCE)
    info.fragment_source(FRAGMENT_SOURCE)
    return gpu.shader.create_from_info(info)


def make_composite_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.define("PULL", repr(PULL))
    info.push_constant('MAT4', "viewProjection")
    info.push_constant('FLOAT', "height")
    info.sampler(0, 'FLOAT_2D', "floorColor")
    info.vertex_in(0, 'VEC2', "pos")
    interface = gpu.types.GPUStageInterfaceInfo("mandelbrot_composite_interface")
    interface.smooth('VEC4', "clip")
    info.vertex_out(interface)
    info.fragment_out(0, 'VEC4', "fragColor")
    info.vertex_source(COMPOSITE_VERTEX_SOURCE)
    info.fragment_source(COMPOSITE_FRAGMENT_SOURCE)
    return gpu.shader.create_from_info(info)


def orbit_of(c, iterations):
    """The orbit of 0 under z -> z^2 + c, in float64, until it escapes (|z| > 2) or for iterations steps"""
    z = 0j
    orbit = [z]
    for _ in range(iterations):
        z = z * z + c
        orbit.append(z)
        if z.real * z.real + z.imag * z.imag > 4.0:
            break
    return orbit


class Search:
    """Looks for a better reference point, a few iterations a frame: the candidate in a disk around the point below the
    drone whose orbit lasts longest. Every pixel whose orbit outlasts the reference's has to go on from its start in
    plain float32, which loses the view's detail at depth, so the reference wants to be as close to the set as can be
    found."""

    def __init__(self, center, radius, iterations):
        # A sunflower spiral fills the disk evenly, the center first
        k = np.arange(SEARCH_CANDIDATES)
        r = radius * np.sqrt(k / SEARCH_CANDIDATES)
        self.c = center + r * np.exp(1j * k * math.pi * (3.0 - math.sqrt(5.0)))
        self.z = np.zeros(SEARCH_CANDIDATES, complex)
        self.alive = np.ones(SEARCH_CANDIDATES, bool)
        self.count = np.full(SEARCH_CANDIDATES, iterations)
        self.orbits = np.zeros((iterations + 1, SEARCH_CANDIDATES), complex)
        self.n = 0
        self.iterations = iterations

    def step(self, steps):
        """Iterate up to steps more. Returns the best candidate's c and orbit once done, else None."""
        for _ in range(steps):
            if self.n >= self.iterations or not self.alive.any():
                best = int(np.argmax(self.count))
                return self.c[best], self.orbits[:self.count[best] + 1, best].tolist()
            self.z = np.where(self.alive, self.z * self.z + self.c, self.z)
            self.n += 1
            self.orbits[self.n] = self.z
            escaped = self.alive & (self.z.real ** 2 + self.z.imag ** 2 > 4.0)
            self.count[escaped] = self.n
            self.alive &= ~escaped
        return None


class Mapping:
    """Where the floor is in the complex plane: a point p on it, in the map's frame, is
    c = center + units * (p - anchor). Kept here while drawing (Blender doesn't let a draw callback write to the
    object) and saved to the Mandelbrot object's properties by the timer. Loops scale it, so the floor looks the same
    after one."""

    def __init__(self, obj):
        self.center = complex(*obj["mandelbrot_center"])
        self.anchor = tuple(obj["mandelbrot_anchor"])
        self.units = float(obj["mandelbrot_units_per_meter"])
        self.unsaved = False
        self.last_camera = None    # the drone camera's place in the map's frame, scale and height, to tell loops by
        self.loops = 0
        self.hooked = False        # hearing about loops from the add-on (hook_addon()) rather than telling them

    def c_at(self, map_point):
        return self.center + self.units * complex(map_point[0] - self.anchor[0], map_point[1] - self.anchor[1])

    def save(self, obj):
        if self.unsaved:
            obj["mandelbrot_center"] = (self.center.real, self.center.imag)
            obj["mandelbrot_anchor"] = self.anchor
            obj["mandelbrot_units_per_meter"] = self.units
            self.unsaved = False

    def apply_loop(self, k, o, loops):
        """loops loops scaled the drone by k about o (in the map's frame): the floor too"""
        self.center, self.anchor, self.units = self.c_at(o), tuple(o), self.units / k
        self.unsaved = True
        self.loops += loops

    def loop_from_drone(self, scene, k, before, after):
        """From the add-on's loop_scale(): the Drone's matrix before and after a loop by k. The loop is the scaling
        after @ before^-1, by k about some point o, whose translation is o (1 - k)."""
        o = (after @ before.inverted()).translation / (1.0 - k)
        offset = world_offset(scene)
        factor = scene.control_settings.loop_factor
        loops = round(math.log(k) / math.log(factor)) if factor > 1.0 else 0
        self.apply_loop(k, (o.x + offset[0], o.y + offset[1]), loops)

    def follow_loops(self, scene):
        """A loop scaled the drone by k about some point o: scale the mapping by k about o too. o comes from where the
        drone camera was and is, p' = o + k (p - o), so whatever the add-on did, in whatever precision, the floor
        follows exactly; only the flight since the last frame is dropped, a frame's worth of motion."""
        camera = bpy.data.objects.get(CAMERA_NAME)
        if camera is None:
            return
        offset = world_offset(scene)
        place = tuple(a + b for a, b in zip(camera.matrix_world.translation, offset))
        scale = camera.matrix_world.to_scale()[0]
        obj = bpy.data.objects[OBJECT_NAME]
        height = camera.matrix_world.translation.z - obj.matrix_world.translation.z
        last, self.last_camera = self.last_camera, (place, scale, height)
        params = getattr(scene, "control_settings", None)
        if (self.hooked or last is None or params is None or params.loop_factor <= 1.0
                or min(scale, last[1], height, last[2]) <= 0.0):
            return
        ratio = math.log(scale / last[1])
        step = math.log(params.loop_factor)
        loops = round(ratio / step)
        if loops == 0 or abs(ratio - loops * step) > 0.25 * step:
            return
        # A loop about the point below (mesh mode, as mandelbrot_config has it) scales the height with the drone. A
        # drone moved by hand, or the scale reset, doesn't.
        if abs(math.log(height / last[2]) - loops * step) > 0.25 * step:
            return
        k = params.loop_factor ** loops
        self.apply_loop(k, tuple((new - k * old) / (1.0 - k) for new, old in zip(place[:2], last[0][:2])), loops)


def hook_addon(mapping):
    """Wrap two of ER_OT_Fly's methods, in every copy of the add-on loaded, while the floor runs:
    - loop_scale: hear about loops as they happen, from the Drone's matrix before and after. Telling a loop afterwards
      from the camera, as Mapping.follow_loops() does, can't tell the loop from the flight around it.
    - click_center_of_viewport: the plane is hidden (see the module's docstring), so a click selects nothing; looking
      at the floor, the click selects the Mandelbrot object, as it would have hit the plane.
    Returns a function that puts the add-on back."""
    patched = []
    for cls in {id(c): c for c in (getattr(m, "ER_OT_Fly", None) for m in list(sys.modules.values()))
                if isinstance(c, type)}.values():
        module = sys.modules.get(cls.__module__)
        original_loop = cls.__dict__.get("loop_scale")
        original_click = cls.__dict__.get("click_center_of_viewport")
        if (module is None or original_loop is None or original_click is None
                or getattr(original_loop, "mandelbrot_original", None)):
            continue

        def loop_scale(operator, loop_factor, original=original_loop, module=module):
            drone = getattr(module, "drone_obj", None)
            before = drone.matrix_world.copy() if drone else None
            result = original(operator, loop_factor)
            if before is not None and loop_factor != 1.0:
                mapping.loop_from_drone(bpy.context.scene, loop_factor, before, drone.matrix_world)
            return result

        def click_center_of_viewport(operator, context, original=original_click):
            result = original(operator, context)
            select_floor_if_looking_at_it()
            return result

        loop_scale.mandelbrot_original = original_loop
        click_center_of_viewport.mandelbrot_original = original_click
        cls.loop_scale = loop_scale
        cls.click_center_of_viewport = click_center_of_viewport
        patched.append((cls, original_loop, original_click))
    mapping.hooked = bool(patched)

    def unhook():
        for cls, original_loop, original_click in patched:
            cls.loop_scale = original_loop
            cls.click_center_of_viewport = original_click
        mapping.hooked = False
    return unhook


def select_floor_if_looking_at_it():
    """After the add-on's click: if it selected nothing (but the drone rig) and the drone camera looks down at the
    floor, select the Mandelbrot object and make it active, so its scaling config applies"""
    obj = bpy.data.objects.get(OBJECT_NAME)
    camera = bpy.data.objects.get(CAMERA_NAME)
    if obj is None or camera is None:
        return
    if any(o.name not in RIG_NAMES for o in bpy.context.selected_objects):
        return
    forward = camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    if forward.z >= 0.0 or camera.matrix_world.translation.z <= obj.matrix_world.translation.z:
        return
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


class Floor:
    version = VERSION

    def __init__(self):
        self.shaders = {False: make_shader(False), True: make_shader(True)}
        self.composite_shader = make_composite_shader()
        positions, indices = ring_mesh()
        self.batch = batch_for_shader(self.shaders[False], 'TRIS', {"pos": positions}, indices=indices)
        self.composite_batch = batch_for_shader(self.composite_shader, 'TRIS', {"pos": positions}, indices=indices)
        self.offscreens = {}       # by size, for the lower resolution pass
        self.resolution = None     # auto_resolution's, a multiple of RESOLUTION_STEP
        self.fast_frames = 0
        self.recent_slow = collections.deque(maxlen=RECENT_FRAMES)
        self.raise_wait = FAST_FRAMES_TO_RAISE
        self.raised = False        # the last step was up, so slowing down now means it was one too far
        self.mapping = Mapping(bpy.data.objects[OBJECT_NAME])
        self.reference = None      # c, orbit, texture, and the units per height it was found at
        self.search = None
        self.searched = None       # where the last finished search was, so a still drone doesn't keep searching
        self.last_update = None
        self.last_draw = None
        self.frame_time = None
        self.max_iterations = DEFAULTS["iterations"]
        self.handles = []
        self.timer = None
        self.unhook = None

    # ----- the reference orbit -----

    def set_reference(self, c, orbit, units_per_height):
        rows = (len(orbit) + ORBIT_WIDTH - 1) // ORBIT_WIDTH
        data = np.zeros((rows * ORBIT_WIDTH, 2), np.float32)
        z = np.asarray(orbit, complex)
        data[:len(orbit), 0], data[:len(orbit), 1] = z.real, z.imag
        # The texture is made when it's first drawn, where there's a GPU context
        self.reference = {"c": c, "length": len(orbit), "data": data, "rows": rows, "texture": None,
                          "units_per_height": units_per_height}

    def texture(self):
        reference = self.reference
        if reference["texture"] is None:
            rows = reference["rows"]
            buffer = gpu.types.Buffer('FLOAT', rows * ORBIT_WIDTH * 2, reference["data"].ravel())
            reference["texture"] = gpu.types.GPUTexture((ORBIT_WIDTH, rows), format='RG32F', data=buffer)
        return reference["texture"]

    def update_reference(self, below, units_per_height):
        """Keep a reference near below (the point under the drone), searching for a better one all along"""
        reference = self.reference
        if reference is None or abs(reference["c"] - below) > REFERENCE_REACH * units_per_height:
            # None close enough: start with the point itself, which the search then improves on
            self.set_reference(below, orbit_of(below, self.max_iterations), units_per_height)
            self.search = None
        if self.search is None:
            if self.searched is not None:
                c, units = self.searched
                if abs(c - below) < units and 0.9 < units_per_height / units < 1.1:
                    return
            self.search = Search(below, SEARCH_RADIUS * units_per_height, self.max_iterations)
            self.searched = (below, units_per_height)
        found = self.search.step(SEARCH_STEPS)
        if found:
            c, orbit = found
            reference = self.reference
            far = abs(reference["c"] - below) > 0.5 * REFERENCE_REACH * units_per_height
            rescaled = not 0.25 < units_per_height / reference["units_per_height"] < 4.0
            if len(orbit) >= reference["length"] or far or rescaled:
                self.set_reference(c, orbit, units_per_height)
            self.search = None

    # ----- per frame -----

    def update(self, scene, obj):
        """Before every view draws, and from the timer. Loops are followed every time, so no view ever draws a frame
        with the mapping from before one; the rest only once a frame."""
        self.mapping.follow_loops(scene)
        now = time.perf_counter()
        if self.last_update is not None and now - self.last_update < 0.004:
            return
        self.last_update = now
        camera = bpy.data.objects.get(CAMERA_NAME)
        if camera is None:
            return
        offset = world_offset(scene)
        location = camera.matrix_world.translation
        height = location.z - obj.matrix_world.translation.z
        if height <= 0.0:
            return
        units_per_height = self.mapping.units * height
        zoom = SET_WIDTH / (2.0 * units_per_height)
        self.max_iterations = int(min(MAX_ITERATIONS, setting(obj, "iterations")
                                      + setting(obj, "iterations_per_decade") * math.log10(max(zoom, 1.0))))
        below = self.mapping.c_at((location.x + offset[0], location.y + offset[1]))
        self.update_reference(below, units_per_height)

    def draw(self):
        context = bpy.context
        scene = context.scene
        obj = bpy.data.objects.get(OBJECT_NAME)
        region_data = context.region_data
        if obj is None or region_data is None or not is_mandelbrot_file():
            return
        self.update(scene, obj)
        if self.reference is None:
            return
        # Frame time, between draws of the view looking through the drone camera (or any view, without one)
        if region_data.view_perspective == 'CAMERA' or not self.frame_time:
            now = time.perf_counter()
            if self.last_draw is not None:
                interval = now - self.last_draw
                self.frame_time = interval if self.frame_time is None or interval > 0.5 else (
                    0.9 * self.frame_time + 0.1 * interval)
                # Only frames drawn one after another, as in flight: not a redraw after a pause
                if interval < 0.1:
                    self.adjust_resolution(obj, interval)
            self.last_draw = now

        view = region_data.view_matrix
        camera_location = view.inverted().translation
        height = camera_location.z - obj.matrix_world.translation.z
        if height <= 0.0:
            return
        # The view and projection without the camera's translation: the floor is drawn from the camera, in camera
        # heights, so its numbers are small wherever the drone is
        rotation = view.to_3x3().to_4x4()
        view_projection = region_data.window_matrix @ rotation

        offset = world_offset(scene)
        here = self.mapping.c_at((camera_location.x + offset[0], camera_location.y + offset[1]))
        from_reference = here - self.reference["c"]
        units_per_height = self.mapping.units * height
        camera = bpy.data.objects.get(CAMERA_NAME)
        drone_scale = camera.matrix_world.to_scale()[0] if camera else 1.0
        fog_color = tuple(scene.get("fog_color", (0.114, 0.352, 0.913)))[:3]

        resolution = self.current_resolution(obj)
        region = context.region
        width, height_pixels = max(1, round(region.width * resolution)), max(1, round(region.height * resolution))
        offscreen = None
        if resolution < 1.0:
            offscreen = self.offscreens.get((width, height_pixels))
            if offscreen is None:
                # Kept for each size auto_resolution moves between, a handful
                if len(self.offscreens) > 8:
                    self.offscreens = {}
                offscreen = self.offscreens[(width, height_pixels)] = gpu.types.GPUOffScreen(
                    width, height_pixels, format='RGBA16F')

        shader = self.shaders[bool(setting(obj, "smooth_filaments"))]
        shader.bind()
        shader.uniform_float("viewProjection", view_projection)
        shader.uniform_float("cameraFromReference", (from_reference.real, from_reference.imag))
        shader.uniform_float("height", height)
        shader.uniform_float("unitsPerHeight", units_per_height)
        shader.uniform_float("fogDistance", float(scene.get("fog_distance", 23000.0)) * drone_scale)
        shader.uniform_float("colorDensity", float(setting(obj, "color_density")))
        shader.uniform_float("colorPhase", (time.time() * float(setting(obj, "color_speed"))) % 1.0)
        shader.uniform_float("filamentGlow", float(setting(obj, "filament_glow")))
        shader.uniform_int("maxIterations", self.max_iterations)
        shader.uniform_int("minIterations", int(setting(obj, "iterations")))
        shader.uniform_float("iterationsPerDecade", float(setting(obj, "iterations_per_decade")))
        # What a pixel right under the camera covers (the least any does): the camera height times a pixel's angle
        # (from the projection), along both axes as fwidth() measures it
        pixel_angle = 2.0 / (region_data.window_matrix[1][1] * height_pixels)
        shader.uniform_float("pixelRef", math.sqrt(2.0) * pixel_angle * units_per_height)
        shader.uniform_int("orbitLength", self.reference["length"])
        shader.uniform_float("fogColor", fog_color)
        shader.uniform_sampler("orbit", self.texture())
        if offscreen is None:
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            self.batch.draw(shader)
        else:
            # The set at the lower resolution, on the fog color (all the floor's horizon is), then scaled up to the
            # view by drawing the floor again, which tests and writes the view's depth
            with offscreen.bind():
                gpu.state.active_framebuffer_get().clear(color=(*fog_color, 1.0))
                gpu.state.depth_test_set('NONE')
                self.batch.draw(shader)
            composite = self.composite_shader
            composite.bind()
            composite.uniform_float("viewProjection", view_projection)
            composite.uniform_float("height", height)
            composite.uniform_sampler("floorColor", offscreen.texture_color)
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            self.composite_batch.draw(composite)
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set('NONE')

    def current_resolution(self, obj):
        top = min(1.0, max(MIN_RESOLUTION, float(setting(obj, "resolution"))))
        if not setting(obj, "auto_resolution"):
            return top
        if self.resolution is None or self.resolution > top:
            self.resolution = top
        return self.resolution

    def adjust_resolution(self, obj, interval):
        """auto_resolution, after each frame of interval seconds (see MISSED_FRAME)"""
        if not setting(obj, "auto_resolution"):
            return
        top = min(1.0, max(MIN_RESOLUTION, float(setting(obj, "resolution"))))
        current = self.current_resolution(obj)
        missed = interval > MISSED_FRAME
        self.recent_slow.append(missed)
        self.fast_frames = 0 if missed else self.fast_frames + 1
        if sum(self.recent_slow) >= MISSED_TO_LOWER and current > MIN_RESOLUTION:
            lower = round((current - RESOLUTION_STEP) / RESOLUTION_STEP) * RESOLUTION_STEP
            self.resolution = max(MIN_RESOLUTION, lower)
            self.raise_wait = min(MAX_RAISE_WAIT, self.raise_wait * 2) if self.raised else FAST_FRAMES_TO_RAISE
            self.raised = False
            self.recent_slow.clear()
            self.fast_frames = 0
        elif self.fast_frames >= self.raise_wait and current < top:
            self.resolution = min(top, current + RESOLUTION_STEP)
            self.raised = True
            self.fast_frames = 0

    def draw_info(self):
        obj = bpy.data.objects.get(OBJECT_NAME)
        if obj is None or not setting(obj, "show_info") or self.reference is None or not is_mandelbrot_file():
            return
        reference = self.reference
        zoom = SET_WIDTH / (2.0 * reference["units_per_height"])
        frame = f"{self.frame_time * 1000:.1f} ms/frame" if self.frame_time else ""
        if zoom > PRECISION_ZOOM:
            frame += "  past float64 precision: climb back up"
        text = (f"Mandelbrot  zoom {zoom:.2e}  iterations {self.max_iterations}  "
                f"resolution {self.current_resolution(obj):.2f}{' auto' if setting(obj, 'auto_resolution') else ''}  "
                f"reference {reference['length'] - 1}  loops {self.mapping.loops:+d}  {frame}")
        blf.size(0, 13)
        blf.color(0, 1.0, 1.0, 1.0, 0.85)
        blf.position(0, 12, 12, 0)
        blf.draw(0, text)

    # ----- start and stop -----

    def start(self):
        self.unhook = hook_addon(self.mapping)
        # Every setting on the object, so the ones the map was built without show in its Custom Properties too
        obj = bpy.data.objects[OBJECT_NAME]
        for name, value in DEFAULTS.items():
            if name not in obj:
                obj[name] = value
        # Hidden while the floor draws in its place (see the module's docstring); put back by stop()
        if obj.display_type != 'BOUNDS':
            obj["mandelbrot_display"] = obj.display_type
            obj.display_type = 'BOUNDS'
        self.handles = [
            bpy.types.SpaceView3D.draw_handler_add(self.draw, (), 'WINDOW', 'POST_VIEW'),
            bpy.types.SpaceView3D.draw_handler_add(self.draw_info, (), 'WINDOW', 'POST_PIXEL'),
        ]
        self.timer = self.redraw
        bpy.app.timers.register(self.timer, persistent=True)
        redraw_views()

    def stop(self):
        obj = bpy.data.objects.get(OBJECT_NAME)
        if obj is not None and is_mandelbrot_file():
            self.mapping.save(obj)
            obj.display_type = obj.get("mandelbrot_display", 'TEXTURED')
        for handle in self.handles:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
        self.handles = []
        if self.timer and bpy.app.timers.is_registered(self.timer):
            bpy.app.timers.unregister(self.timer)
        self.timer = None
        if self.unhook:
            self.unhook()
            self.unhook = None
        redraw_views()

    def redraw(self):
        """60 times a second: follow the drone, save the mapping after loops, and keep color cycling moving when
        nothing else redraws the views"""
        obj = bpy.data.objects.get(OBJECT_NAME)
        if obj is not None and is_mandelbrot_file():
            self.update(bpy.context.scene, obj)
            self.mapping.save(obj)
            if setting(obj, "color_speed"):
                redraw_views()
        return 1.0 / 60.0


def redraw_views():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def popup(title, lines, icon='INFO'):
    def draw(self, _context):
        for line in lines:
            self.layout.label(text=line)
    bpy.context.window_manager.popup_menu(draw, title=title, icon=icon)


def main():
    if not is_mandelbrot_file():
        popup("Mandelbrot floor: nothing done", [
            f"This file ({os.path.basename(bpy.data.filepath) or 'unsaved'}) isn't mandelbrot.blend,",
            f"or it has no {OBJECT_NAME} object, or the add-on draws its floor (mandelbrot_exact.blend).",
            "Open ~/blender_tests/mandelbrot/mandelbrot.blend and run this again."], icon='ERROR')
        return
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    module = state()
    replaced = False
    if module.floor is not None:
        running = getattr(module.floor, "version", 1)
        module.floor.stop()
        module.floor = None
        if running == VERSION:
            popup("Mandelbrot floor stopped", ["Run the script again to draw the floor again."])
            return
        replaced = True

    module.floor = Floor()
    module.floor.start()
    center, units = module.floor.mapping.center, module.floor.mapping.units
    popup("Mandelbrot floor updated" if replaced else "Mandelbrot floor started", [
        "Drawing the Mandelbrot set on the floor in every 3D view (Solid and Rendered).",
        f"Under the map's origin: c = {center.real:.12g} {center.imag:+.12g}i, {1 / units:,.0f} m per unit.",
        "Click the floor and hold the click to fly with mandelbrot_config: auto scale and loops by 2.",
        "Settings: the Mandelbrot object's custom properties (iterations, colors, show_info).",
        "Run the script again to stop."])


if __name__ == "__main__":
    main()
