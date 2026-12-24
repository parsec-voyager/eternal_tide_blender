"""Mandelbrot floors: a flat floor painted with the Mandelbrot set, per pixel on the GPU, that the drone can dive into
for as long as the numbers hold out.

The floor is the plane through the map's object's origin (the scene's "mandelbrot_object"), the real axis along world X
and the imaginary along Y. A point p of it, in the map's frame (world location + scene.drone_rig.world_offset, see
Keep Drone at Origin), is

    c = center + units * (p - anchor)

Where the floor is in the complex plane is kept exactly, like an endless map's anchor (see endless.py), by the core
(eternal_return_core's MandelbrotPlace): center in fixed point, with as many bits as the zoom needs, anchor a point of
the floor near the drone, and units (complex units per meter) as a mantissa and an exponent. Every loop the drone makes,
about whatever point, scales the floor's mapping by the loop factor about the same point (loop(), from
ER_OT_Fly.loop_scale()): the set isn't self-similar, so only that keeps the view the same through a loop. The anchor
moves to the loop's pivot, so the drone is never far from it and its distance from it always fits a float64.

Drawing (a viewport draw handler, so in Solid and Rendered mode alike): each pixel's c is a reference point's plus a
small offset. The GPU iterates, in float32, only how far the pixel's orbit is from the reference orbit (perturbation,
with Zhuoran's rebasing), and the core iterates the reference orbit exactly (its MandelbrotOrbit), in fixed point with
enough bits for the zoom, a chunk a frame. A search keeps looking for a longer-lived reference near the drone, iterating
its candidates as offsets from the current reference.

Deep down, a pixel's offset from the reference is far smaller than float32's smallest number, about 1e-38: the GPU gets
the offsets in units of about the view's size instead (2^scaleExponent), and keeps each pixel's offset from the
reference orbit scaled, with an exponent of its own, until it's grown big enough to be a float32 by itself. And the
deeper, the more iterations a pixel needs: while a pixel's offset is tiny next to the reference orbit, advancing it is
all but linear, so many iterations combine into one jump, which the GPU takes from tables (skip-ahead, bilinear
approximation, the core's skip_tables()). The CPU's float64 offsets (the search, the tables, the reference's distance)
run out at a zoom of about 1e300.

The map's object is a plane mesh at the floor, displayed as its bounds (drawn, it fought the floor for depth): what auto
scale measures to, in mesh mode, so loops happen about the point under the drone. A click that hits nothing while the
drone camera looks down at the floor selects it (select_floor_if_looking_at_it(), from ER_OT_Fly.click()).

The object's custom properties:
- mandelbrot_c, mandelbrot_anchor, mandelbrot_scale: the mapping (see Mapping), written by every loop
- mandelbrot_version: counts the mapping's writes, so an undo, which puts an older mapping back, is noticed
- iterations, iterations_per_decade: the iteration limit under the drone, raised by iterations_per_decade for every
  factor of 10 of zoom; a pixel covering 10 times more of the set gets iterations_per_decade fewer
- palette: "earth" (the set is land, the rest ocean, shallow near the coast and deep far from it) or "rainbow"
  (bands of color by iteration count; color_density, color_speed and filament_glow are for it)
- color_density (color cycles per iteration), color_speed (palette cycles per second)
- filament_glow: the color of filaments and color bands finer than a pixel, from the palette's gray (0) to white (1)
- smooth_filaments: tell those filaments by the distance estimate (smooth, about a quarter slower) rather than by how
  fast the iteration count climbs across a pixel (in 2 x 2 pixel blocks); down to zooms of about 1e28, past which
  the distance estimate's derivative overflows a float32
- skip_ahead: jump many iterations at once while a pixel's orbit stays close to the reference's (the core's
  skip_tables())
- resolution: the share of the view's pixels, across and down, the set is worked out at, scaled up to the view
- auto_resolution: lower the resolution while frames miss the display's refresh, and raise it back up to resolution
  once they've kept up for a while (auto_resolution.py)
- show_info: the zoom, iterations, resolution and frame time in the corner of each view
"""

import math
import time

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

# The engine in Rust (the eternal_return_core wheel's, which the add-on ships)
from eternal_return_core import _native

try:
    from . import auto_resolution
except ImportError:          # tests import it by itself
    import auto_resolution

CENTER = "mandelbrot_c"
ANCHOR = "mandelbrot_anchor"
SCALE = "mandelbrot_scale"
VERSION = "mandelbrot_version"
# On the scene: the name of the map's object, so drawing finds it without looking through every object
SCENE_KEY = "mandelbrot_object"
CAMERA_NAME = "Drone_Camera"
# The drone rig, which a click may select without having hit the map
RIG_NAMES = {"Drone", "Drone_Camera", "clip_end"}

# The reference orbit is a texture this many texels wide, one complex number per texel
ORBIT_WIDTH = 1024
# Escaping beyond this radius (squared) rather than 2 makes the smooth iteration count smooth
BAILOUT = 1.0e6
# How far toward the camera the floor is drawn, as a share of its distance, so nothing at the floor's own depth shows
# through. The floor looks the same, since every point moves along its own view ray.
PULL = 0.99
# The fog's per-channel extinction distances, in fog distances: Earth's air, as tools/fog_look.py (EARTH_EXTINCTION)
EXTINCTION = (0.349, 0.256, 0.179)
# Fully fogged beyond this many fog distances (red is down to 1e-4 there), so those pixels skip the set
FOG_CUTOFF = 9.0 * max(EXTINCTION)
# The skip-ahead tables (the core's skip_tables()) hold for offsets of the pixel's c from the reference's up to BLA_NEAR
# drone heights (the floor near the camera, where iteration counts are highest), with room for the view to zoom out
# twice as far before they're rebuilt. Its textures are BLA_WIDTH texels wide.
BLA_NEAR = 40.0
BLA_WIDTH = 1024
# Offsets are scaled on the GPU while 2^scaleExponent is under 2^SCALED_BELOW (float32 holds down to about 2^-126)
SCALED_BELOW = -96
# The set is about this wide, for the zoom shown and the iteration limit
SET_WIDTH = 3.0
# Past this zoom the CPU's float64 offsets (the search, the skip-ahead tables) underflow
FLOAT64_ZOOM = 1.0e300
MAX_ITERATIONS = 50000

DEFAULTS = {"iterations": 200, "iterations_per_decade": 250, "palette": "earth", "color_density": 0.03,
            "color_speed": 0.0, "filament_glow": 1.0, "smooth_filaments": False, "skip_ahead": True, "resolution": 0.5,
            "auto_resolution": True, "show_info": True}

PALETTES = ("rainbow", "earth")
# The earth palette, in sRGB (as a color picker shows them): ocean from deep to the surf at the coast, shoals (coast
# finer than a pixel), beach, land
EARTH_COLORS = {"DEEP_OCEAN": (6, 24, 64), "OCEAN": (16, 62, 132), "SHALLOW": (32, 156, 190), "SURF": (128, 214, 214),
                "SHOALS": (150, 212, 200), "BEACH": (222, 204, 160), "LAND": (58, 104, 44)}


def srgb_to_linear(rgb):
    """An sRGB color, 0 to 255, as linear floats: the floor's output is color managed, so it writes linear colors"""
    def channel(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(channel(c) for c in rgb)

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

// An offset's size, measured without squaring it: the GPU flushes numbers under about 1e-38 to 0, so the squares of
// an offset under about 1e-19 vanish. length() of one was 0, its log2 -infinity, under every skip-ahead radius: every
// jump was taken, wrong, in a square of floor around the reference (a diamond, with the view turned) from about 1e18,
// and the whole view went flat from 1e21.
float max_part(vec2 v)
{
    return max(abs(v.x), abs(v.y));
}

// log2 |v|, from its bigger part
float log2_size(vec2 v)
{
    float big = max_part(v);
    if (big == 0.0) {
        return -1.0e30;
    }
    vec2 unit = v / big;
    return log2(big) + 0.5 * log2(dot(unit, unit));
}

void main()
{
    // Where this pixel's floor point is, from the camera, in camera heights; only its distance decides the fog
    float distance = height * sqrt(1.0 + dot(offset, offset));
    vec3 transmission = exp(-distance / (fogDistance * EXTINCTION));

    // This pixel's c, from the reference point's, in units of 2^scaleExponent (about the view's size under the drone),
    // so it's an ordinary number at any depth
    vec2 dc = cameraFromReference + offset * unitsPerHeight;
    // A pixel covers this much of the complex plane, in the same units. Derivatives before any branching: they're
    // undefined where neighboring pixels take different branches.
    float pixel = length(fwidth(offset)) * unitsPerHeight;
    // The iterations this pixel needs: the limit under the drone, where a pixel covers the least of the set (pixelRef),
    // less iterationsPerDecade for every factor of 10 more it covers. Far away, a pixel covers a stretch of the set
    // whose finer detail it can't show anyway.
    int cap = clamp(maxIterations - int(iterationsPerDecade * log(max(pixel / pixelRef, 1.0)) / log(10.0)),
                    min(minIterations, maxIterations), maxIterations);

    int n = 0;
    float r2 = 0.0;
    bool escaped = false;
    float edge = 1.0e9;        // the distance from the set, in pixels (smooth filaments)
    if (distance < fogDistance * FOG_CUTOFF) {
        // The pixel's z minus the reference orbit's, d, in one of two forms. Deep down it starts far below float32's
        // smallest numbers, so it's kept scaled: d = dS 2^(scaleExponent + k), dS renormalized as it grows. Once d
        // fits a float32 by itself it's kept as d. (Squared, a scaled d's square is far smaller still and, under
        // float32's smallest, rightly nothing.)
        bool scaled = scaleExponent < SCALED_BELOW;
        vec2 dS = vec2(0.0);
        int k = 0;
        vec2 d = vec2(0.0);
        vec2 dcU = ldexp(dc, ivec2(scaleExponent));
        vec2 Z = vec2(0.0);    // the reference orbit's z at m
        vec2 z = vec2(0.0);
        vec2 dz = vec2(0.0);   // dz/dc, for the distance estimate (smooth filaments, not scaled)
        int m = 0;
        // Skip-ahead's tables hold for offsets from the reference up to blaCMax (near the camera). A pixel stops
        // trying once its offset is past every jump's radius, until it's rebased.
        bool skip = blaLevels > 0 && dot(dc, dc) <= blaCMax2;
        while (n < cap) {
            int steps = 0;
            if (skip && m > 0) {
                // log2 of the offset's size (unscaled), what the tables' radii are kept as: only worked out here, as
                // the plain iterations at an orbit's end are most of the work
                float logSize = scaled ? log2_size(dS) + float(scaleExponent + k) : log2_size(d);
                // Skip-ahead (the core's skip_tables()): the biggest jump of 2, 4, 8, ... iterations from m whose table
                // entry holds for an offset this size, within the iterations left. Jumps of 2^j start at m = 1 + i 2^j,
                // so only those up to the trailing zeros of m - 1 start here. A jump is
                // d -> A d + B dc, on whichever form the offset is in.
                int first = m - 1;
                int jump = blaLevels - 1;
                if (first > 0) {
                    int zeros = 0;
                    while (((first >> zeros) & 1) == 0) {
                        zeros++;
                    }
                    jump = min(jump, zeros);
                }
                for (; jump >= 1 && steps == 0; jump--) {
                    int entry = first >> jump;
                    if (entry >= (blaCount >> jump) || (1 << jump) > cap - n) {
                        continue;
                    }
                    int i = blaSpan - (blaSpan >> jump) + entry;
                    ivec2 at = ivec2(i % BLA_WIDTH, i / BLA_WIDTH);
                    if (logSize < texelFetch(blaLogR, at, 0).x) {
                        vec4 ab = texelFetch(blaAB, at, 0);
                        if (scaled) {
                            // A jump's A can be up to 1e30: dS brought down to about 1 first, so the product fits a
                            // float32, and again after. Measured by its bigger part, not length(), whose squares
                            // overflow a float32 past 1e19.
                            int down = max(0, int(floor(log2(max(max(abs(dS.x), abs(dS.y)), 1.0e-30)))));
                            dS = ldexp(dS, ivec2(-down));
                            k += down;
                            dS = cmul(ab.xy, dS) + cmul(ab.zw, ldexp(dc, ivec2(-k)));
                            down = max(0, int(floor(log2(max(max(abs(dS.x), abs(dS.y)), 1.0e-30)))));
                            dS = ldexp(dS, ivec2(-down));
                            k += down;
                        }
                        else {
                            // B dc in dc's units first: dc itself is under float32's smallest numbers deep down (the
                            // GPU makes those 0), but B can be big enough to make B dc count
                            d = cmul(ab.xy, d) + ldexp(cmul(ab.zw, dc), ivec2(scaleExponent));
                        }
                        dz = cmul(ab.xy, dz) + ab.zw;
                        steps = 1 << jump;
                    }
                }
                skip = steps > 0 || logSize < blaMaxLogR;
            }
            if (steps == 0) {
#if SMOOTH_FILAMENTS
                dz = 2.0 * cmul(z, dz) + vec2(1.0, 0.0);
#endif
                if (scaled) {
                    dS = 2.0 * cmul(Z, dS) + ldexp(cmul(dS, dS), ivec2(scaleExponent + k)) + ldexp(dc, ivec2(-k));
                }
                else {
                    d = 2.0 * cmul(Z, d) + cmul(d, d) + dcU;
                }
                steps = 1;
            }
            if (scaled && dot(dS, dS) > 1.8e19) {
                dS = ldexp(dS, ivec2(-32));
                k += 32;
            }
            // Big enough to be a float32 by itself
            if (scaled && scaleExponent + k >= SCALED_BELOW) {
                d = ldexp(dS, ivec2(scaleExponent + k));
                scaled = false;
            }
            m += steps;
            n += steps;
            Z = orbit_at(m);
            vec2 dNow = scaled ? ldexp(dS, ivec2(scaleExponent + k)) : d;
            z = Z + dNow;
            r2 = dot(z, z);
            if (r2 > BAILOUT) {
                escaped = true;
                break;
            }
            // Rebasing (Zhuoran): once the pixel's orbit is closer to 0 than to the reference's, follow it from the
            // start of the reference orbit instead, where Z is 0, so d stays small next to Z. Also at the reference
            // orbit's end, if it escaped before this pixel. Compared by their bigger parts, which tiny offsets keep
            // (both squares would be 0, and the pixel never rebased).
            if (max_part(z) < max_part(dNow) || m >= orbitLength - 1) {
                d = z;
                scaled = false;
                m = 0;
                Z = vec2(0.0);
                skip = blaLevels > 0 && dot(dc, dc) <= blaCMax2;
            }
        }
#if SMOOTH_FILAMENTS
        if (escaped && scaleExponent >= SCALED_BELOW) {
            float pixelUnscaled = pixel * exp2(float(scaleExponent));
            edge = 0.5 * sqrt(r2) * log(r2) / max(length(dz), 1.0e-30) / max(pixelUnscaled, 1.0e-37);
        }
#endif
    }

    // The smooth iteration count, continuous from band to band, and how many color bands a pixel spans, worked out for
    // every pixel (derivatives again). n counts the iteration that escaped, so it's n - log2(log2 |z|).
    float nu = escaped ? float(n) - log2(0.5 * log(r2) / log(2.0)) : 0.0;
    float t = nu * colorDensity + colorPhase;
    float bands = fwidth(t);
    // Near the set the iteration count climbs steeply: many iterations across a pixel means filaments finer than it.
    // The distance estimate (smooth filaments) needs dz/dc, which overflows a float32 deep down.
#if SMOOTH_FILAMENTS
    float filaments = scaleExponent >= SCALED_BELOW ? exp(-edge) : smoothstep(1.0, 6.0, fwidth(nu));
#else
    float filaments = smoothstep(1.0, 6.0, fwidth(nu));
#endif
    // An inside pixel next to escaped ones is most likely a sample that happened to land on a long-lived point among
    // filaments finer than a pixel: far away, these were black specks twinkling over the frost as the drone moved
    bool inside = !escaped;
    float insideEdge = min(1.0, fwidth(inside ? 1.0 : 0.0));
    vec3 fine = vec3(0.5 + 0.5 * filamentGlow);

    vec3 color;
    if (palette == PALETTE_EARTH) {
        // The set is land, the rest ocean: deep far from the coast, shallow near it. How far from the coast, in camera
        // heights: about 1 / (ln 2 times how fast the smooth iteration count climbs across the floor), the distance
        // estimate, so the shallows keep their size next to the drone at every depth.
        float coast = (pixel / unitsPerHeight) / max(0.6931472 * fwidth(nu), 1.0e-30);
        float depth = clamp((log2(coast) + 9.0) / 9.0, 0.0, 1.0);
        color = mix(SURF, SHALLOW, smoothstep(0.0, 0.25, depth));
        color = mix(color, OCEAN, smoothstep(0.2, 0.65, depth));
        color = mix(color, DEEP_OCEAN, smoothstep(0.55, 1.0, depth));
        // Coast finer than a pixel: the set's filaments, as thin as can be, in water as shallow as it gets, so shoals
        color = mix(color, SHOALS, filaments);
        if (inside) {
            color = mix(LAND, BEACH, insideEdge);
        }
    }
    else if (inside) {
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


# ----- the mapping -----

class Mapping:
    """Where the floor is in the complex plane (see the module's docstring), read from the map's object and written
    back: the core's MandelbrotPlace works it out"""

    def __init__(self, obj):
        self.place = _native.MandelbrotPlace(obj[CENTER], tuple(obj[ANCHOR]), obj[SCALE])
        self.version = obj.get(VERSION, 0)

    @staticmethod
    def write_new(obj, center, units_per_meter, anchor=(0.0, 0.0)):
        """Give obj a mapping: center a complex float (exact as a binary fraction), units_per_meter a float"""
        center = complex(center)
        write_place(obj, _native.MandelbrotPlace.made((center.real, center.imag), units_per_meter, anchor))

    def loop(self, k, pivot):
        """The drone was scaled by k about pivot (a map point): scale the mapping by k about it too"""
        self.place = self.place.looped(k, pivot)

    def save(self, obj):
        self.version = write_place(obj, self.place)


def write_place(obj, place):
    """A MandelbrotPlace as obj's properties. Returns their new version"""
    obj[CENTER], obj[ANCHOR], obj[SCALE] = place.texts()
    obj[VERSION] = obj.get(VERSION, 0) + 1
    return obj[VERSION]


# ----- the map's object and its mapping -----

_mappings = {}       # object name -> Mapping, the one loops change and drawing reads
_floor = None        # the Floor drawing (its shaders and reference orbit), for one object


def floor_object(scene):
    """The scene's Mandelbrot floor object, or None"""
    name = scene.get(SCENE_KEY) if scene else None
    obj = scene.objects.get(name) if name else None
    return obj if obj is not None and CENTER in obj else None


def mapping_of(obj):
    """obj's Mapping, read again if its properties changed under it (an undo)"""
    mapping = _mappings.get(obj.name)
    if mapping is None or mapping.version != obj.get(VERSION, 0):
        mapping = _mappings[obj.name] = Mapping(obj)
    return mapping


def world_offset(scene):
    """Where the world origin is in the map's frame (see Keep Drone at Origin), as Python floats"""
    drone_rig = getattr(scene, "drone_rig", None)
    return tuple(drone_rig.world_offset) if drone_rig else (0.0, 0.0, 0.0)


def setting(obj, name):
    return obj.get(name, DEFAULTS[name])


def loop(scene, k, pivot):
    """From ER_OT_Fly.loop_scale(): the drone was scaled by k about pivot (world space). The scene's floor
    follows, whatever was selected: a floor that didn't would look k times smaller or bigger after the loop."""
    obj = floor_object(scene)
    if obj is None or k == 1.0:
        return
    offset = world_offset(scene)
    mapping = mapping_of(obj)
    mapping.loop(k, (pivot[0] + offset[0], pivot[1] + offset[1]))
    mapping.save(obj)


def select_floor_if_looking_at_it(scene, camera):
    """From ER_OT_Fly.click(), after its click at the view's center: if it selected nothing (but the drone rig)
    and the drone camera looks down at the floor, select the floor's object and make it active, as a click would have if
    its plane were drawn"""
    obj = floor_object(scene)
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


# ----- the reference orbit -----

class Reference:
    """The reference orbit the core keeps near the drone (its MandelbrotOrbit), and its textures"""

    def __init__(self):
        self.orbit = _native.MandelbrotOrbit()
        self.length = 0        # the orbit's values (0: none yet)
        self.forget_textures()

    def forget_textures(self):
        self._texture = None
        self.bla = None        # skip-ahead tables (the core's skip_tables()), for c_max at a units per height

    def update(self, place, below, units_per_height, max_iterations):
        """A frame's work on it, below the map point under the drone"""
        if self.orbit.update(place, below, units_per_height, max_iterations):
            self.length = self.orbit.length
            self.forget_textures()

    def texture(self):
        # Made where there's a GPU context, when first drawn
        if self._texture is None:
            self._texture = texture_of(self.orbit.values(ORBIT_WIDTH), ORBIT_WIDTH, 2)
        return self._texture

    def update_bla(self, units_per_height):
        """Skip-ahead tables for offsets up to BLA_NEAR heights at twice this view's scale, rebuilt once the view has
        zoomed a factor of 2 either way (zoomed in, they'd hold, but jump less than they could)"""
        if self.bla is not None and 0.5 < units_per_height / self.bla["units_per_height"] < 2.0:
            return
        c_max = 2.0 * BLA_NEAR * units_per_height
        self.bla = {"units_per_height": units_per_height, "c_max": c_max, "levels": 0, "textures": None}
        tables = self.orbit.skip_tables(c_max)
        if tables is not None:
            ab, log_r, _rows, count, span, levels, max_log_r = tables
            self.bla.update(ab=ab, log_r=log_r, count=count, span=span, levels=levels, max_log_r=max_log_r)

    def bla_textures(self):
        bla = self.bla
        if bla["textures"] is None:
            bla["textures"] = (texture_of(bla["ab"], BLA_WIDTH, 4), texture_of(bla["log_r"], BLA_WIDTH, 1))
        return bla["textures"]


def texture_of(floats, width, channels):
    """A float32 texture of an array of floats, width texels wide"""
    values = np.frombuffer(floats, np.float32)
    return gpu.types.GPUTexture((width, len(values) // (width * channels)),
                                format={1: 'R32F', 2: 'RG32F', 4: 'RGBA32F'}[channels],
                                data=gpu.types.Buffer('FLOAT', len(values), values))


# ----- drawing -----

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


# The floor shader's values for a draw, in a uniform buffer: as push constants they came to more than the 128 bytes
# every GPU is sure to take (Blender warned). After the matrix, rows of 4 (std140), each value in a place the shader
# reads it from by its name, through a define; the rows in FLOOR_INT_ROWS hold ints.
FLOOR_ROWS = ("view", "look", "fog", "detail", "counts", "bla")
FLOOR_INT_ROWS = ("counts", "bla")
FLOOR_VALUES = {
    "cameraFromReference": ("view", "xy"), "height": ("view", "z"), "unitsPerHeight": ("view", "w"),
    "fogDistance": ("look", "x"), "colorDensity": ("look", "y"), "colorPhase": ("look", "z"),
    "filamentGlow": ("look", "w"),
    "fogColor": ("fog", "xyz"), "iterationsPerDecade": ("fog", "w"),
    "pixelRef": ("detail", "x"), "blaCMax2": ("detail", "y"), "blaMaxLogR": ("detail", "z"),
    "maxIterations": ("counts", "x"), "minIterations": ("counts", "y"), "orbitLength": ("counts", "z"),
    "palette": ("counts", "w"),
    "scaleExponent": ("bla", "x"), "blaLevels": ("bla", "y"), "blaCount": ("bla", "z"), "blaSpan": ("bla", "w"),
}


def floor_values_buffer(view_projection, values):
    """The floor shader's uniform buffer for a draw (see FLOOR_VALUES): the matrix by columns, as GLSL keeps it, then
    each value in its place"""
    data = np.zeros(16 + 4 * len(FLOOR_ROWS), np.float32)
    ints = data.view(np.int32)
    data[:16] = np.array(view_projection, np.float32).T.ravel()
    for name, value in values.items():
        row, parts = FLOOR_VALUES[name]
        start = 16 + 4 * FLOOR_ROWS.index(row)
        for part, v in zip(parts, value if len(parts) > 1 else (value,)):
            if row in FLOOR_INT_ROWS:
                ints[start + "xyzw".index(part)] = int(v)
            else:
                data[start + "xyzw".index(part)] = float(v)
    return gpu.types.GPUUniformBuf(data)


def make_shader(smooth_filaments=False):
    info = gpu.types.GPUShaderCreateInfo()
    info.define("SMOOTH_FILAMENTS", "1" if smooth_filaments else "0")
    info.define("PULL", repr(PULL))
    info.define("ORBIT_WIDTH", str(ORBIT_WIDTH))
    info.define("BAILOUT", repr(BAILOUT))
    info.define("FOG_CUTOFF", repr(FOG_CUTOFF))
    info.define("EXTINCTION", "vec3(%r, %r, %r)" % EXTINCTION)
    info.define("INSIDE", "vec3(0.0, 0.0, 0.0)")
    info.define("PALETTE_EARTH", str(PALETTES.index("earth")))
    for name, rgb in EARTH_COLORS.items():
        info.define(name, "vec3(%r, %r, %r)" % srgb_to_linear(rgb))
    info.define("SCALED_BELOW", str(SCALED_BELOW))
    info.define("BLA_WIDTH", str(BLA_WIDTH))
    rows = " ".join(f"{'ivec4' if row in FLOOR_INT_ROWS else 'vec4'} {row};" for row in FLOOR_ROWS)
    info.typedef_source(f"struct FloorValues {{ mat4 view_projection; {rows} }};")
    info.uniform_buf(0, "FloorValues", "floorValues")
    info.define("viewProjection", "floorValues.view_projection")
    for name, (row, parts) in FLOOR_VALUES.items():
        info.define(name, f"floorValues.{row}.{parts}")
    info.sampler(0, 'FLOAT_2D', "orbit")
    info.sampler(1, 'FLOAT_2D', "blaAB")
    info.sampler(2, 'FLOAT_2D', "blaLogR")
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


class Floor:
    """Draws one object's floor: shaders, the reference orbit and its search, the lower resolution pass"""

    def __init__(self, obj):
        self.object_name = obj.name
        self.shaders = {False: make_shader(False), True: make_shader(True)}
        self.composite_shader = make_composite_shader()
        positions, indices = ring_mesh()
        self.batch = batch_for_shader(self.shaders[False], 'TRIS', {"pos": positions}, indices=indices)
        self.composite_batch = batch_for_shader(self.composite_shader, 'TRIS', {"pos": positions}, indices=indices)
        self.offscreens = {}       # by size, for the lower resolution pass
        self.values_buffer = None  # the shader's values for the last draw (see FLOOR_VALUES)
        self.auto = auto_resolution.AutoResolution()
        self.reference = Reference()
        self.last_update = None
        self.max_iterations = DEFAULTS["iterations"]
        self.zoom_log10 = 0.0

    # ----- the reference orbit -----

    def update(self, scene, obj, mapping):
        """Once a frame, whichever view draws first"""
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
        units_per_height = mapping.place.units() * height
        if units_per_height <= 0.0:
            return
        self.zoom_log10 = math.log10(SET_WIDTH / 2.0) - math.log10(units_per_height)
        self.max_iterations = int(min(MAX_ITERATIONS, setting(obj, "iterations")
                                      + setting(obj, "iterations_per_decade") * max(self.zoom_log10, 0.0)))
        self.reference.update(mapping.place, (location.x + offset[0], location.y + offset[1]), units_per_height,
                              self.max_iterations)
        if setting(obj, "skip_ahead"):
            self.reference.update_bla(units_per_height)

    # ----- resolution -----

    def current_resolution(self, obj):
        return self.auto.current(setting(obj, "resolution"), setting(obj, "auto_resolution"))

    # ----- per view -----

    def draw(self, context, scene, obj, mapping):
        region_data = context.region_data
        self.update(scene, obj, mapping)
        if not self.reference.length:
            return
        self.auto.drawn(region_data.view_perspective == 'CAMERA', setting(obj, "resolution"),
                        setting(obj, "auto_resolution"))

        view = region_data.view_matrix
        camera_location = view.inverted().translation
        height = camera_location.z - obj.matrix_world.translation.z
        if height <= 0.0:
            return
        units_per_height = mapping.place.units() * height
        if units_per_height <= 0.0:
            return
        # The view and projection without the camera's translation: the floor is drawn from the camera, in camera
        # heights, so its numbers are small wherever the drone is
        view_projection = region_data.window_matrix @ view.to_3x3().to_4x4()

        # Offsets go to the GPU in units of 2^exponent, about the view's size under the drone (see the module's
        # docstring)
        log2_units = mapping.place.log2_units()
        exponent = math.floor(log2_units + math.log2(height))
        units_scaled = mapping.place.units_scaled(height, exponent)
        offset = world_offset(scene)
        here = (camera_location.x + offset[0], camera_location.y + offset[1])
        from_reference = self.reference.orbit.offset(mapping.place, here, exponent)
        camera = bpy.data.objects.get(CAMERA_NAME)
        fog_color = tuple(scene.get("fog_color", (0.114, 0.352, 0.913)))[:3]
        # (as far as the view ends: solid_sky.fog_distance(), every map's)
        from . import solid_sky
        fog_distance = solid_sky.fog_distance(scene, camera)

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

        # What a pixel right under the camera covers (the least any does): the camera height times a pixel's angle
        # (from the projection), along both axes as fwidth() measures it
        pixel_angle = 2.0 / (region_data.window_matrix[1][1] * height_pixels)
        bla = self.reference.bla if setting(obj, "skip_ahead") else None
        if bla and bla["levels"]:
            ab_texture, log_r_texture = self.reference.bla_textures()
            c_max_scaled = math.ldexp(bla["c_max"], -exponent)
        else:
            # The shader still binds something there
            bla = None
            ab_texture = log_r_texture = self.reference.texture()
        palette = setting(obj, "palette")
        # Kept until the next draw, past this one's use of it
        self.values_buffer = floor_values_buffer(view_projection, {
            "cameraFromReference": from_reference,
            "height": height,
            "unitsPerHeight": units_scaled,
            "fogDistance": fog_distance,
            "colorDensity": float(setting(obj, "color_density")),
            "colorPhase": (time.time() * float(setting(obj, "color_speed"))) % 1.0,
            "filamentGlow": float(setting(obj, "filament_glow")),
            "palette": PALETTES.index(palette) if palette in PALETTES else 0,
            "maxIterations": self.max_iterations,
            "minIterations": int(setting(obj, "iterations")),
            "iterationsPerDecade": float(setting(obj, "iterations_per_decade")),
            "pixelRef": math.sqrt(2.0) * pixel_angle * units_scaled,
            "scaleExponent": exponent,
            "orbitLength": self.reference.length,
            "fogColor": fog_color,
            "blaLevels": bla["levels"] if bla else 0,
            "blaCount": bla["count"] if bla else 0,
            "blaSpan": bla["span"] if bla else 0,
            "blaCMax2": c_max_scaled ** 2 if bla else 0.0,
            "blaMaxLogR": bla["max_log_r"] if bla else -1.0e30,
        })
        shader = self.shaders[bool(setting(obj, "smooth_filaments"))]
        shader.bind()
        shader.uniform_block("floorValues", self.values_buffer)
        shader.uniform_sampler("orbit", self.reference.texture())
        shader.uniform_sampler("blaAB", ab_texture)
        shader.uniform_sampler("blaLogR", log_r_texture)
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

    def draw_info(self, obj):
        if not setting(obj, "show_info") or not self.reference.length:
            return
        frame = f"{self.auto.frame_time * 1000:.1f} ms/frame" if self.auto.frame_time else ""
        if self.zoom_log10 > math.log10(FLOAT64_ZOOM):
            frame += "  past float64's range: climb back up"
        text = (f"Mandelbrot  zoom 1e{self.zoom_log10:.1f}  iterations {self.max_iterations}  "
                f"resolution {self.current_resolution(obj):.2f}{' auto' if setting(obj, 'auto_resolution') else ''}  "
                f"reference {self.reference.length - 1}  {frame}")
        blf.size(0, 13)
        blf.color(0, 1.0, 1.0, 1.0, 0.85)
        blf.position(0, 12, 12, 0)
        blf.draw(0, text)


def floor_for(obj):
    """The Floor drawing obj, made on the first draw (it needs a GPU context)"""
    global _floor
    if _floor is None or _floor.object_name != obj.name:
        _floor = Floor(obj)
    return _floor


def draw_floor():
    context = bpy.context
    obj = floor_object(context.scene)
    if obj is None or context.region_data is None:
        return
    floor_for(obj).draw(context, context.scene, obj, mapping_of(obj))


def draw_info():
    obj = floor_object(bpy.context.scene)
    if obj is not None and _floor is not None and _floor.object_name == obj.name:
        _floor.draw_info(obj)


def redraw_for_color_cycling():
    """Keeps color cycling moving when nothing else redraws the views"""
    obj = floor_object(bpy.context.scene)
    if obj is None or not setting(obj, "color_speed"):
        return 0.5
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    return 1.0 / 60.0


@bpy.app.handlers.persistent
def forget(_dummy=None):
    """After loading a file: another file's mappings and floor don't apply"""
    global _floor
    _mappings.clear()
    _floor = None


_handles = []


def register():
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(draw_floor, (), 'WINDOW', 'POST_VIEW'))
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(draw_info, (), 'WINDOW', 'POST_PIXEL'))
    bpy.app.timers.register(redraw_for_color_cycling, persistent=True)
    if forget not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(forget)


def unregister():
    for handle in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    _handles.clear()
    if bpy.app.timers.is_registered(redraw_for_color_cycling):
        bpy.app.timers.unregister(redraw_for_color_cycling)
    if forget in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(forget)
    forget()
