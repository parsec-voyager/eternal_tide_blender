"""3D Tiles on sphere maps (sphere.py's "tiles" setting): a planet's surface streamed as OGC 3D Tiles, for Earth
Google's Photorealistic 3D Tiles, drawn on the sphere from the whole globe down to the street.

The core has the tiles (its EarthTiles, the engine's earth crate, Godot's too): it streams them on threads of its own,
picks what each view draws (its tileset.rs has how), drops what isn't needed, and measures the ground for the flight
(EarthGround, sphere.ground_of()). Here is Blender's part: the key, the tiles' batches and textures, their shader and
the fog, and the attribution.

Where they are: a tileset's coordinates are Earth-centered (ECEF: meters, +z the north pole, +x longitude 0), which are
the map's axes too (planet.py). The core moves every vertex from WGS84's ellipsoid onto the map's sphere, of RADIUS
meters, keeping its latitude (geodetic, along the normal, the way gravity points, as planet.py reads its images),
longitude and height above the ellipsoid. So the map's sphere is the planet's sea level and its normal the planet's up
everywhere, for tidal lock and the horizon, and nothing's shape changes by more than the ellipsoid's 0.6% from a sphere.
A sphere map's R = rho N map units are RADIUS meters: s = rho N / RADIUS map units a meter.

The map's origin is the anchor's point on the sphere, lifted by the map's lift (sphere.py): the ground's height under
the drone, so the drone stays near the origin, in float32, over mountains as at sea. Each tile's vertices are kept in
float32 meters from its center, and each frame the center's offset from the camera, in map units, is worked out in
float64 and given to the shader as two float32s whose sum it is (hi + lo), so tiles don't jitter at any depth they're
drawn at. That's down to map units of DEEPEST_UNIT meters, where float64's 1e-9 m at Earth's radius begins to show:
sphere maps with tiles don't dive deeper (sphere.loop_factor()).

What's drawn: the tileset's tiles whose error on screen (their geometric error over their distance) is about the
target ("tiles_error"). Where one isn't in yet, a coarser one stands in for it, drawn only within its footprint, so a
tile coming into view never takes the finer ones beside it back to their parent's detail. Each viewport has its own
selection, the ground being measured in the drone's.

Loading is in the core's threads, which never take Python's lock (in Python, the loader needed a background Blender of
its own, and the selections a thread that kept out of the flight's way). The draw only makes the GPU's batches and
textures of what's come in, within LOAD_BUDGET seconds a frame.

The core reads what Google's tiles are: uncompressed shapes with JPEG photos. Another tileset's Draco shapes, or PNG,
WebP or KTX2 photos, aren't drawn, and the attribution's line says so (Tileset.trouble()). Until December 2026 this
module read Draco, PNG and WebP itself.

Nothing is kept on disk: Google's terms allow storing their content only as their responses' cache headers say, so it's
kept in memory for the Blender session at most.

Google: requests carry the key (google_key(); it's never in a URL that's printed or stored). The root's request starts a
session, whose id its children's links carry; it's the only request Google bills (1,000 a month are free), made once
per Blender session, or again if the session expires. The attribution Google's terms require is drawn in the view's
corner (draw_attribution()): Google's name, then the data providers of the tiles drawn, most frequent first.
"""

import os
from collections import namedtuple

import numpy as np

try:
    from . import tiling
except ImportError:
    import tiling

# The map's sphere's radius, meters: Earth's mean (IUGG), the core's too (geo::RADIUS)
RADIUS = 6371008.8
# The finest map unit tiles are drawn at, meters (see the docstring): 2 mm, past the finest tiles' detail
DEEPEST_UNIT = 0.002

GOOGLE = "google"
# Where the Google Maps Platform key is read from: this environment variable, else this file (a line, the key alone)
KEY_ENV = "GOOGLE_MAPS_API_KEY"
KEY_FILE = "~/.config/eternal_return/google_maps_key"

# Seconds a draw spends making the GPU's batches and textures of tiles come in
LOAD_BUDGET = 0.002
# The default screen-space error a tile may have before it's refined, pixels ("tiles_error")
ERROR = 16.0
# The view's sides are widened by this (of its tangents) for the selection, which is kept while the view turns a little:
# its edges' tiles are still selected
SELECT_MARGIN = 1.1
# The most holes a tile stands in for, clipped to their footprints, and so its shader's room for them (the core's)
MAX_HOLES = 8


def google_key():
    """The Google Maps Platform key: KEY_ENV's, else KEY_FILE's first line, else None"""
    key = os.environ.get(KEY_ENV, "").strip()
    if key:
        return key
    try:
        with open(os.path.expanduser(KEY_FILE)) as f:
            return f.readline().strip() or None
    except OSError:
        return None


def is_web(source):
    return source.startswith(("http://", "https://"))


_vertex_format = None


def vertex_format():
    """The tiles' vertex format (the shaders' pos and uv), made once: gpu_extras' batch_for_shader() works one out
    from the shader for every batch"""
    global _vertex_format
    if _vertex_format is None:
        import gpu
        _vertex_format = gpu.types.GPUVertFormat()
        _vertex_format.attr_add(id="pos", comp_type='F32', len=3, fetch_mode='FLOAT')
        _vertex_format.attr_add(id="uv", comp_type='F32', len=2, fetch_mode='FLOAT')
    return _vertex_format


def gpu_part(positions, uv, triangles, pixels):
    """A tile's part's batch and texture (sRGB: sampled linear), of the arrays the core gives, as bytes
    (EarthTiles.take_results())"""
    import gpu
    positions = np.frombuffer(positions, np.float32).reshape(-1, 3)
    vertices = gpu.types.GPUVertBuf(vertex_format(), len(positions))
    vertices.attr_fill("pos", positions)
    vertices.attr_fill("uv", np.frombuffer(uv, np.float32).reshape(-1, 2))
    triangles = np.frombuffer(triangles, np.uint32).reshape(-1, 3)
    batch = gpu.types.GPUBatch(type='TRIS', buf=vertices, elem=gpu.types.GPUIndexBuf(type='TRIS', seq=triangles))
    texture = None
    if pixels is not None:
        values, width, height = pixels
        values = np.frombuffer(values, np.float32)
        texture = gpu.types.GPUTexture((width, height), format='SRGB8_A8',
                                       data=gpu.types.Buffer('FLOAT', len(values), values))
    return batch, texture


TILE_VERTEX = """
void main()
{
    // Map units from the camera: the tile's vertex scaled, plus its center's offset in two parts (uTile's two rows);
    // the second's w is 1, but the shader can't know it, so Metal's fast math can't sum the two parts first (which
    // would lose the low one)
    vec3 p = (pos * uTile[0].w + uTile[0].xyz) * uTile[1].w + uTile[1].xyz;
    worldPoint = mat3(uWorldFromMap) * p;
    groundHeight = heightAt(worldPoint);
    texCoord = uv;
#if CLIP
    tilePoint = pos;
#endif
    gl_Position = uViewProjection * vec4(worldPoint, 1.0);
}
"""

TILE_FRAGMENT = """
void main()
{
#if CLIP
    // A tile standing in for children not in yet: drawn only within their footprints (hole_values()), so it
    // doesn't cover the finer tiles drawn beside them
    bool missing = false;
    for (int i = 0; i < MAX_HOLES; i++) {
        vec4 a = holeValues.rows[3 * i];
        vec4 b = holeValues.rows[3 * i + 1];
        vec4 c = holeValues.rows[3 * i + 2];
        vec3 q = tilePoint - a.xyz;
        missing = missing || (abs(dot(q, b.xyz)) <= a.w && abs(dot(q, c.xyz)) <= b.w);
    }
    if (!missing) {
        discard;
    }
#endif
    fragColor = vec4(foggedAt(texture(tileColor, texCoord).rgb, worldPoint, groundHeight), 1.0);
}
"""

# The fog, the tiles' and the sphere's (sphere.py): a point's color seen through the air between it and the camera, v
# (world units from the camera). Plain fog (uAir.w 0) is as thick everywhere, uFog.w its distance, EXTINCTION times as
# far for each channel. A planet's air (fog_rows(), uAir.w 1) is two layers, each thinning with height as e^(-h / H):
# haze (uHaze) and the clear air itself (uClearAir), each its extinction at the ground per world unit (rgb) and its H;
# uAir (the camera's height h0, its distance c from the planet's center, the far end's height error per unit of
# distance, 1), uUp the way up from the camera. Along a straight line, a layer's thickness is its average density
# between the ends' heights, (e^-a - e^-b) / (b - a) at a and b scale heights up, exact while the height changes evenly
# along it (from space down to the ground, nearly); a line skimming the planet dips lower in between, and is thicker
# than that. The end's height from the camera's, without cancellation however far the center is: |c up + v| - c =
# (2 c v.up + |v|^2) / (|c up + v| + c), all over c, so c^2 never overflows.
# The far end's height is only as true as the tiles drawn there, and with haze thinning every kilometer or so, a
# wrong height is a patch of wrong fog: Google's coarse tiles, drawn far away, are rough shapes whose vertices are up
# to 200 km under sea level and 40 km over it, and flat triangles hundreds of kilometers across whose middles sag tens
# of kilometers under their corners (tile-shaped patches over the globe, the user's screenshots). So a tile's height is
# its vertices' (heightAt() in the vertex shader, interpolated, not the flat triangle's), trusted as far as its detail
# goes: tiles are picked for their error on screen, so their geometric error grows with distance, about uAir.z (the
# tiles' error in pixels over the view's pixels per unit of tangent) times it. In each layer the height counts by 1 / (1
# + (error / H)^2): fully nearby, among mountains, and not at all from space, where the ground is taken as sea level,
# smoothly. Heights below sea level count as sea level.
FOG_SOURCE = """
float heightAt(vec3 v)
{
    if (uAir.w < 0.5) {
        return 0.0;
    }
    float c = uAir.y;
    float q = min(length(v) / c, 1.0e15);
    float rise = 2.0 * dot(v, uUp.xyz) / c + q * q;
    return uAir.x + c * rise / (sqrt(max(0.0, 1.0 + rise)) + 1.0);
}

// A layer of scale height H: its average density between the camera and a point h1 high, error the point's height
// error
float layerDensity(float h1, float H, float error)
{
    float trust = error / H;
    float a = max(uAir.x, 0.0) / H;
    float b = max(h1, 0.0) / H / (1.0 + trust * trust);
    return abs(b - a) > 1.0e-3 ? (exp(-a) - exp(-b)) / (b - a) : exp(-0.5 * (a + b));
}

vec3 foggedAt(vec3 color, vec3 v, float h1)
{
    float d = length(v);
    vec3 depth;
    if (uAir.w > 0.5) {
        float error = uAir.z * d;
        depth = d * (uHaze.rgb * layerDensity(h1, uHaze.w, error)
                     + uClearAir.rgb * layerDensity(h1, uClearAir.w, error));
    } else {
        depth = d / (uFog.w * EXTINCTION);
    }
    vec3 transmission = exp(-depth);
    return color * transmission + uFog.rgb * (1.0 - transmission);
}

vec3 fogged(vec3 color, vec3 v)
{
    return foggedAt(color, v, heightAt(v));
}
"""

# How much farther each channel's light gets through plain fog than its distance (red, green, blue)
EXTINCTION = (0.349, 0.256, 0.179)

TILE_MATRICES = ("uViewProjection", "uWorldFromMap")
TILE_ROWS = ("uFog", "uAir", "uUp", "uHaze", "uClearAir")


def make_shader(clip=False):
    """The tiles' shader: each vertex placed from its tile's center offset (push constants), colored by its texture
    (sRGB, so sampled linear), in the sphere's fog; with clip, only within the footprints of a uniform buffer's holes
    (the tiles standing in for others: Tileset.draw())"""
    import gpu
    info = gpu.types.GPUShaderCreateInfo()
    rows = (" ".join(f"mat4 m{i};" for i in range(len(TILE_MATRICES))) + " "
            + " ".join(f"vec4 r{i};" for i in range(len(TILE_ROWS))))
    info.typedef_source(f"struct TileValues {{ {rows} }};\n"
                        f"struct HoleValues {{ vec4 rows[{3 * MAX_HOLES}]; }};")
    info.uniform_buf(0, "TileValues", "tileValues")
    if clip:
        info.uniform_buf(1, "HoleValues", "holeValues")
    # Struct members numbered, names as defines: names like fog clash with Blender's own Metal macros
    for i, name in enumerate(TILE_MATRICES):
        info.define(name, f"tileValues.m{i}")
    for i, name in enumerate(TILE_ROWS):
        info.define(name, f"tileValues.r{i}")
    info.define("EXTINCTION", "vec3(%r, %r, %r)" % EXTINCTION)
    info.define("CLIP", "1" if clip else "0")
    info.define("MAX_HOLES", str(MAX_HOLES))
    info.push_constant('VEC4', "uTile", 2)
    info.sampler(0, 'FLOAT_2D', "tileColor")
    info.vertex_in(0, 'VEC3', "pos")
    info.vertex_in(1, 'VEC2', "uv")
    interface = gpu.types.GPUStageInterfaceInfo("tiles3d_clip_interface" if clip else "tiles3d_interface")
    interface.smooth('VEC3', "worldPoint")
    interface.smooth('FLOAT', "groundHeight")
    interface.smooth('VEC2', "texCoord")
    if clip:
        interface.smooth('VEC3', "tilePoint")
    info.vertex_out(interface)
    info.fragment_out(0, 'VEC4', "fragColor")
    info.vertex_source(FOG_SOURCE + TILE_VERTEX)
    info.fragment_source(FOG_SOURCE + TILE_FRAGMENT)
    return gpu.shader.create_from_info(info)


# A tile on the GPU: its center (meters, from the planet's) and its parts, each (batch, texture or None)
Tile = namedtuple("Tile", "center parts")

# What a view draws: passes of (Tiles, their centers, and for the ones standing in for tiles not in yet their holes'
# uniform buffers, else None), whether they cover the view, how many tiles they are, and the data's providers
Shown = namedtuple("Shown", "passes complete count providers")


class Tileset:
    """A 3D Tiles tileset in Blender: the core's EarthTiles, and its tiles on the GPU. Each viewport drawn is a view of
    it, by a name."""

    def __init__(self, source):
        self.google = source == GOOGLE
        key = google_key() if self.google else None
        self.no_key = f"no Google Maps key: put it in {KEY_FILE} (or {KEY_ENV})" if self.google and not key else None
        self.core = tiling._native.EarthTiles(source, key)
        self.tiles = {}                 # the core's number -> Tile
        self.shown = {}                 # view name -> Shown, until its next selection or a tile's dropped
        self.last_shown = None          # the view drawn last's, for the attribution
        self.shaders = {}               # clip (make_shader()) -> shader
        self.white = None

    def take_results(self):
        """The tiles come in since the last draw put on the GPU, as many as LOAD_BUDGET allows, and those the core has
        dropped let go of"""
        dropped = self.core.dropped()
        if dropped:
            for index in dropped:
                self.tiles.pop(index, None)
            self.shown.clear()
        self.core.take_results(LOAD_BUDGET, self.made)

    def made(self, index, center, parts):
        self.tiles[index] = Tile(center, [gpu_part(*part) for part in parts])

    def select(self, name, camera, forward, planes, K, error, drone, around, moving):
        """What the view called name draws (Shown), selected again if it's moved enough or tiles came or went (the
        core's EarthTiles.select(), which has the arguments)"""
        if self.core.select(name, camera, forward, planes, K, error, drone, around, moving) or name not in self.shown:
            draw, stand_ins, complete = self.core.shown(name)
            passes = []
            for items, holes in ((draw, None), ([item[0] for item in stand_ins], [item[1] for item in stand_ins])):
                here = [k for k, item in enumerate(items) if item in self.tiles]
                if here:
                    tiles = [self.tiles[items[k]] for k in here]
                    passes.append((tiles, np.array([tile.center for tile in tiles]),
                                   [hole_values(holes[k]) for k in here] if holes else None))
            self.shown[name] = Shown(passes, complete, len(draw) + len(stand_ins), self.core.attribution(name))
        self.last_shown = self.shown[name]
        return self.last_shown

    def draw(self, shown, camera, s, values):
        """What a view draws (select()), into the bound framebuffer (depth tested and written by the caller's state):
        camera in meters, s map units a meter, values the frame's uniform buffer (frame_values()). All of the
        selection's: its view is a little wider than this one (SELECT_MARGIN), but finding the tenth of its tiles that
        are out of this one cost more than drawing them."""
        import gpu
        if self.white is None:
            self.white = gpu.types.GPUTexture((1, 1), format='SRGB8_A8',
                                              data=gpu.types.Buffer('FLOAT', 4, [1.0, 1.0, 1.0, 1.0]))
        white = self.white
        for tiles, centers, holes in shown.passes:
            clip = holes is not None
            shader = self.shaders.get(clip)
            if shader is None:
                shader = self.shaders[clip] = make_shader(clip)
            # Every tile's offset at once, as two float32s each whose sum it is (numpy's calls cost more than their
            # arithmetic, a tile at a time): a row a tile, as the shader's uTile takes it
            offset = (centers - camera) * s
            rows = np.empty((len(tiles), 8), np.float32)
            rows[:, :3] = offset
            rows[:, 3] = s
            rows[:, 4:7] = offset - rows[:, :3]
            rows[:, 7] = 1.0
            shader.bind()
            shader.uniform_block("tileValues", values)
            place = shader.uniform_from_name("uTile")
            for k, (tile, row) in enumerate(zip(tiles, rows)):
                if clip:
                    shader.uniform_block("holeValues", holes[k])
                shader.uniform_vector_float(place, row, 4, 2)
                for batch, texture in tile.parts:
                    shader.uniform_sampler("tileColor", texture or white)
                    batch.draw(shader)

    def trouble(self):
        """What to say of tiles that don't load as they should, or None: what keeps them all from loading, or what some
        of them are that the core can't read"""
        return self.no_key or self.core.trouble(self.last_shown is not None and self.last_shown.count > 0)


def hole_values(rows):
    """A stand-in's uniform buffer (its shader's HoleValues), of the core's rows (float32 bytes: EarthTiles.shown())"""
    import gpu
    return gpu.types.GPUUniformBuf(np.frombuffer(rows, np.float32))


def fog_rows(color, distance, air=None):
    """The fog's rows of the shaders' uniforms (FOG_SOURCE): uFog, uAir, uUp, uHaze and uClearAir. color: the fog's
    (linear); distance: how far into plain fog the light fades (world units, EXTINCTION times as far for each channel);
    air: a planet's, (h0, c, up, error, haze, clear): the camera's height and its distance from the center (world
    units), the way up (world space), the far end's height error per unit of distance, and each layer's (extinction per
    world unit at the ground (rgb), scale height); or None for plain fog."""
    def fit(x):
        return max(-1e30, min(1e30, float(x)))
    if air is None:
        return [(*color, fit(distance)), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                (0.0, 0.0, 0.0, 1.0)]
    height, center, up, error, haze, clear = air
    # Past 10^18 the planet's curve is nothing to the view (and the shader squares the view's reach over it)
    return [(*color, fit(distance)), (fit(height), min(float(center), 1e18), fit(error), 1.0), (*up, 0.0),
            (*[fit(x) for x in haze[0]], fit(haze[1])), (*[fit(x) for x in clear[0]], fit(clear[1]))]


def frame_values(view_projection, world_from_map, fog):
    """The tiles' uniform buffer for a frame (TILE_MATRICES, TILE_ROWS); fog: fog_rows()"""
    import gpu
    data = np.zeros(16 * len(TILE_MATRICES) + 4 * len(TILE_ROWS), np.float32)
    for i, matrix in enumerate((view_projection, world_from_map)):
        m4 = np.eye(4)
        m = np.asarray(matrix, dtype=float)
        m4[:m.shape[0], :m.shape[1]] = m
        data[16 * i:16 * i + 16] = m4.T.ravel()          # GLSL keeps matrices by columns
    data[32:32 + 4 * len(fog)] = np.ravel(fog)
    return gpu.types.GPUUniformBuf(data)


def view_planes(view_projection, world_from_map, s, far=True, margin=SELECT_MARGIN):
    """The view's frustum planes in meters from the camera (n unit, n.x + d >= 0 inside): left, right, bottom, top and
    the far plane, from the clip matrix of map units from the camera (view_projection after world_from_map), its sides
    widened by margin (of their tangents)"""
    clip = np.asarray(view_projection, dtype=np.float64)
    M = np.empty((4, 4))
    M[:, :3] = clip[:, :3] @ np.asarray(world_from_map, dtype=np.float64)
    M[:, 3] = clip[:, 3]
    M[:2] /= margin
    planes = np.stack([M[3] + M[0], M[3] - M[0], M[3] + M[1], M[3] - M[1]] + ([M[3] - M[2]] if far else []))
    # In map units n.x + d; x = s meters: (s n).x_m + d, made unit
    planes[:, :3] *= s
    return planes / np.sqrt(np.einsum("ij,ij->i", planes[:, :3], planes[:, :3]))[:, None]


def draw_attribution(tileset, ui_scale=1.0):
    """The attribution Google's terms require, in the view's bottom left corner, clear of the add-on's HUD (its scale
    readout is in the bottom right): Google's name (Google Maps' logo's text), then the providers of the data drawn, or
    the tileset's trouble if it has any. Sized by Blender's UI scale, so it reads on a Retina screen too."""
    import blf
    shown = tileset.last_shown
    text = "Google" if tileset.google else "3D Tiles"
    if shown is not None and shown.providers:
        text += f"  ·  {shown.providers}"
    trouble = tileset.trouble()
    if trouble:
        text += f"  ·  {trouble}"
    blf.size(0, 12.0 * ui_scale)
    blf.color(0, 1.0, 1.0, 1.0, 0.9)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0.0, 0.0, 0.0, 0.8)
    blf.position(0, 10.0 * ui_scale, 8.0 * ui_scale, 0)
    blf.draw(0, text)
    blf.disable(0, blf.SHADOW)


_tilesets = {}


def tileset(source):
    """The Tileset of a source ("google", or a tileset's URL or path), made the first time"""
    key = source if source == GOOGLE or is_web(source) else os.path.abspath(os.path.expanduser(source))
    t = _tilesets.get(key)
    if t is None:
        t = _tilesets[key] = Tileset(key)
    return t


def forget():
    """The tilesets let go of, their threads with them"""
    _tilesets.clear()
