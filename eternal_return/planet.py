"""Planets on sphere maps (sphere.py's "planet" setting): a whole planet's image as the sphere's surface where it has
detail, the map's motif taking over below that. The image is a tile pyramid made by tools/make_planet.py (NASA's Blue
Marble for Earth, or any equirectangular image of a whole planet).

Where it is: the map's axes are the planet's, as Earth's are in ECEF coordinates: +z the north pole, +x longitude 0 on
the equator, +y 90 degrees east. A point's latitude and longitude are its sphere normal's (the planet is a sphere, so
its latitude is the image's geodetic one along the normal, the way gravity points).

What's drawn (the shader's planetColor()): per pixel, the pyramid's level whose texels are about a pixel across (by
the pixel's footprint in longitude and latitude, the bigger, so nothing shimmers), blended with the next finer one by
how far between them it is (trilinear), each sampled bilinearly. A tile that isn't loaded yet falls back to a coarser
one; level 0 is always loaded. Past the finest level the texels just grow, and the motif comes in over them: the plan
draws only the motif's levels finer than handoff texels of the finest level (the core's SpherePlan), so from far away
the planet is all there is, and diving in it gives way to the motif level by level.

Loading (Planet.update(), from the draw, on the main thread, within LOAD_BUDGET seconds a draw): the core (its
PlanetTiles) finds the view's tiles, casting a grid of rays, coarse levels first, and says which slot of the atlas each
goes in. A tile's JPEG is read from its level's pack, decoded by ImBuf and drawn into its slot of the atlas, an
offscreen of SLOTS x SLOTS tiles; the least recently used tile not in view gives up its slot. A page table (a texture,
PAGE x PAGE entries a level, a tile at (column, row) mod PAGE, checked against the tile's own place) tells the shader
each tile's slot.
"""

import json
import os
import time

import numpy as np

try:
    from . import tiling
except ImportError:          # tests import it by itself
    import tiling

# The most time a draw spends loading tiles, and the most slots the atlas has each way (each a tile and its border)
LOAD_BUDGET = 0.002
ATLAS_SIZE = 4096
# Tests: the shader shows which levels it used instead of the planet (planetColor())
DEBUG = False
PLANET_SOURCE = """
vec3 srgbToLinear(vec3 c)
{
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}

// uPlanet: x = 1 where the sphere's surface is the planet, y = n (N = 2^n), z = log2 of level 0's texels per radian
// plus the level bias, w = the finest level. uPlanetGrid: level 0's tile columns and rows, the tile size T, the
// atlas's slots each way.

// The planet's color at level-0 texel coordinates uv0 (from longitude -180 and the south pole) from level k's tile
// there, if it's loaded (Planet's page table): bilinear, the tile's border pixel meeting its neighbor's
bool planetLevel(int k, vec2 uv0, out vec3 color)
{
    color = vec3(0.0);
    float T = uPlanetGrid.z;
    vec2 uv = uv0 * exp2(float(k));
    vec2 tile = floor(uv / T);
    vec2 local = uv - tile * T;
    int columns = int(uPlanetGrid.x + 0.5) << k;
    int rows = int(uPlanetGrid.y + 0.5) << k;
    int c = int(tile.x) % columns;
    if (c < 0) {
        c += columns;
    }
    int r = int(tile.y);
    // At the north pole itself uv is the top edge, the last row's top
    if (r >= rows) {
        local.y += T * float(r - (rows - 1));
        r = rows - 1;
    }
    if (r < 0) {
        local.y = 0.0;
        r = 0;
    }
    vec4 page = texelFetch(planetPages, ivec2(c % PAGE, r % PAGE + PAGE * k), 0);
    if (page.w < 0.5 || int(page.y + 0.5) != c || int(page.z + 0.5) != r) {
        return false;
    }
    int slot = int(page.x + 0.5);
    int across = int(uPlanetGrid.w + 0.5);
    int size = int(T + 0.5) + 2;
    ivec2 origin = ivec2(slot % across, slot / across) * size;
    // The tile's own pixel p is its stored pixel p + 1 (the border), and texel centers are at + 0.5
    vec2 q = clamp(local + 0.5, vec2(0.0), vec2(T + 1.0));
    vec2 q0 = floor(q);
    vec2 f = q - q0;
    ivec2 i0 = origin + ivec2(q0);
    ivec2 i1 = min(i0 + 1, origin + size - 1);
    vec3 c00 = srgbToLinear(texelFetch(planetAtlas, i0, 0).rgb);
    vec3 c10 = srgbToLinear(texelFetch(planetAtlas, ivec2(i1.x, i0.y), 0).rgb);
    vec3 c01 = srgbToLinear(texelFetch(planetAtlas, ivec2(i0.x, i1.y), 0).rgb);
    vec3 c11 = srgbToLinear(texelFetch(planetAtlas, i1, 0).rgb);
    color = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    return true;
}

// The level whose texels are a pixel across (minus the bias), fractional: from the pixel's steps dm1, dm2 (units, so
// radians times N), their longitude and latitude, the bigger
float planetLevelAt(vec3 nn, vec3 dm1, vec3 dm2)
{
    float rxy = max(length(nn.xy), POLE_GUARD);
    float lon1 = (nn.x * dm1.y - nn.y * dm1.x) / (rxy * rxy), lon2 = (nn.x * dm2.y - nn.y * dm2.x) / (rxy * rxy);
    // Along the meridian, the step's part across the equator's plane over cos(lat)
    float lat1 = (dm1.z - nn.z * dot(nn, dm1)) / rxy, lat2 = (dm2.z - nn.z * dot(nn, dm2)) / rxy;
    float F = max(max(abs(lon1), abs(lon2)), max(abs(lat1), abs(lat2)));
    return uPlanet.y - log2(max(F, 1.0e-30)) - uPlanet.z;
}

// The planet under the pixel at the sphere's normal nn
vec3 planetColor(vec3 nn, vec3 dm1, vec3 dm2)
{
    float lon = atan(nn.y, nn.x);
    float lat = atan(nn.z, length(nn.xy));
    float tau = uPlanetGrid.x * uPlanetGrid.z / (2.0 * PI);
    vec2 uv0 = vec2(lon + PI, lat + HALF_PI) * tau;
    float finest = uPlanet.w;
    float level = clamp(planetLevelAt(nn, dm1, dm2), 0.0, finest);
    int k0 = int(floor(level));
    float f = level - float(k0);
    vec3 color;
    int k = k0;
    while (k > 0 && !planetLevel(k, uv0, color)) {
        k--;
    }
    if (k == 0) {
        planetLevel(0, uv0, color);
    }
    vec3 finer;
    bool blended = k == k0 && f > 0.0 && float(k0) < finest && planetLevel(k0 + 1, uv0, finer);
    if (blended) {
        color = mix(color, finer, f);
    }
#if PLANET_DEBUG
    // Tests (DEBUG): red, the levels fallen back from the one wanted (and a quarter if its finer one was missing);
    // green, the level wanted over 8
    bool finerMissing = k == k0 && f > 0.0 && float(k0) < finest && !blended;
    color = vec3(0.25 * float(k0 - k) + (finerMissing ? 0.25 : 0.0), level / 8.0, 0.0);
#endif
    return color;
}
"""


class Pyramid:
    """A planet's tiles on disk (tools/make_planet.py): what's in its folder, and a tile's pixels"""

    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, "planet.json")) as f:
            self.meta = json.load(f)
        self.T = int(self.meta["tile"])
        self.columns = int(self.meta["columns"])
        self.rows = int(self.meta["rows"])
        self.levels = int(self.meta["levels"])
        self.size = self.T + 2
        self.indexes = [np.load(os.path.join(folder, f"level{k}.index.npy"), mmap_mode="r")
                        for k in range(self.levels)]
        self.packs = [None] * self.levels

    def tile_bytes(self, key):
        k, r, c = key
        if self.packs[k] is None:
            self.packs[k] = open(os.path.join(self.folder, f"level{k}.pack"), "rb")
        offset, length = (int(v) for v in self.indexes[k][r, c])
        pack = self.packs[k]
        pack.seek(offset)
        return pack.read(length)

    def tile_pixels(self, key):
        """A tile's pixels, RGBA float32 in 0..1 (sRGB), bottom-up, (T + 2) x (T + 2)"""
        import imbuf
        ib = imbuf.load_from_buffer(self.tile_bytes(key))
        with ib.with_buffer() as buffer:
            pixels = np.asarray(buffer, dtype=np.float32) * (1.0 / 255.0)
        ib.free()
        return pixels

    def close(self):
        for pack in self.packs:
            if pack is not None:
                pack.close()
        self.packs = [None] * self.levels


class Planet:
    """A pyramid's tiles on the GPU: the atlas and the page table, which tile goes in which slot the core's (tiles, its
    PlanetTiles)"""

    def __init__(self, folder):
        self.pyramid = p = Pyramid(folder)
        self.across = max(1, ATLAS_SIZE // p.size)
        self.tiles = tiling._native.PlanetTiles(p.T, p.columns, p.rows, p.levels, self.across)
        self.atlas = None
        self.pages = None
        self.copy_shader = None
        self.copy_batch = None
        self.missing = 0

    def make_gpu(self, keeper):
        """The atlas, made inside the keeper's bind (sphere.Floor.offscreen()), and the copy shader"""
        import gpu
        from gpu_extras.batch import batch_for_shader
        with keeper.bind():
            side = self.across * self.pyramid.size
            self.atlas = gpu.types.GPUOffScreen(side, side, format='RGBA8')
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('VEC4', "rect")
        info.sampler(0, 'FLOAT_2D', "tile")
        info.vertex_in(0, 'VEC2', "pos")
        interface = gpu.types.GPUStageInterfaceInfo("planet_copy_interface")
        interface.smooth('VEC2', "uv")
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source("void main() { uv = pos; "
                           "gl_Position = vec4(mix(rect.xy, rect.zw, pos) * 2.0 - 1.0, 0.0, 1.0); }")
        info.fragment_source("void main() { ivec2 s = textureSize(tile, 0); "
                             "fragColor = texelFetch(tile, clamp(ivec2(uv * vec2(s)), ivec2(0), s - 1), 0); }")
        self.copy_shader = gpu.shader.create_from_info(info)
        self.copy_batch = batch_for_shader(self.copy_shader, 'TRI_STRIP', {"pos": [(0, 0), (1, 0), (0, 1), (1, 1)]})

    def upload(self, keys):
        """Loads tiles into their slots: their pixels drawn into the atlas"""
        import gpu
        tiles = []
        for key, slot in keys:
            pixels = self.pyramid.tile_pixels(key)
            size = self.pyramid.size
            buffer = gpu.types.Buffer('FLOAT', size * size * 4, pixels.ravel())
            tiles.append((slot, gpu.types.GPUTexture((size, size), format='RGBA8', data=buffer)))
        side = self.across * self.pyramid.size
        blend = gpu.state.blend_get()
        with self.atlas.bind():
            gpu.state.depth_test_set('NONE')
            gpu.state.blend_set('NONE')
            self.copy_shader.bind()
            for slot, texture in tiles:
                x0 = (slot % self.across) * self.pyramid.size
                y0 = (slot // self.across) * self.pyramid.size
                self.copy_shader.uniform_float("rect", (x0 / side, y0 / side, (x0 + self.pyramid.size) / side,
                                                        (y0 + self.pyramid.size) / side))
                self.copy_shader.uniform_sampler("tile", texture)
                self.copy_batch.draw(self.copy_shader)
        gpu.state.blend_set(blend)

    def update(self, keeper, view, budget=None):
        """From the draw: level 0 in (all of it, the first time), then as much of what the view needs (view: the core's
        PlanetTiles.view()) as budget seconds allow (LOAD_BUDGET's), in the order given; the page table texture remade
        if anything changed"""
        import gpu
        budget = LOAD_BUDGET if budget is None else budget
        missing = self.tiles.needed(view)
        if self.atlas is None:
            self.make_gpu(keeper)
            first = [key for key in missing if key[0] == 0]
            self.upload(self.tiles.place(first, view))
            missing = missing[len(first):]
        start = time.perf_counter()
        while missing and time.perf_counter() - start < budget:
            placed = self.tiles.place(missing[:4], view)
            if not placed:
                break
            self.upload(placed)
            missing = missing[len(placed):]
        self.missing = len(missing)
        pages = self.tiles.pages()
        if pages is not None:
            # (4 floats an entry)
            data = np.frombuffer(pages, np.float32)
            across = self.tiles.page
            self.pages = gpu.types.GPUTexture((across, across * self.pyramid.levels), format='RGBA32F',
                                              data=gpu.types.Buffer('FLOAT', len(data), data))

    def close(self):
        self.pyramid.close()


_planets = {}


def planet(folder):
    """The Planet for a pyramid folder, made the first time (None if it can't be read)"""
    folder = os.path.abspath(os.path.expanduser(folder))
    p = _planets.get(folder)
    if p is None and folder not in _planets:
        try:
            p = Planet(folder)
        except (OSError, ValueError, KeyError) as error:
            print(f"Sphere planet {folder}: {error}")
            p = None
        _planets[folder] = p
    return p


def forget():
    for p in _planets.values():
        if p is not None:
            p.close()
    _planets.clear()
