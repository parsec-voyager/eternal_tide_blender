"""The 3D parts' lattice on a round sphere map (sphere.py): one for both of its layouts, the cube's and the
icosahedron's. parts.py asks a lattice what it needs (SphereLattice; a surface map's is surface.MeshLattice); a sphere's
is the core's (Rust: the engine crate's sphere_pieces.rs and sphere_ico_pieces.rs), through the map's world
(SphereWorld):

- a level's pieces around a lattice point, laid out once in units of their own (exact as floats at any depth), and the
  point itself placed in the map from its anchor, with as many digits as the depth needs (frames())
- the giant levels' pieces in the window round the camera, worked out exactly (giant_frames())
- each level's cells' size at the anchor, and where something built for another world is in today's map
"""

import math
import types

import numpy as np

try:
    from . import parts
    from . import sphere
except ImportError:          # tests import it by itself
    import parts
    import sphere


def floats(data, *shape):
    """The core's float64 bytes as an array"""
    return np.frombuffer(data, np.float64).reshape(-1, *shape)


class SphereLattice:
    """What parts.settle() asks of the lattice the parts stand on, for a sphere map's (sphere.py), either layout's: its
    world, the camera in map units (and lifted, for 3D tiles) and its height, the point below it and any level's lattice
    point nearest that (here both are the point asked about itself: the core finds them), a level's pieces round it
    (pieces()), each level's cells' size, where something built for another world is in today's map (transform()), and
    the giant levels' pieces in the window (add_levels()). A surface map's is surface.MeshLattice."""

    # How many times smaller a level's cells are than the next coarser's
    ratio = 2.0
    # Parts on every level_step-th level only (parts.drawn())
    level_step = 1

    def world(self, obj):
        return sphere.world_of(obj)

    def bends(self, obj):
        """Whether the floor bends between a level's lattice points, and the edge pieces with it (parts.floor_bends())"""
        return True

    def unit_level(self, world):
        """A level whose cells are about a unit at the anchor (parts.wanted_levels() works out from it)"""
        return world.unit_level

    def camera(self, obj, world, camera_world):
        camera = sphere.map_point(obj, camera_world)
        q = sphere.lifted(world, camera, sphere.lift_of(obj))
        return camera, q, max(abs(world.height(q)), 1e-300)

    world_vector = staticmethod(sphere.world_vector)

    def placer(self, world, h):
        """None: the core keeps its own digits for the world"""
        return None

    def below(self, obj, world, q):
        return q

    def center(self, world, below, level):
        return below

    def ground(self, obj, world, camera, q):
        """What a level's center is measured from: the camera (the sphere's normals turn smoothly, so its offset along
        the surface is the point below's)"""
        return camera

    def first_radius(self, world, level, build, wanted):
        """The coarsest level is built whole once, if its points are few, else to "build" of its cells"""
        return math.inf if world.is_whole(level) else build

    def pieces(self, world, level, center, radius, settings, shape):
        """A level's pieces round its lattice point nearest the point below center, out to radius of its cells, as
        parts.write_level() takes them (parts.LaidOut's names): in units of their own from that point, which is origin()
        in the map, each unit scale() map units"""
        arrays, posts, (point, up, size), origin, scale = world.frames(shape.native(), center, level, radius)
        places, ups, sizes, frames, tops, bends, distance_points = arrays
        kinds = np.ones(len(sizes) // 8, np.int32)
        kinds[:posts] = 0
        return types.SimpleNamespace(
            places=floats(places, 3), ups=floats(ups, 3), sizes=floats(sizes), frames=floats(frames, 3, 3), kinds=kinds,
            tops=floats(tops), bends=floats(bends), distance_points=floats(distance_points, 3),
            center_frame=(np.array(point), np.array(up), size), origin=lambda placer: origin, scale=lambda rho: scale)

    def pieces_job(self, world, level, center, radius, settings, shape):
        """A level's build for the worker thread (background.py), as (function, *args); None: built here (a sphere's
        levels are about a ms)"""
        return None

    def cell_sizes(self, world, levels, below=None):
        """At the anchor, whatever the point below: the sphere's chart changes the cells' size smoothly and little
        between the anchor and the drone (the anchor follows it)"""
        return world.cell_sizes(levels)

    def transform(self, world, text, built):
        """Where a level built for another world is in this one's map (world, its text): (offset, scale), its map's
        origin then (the anchor it was built for) from this map's origin, and how much bigger map units are now"""
        if built.transform is None or built.transform[0] != text:
            offset, scale = world.transform(built.world_text)
            built.transform = (text, np.array(offset), scale)
        return built.transform[1], built.transform[2]

    def add_levels(self, world, camera, q, h, windows, levels, settings, shape, phases, placer):
        """The giant levels' pieces, each level's within its window of the camera (windows: level -> map units), as one
        parts.ExactFaces a level"""
        found = world.giant_frames(shape.native(), camera, q, h, [(level, windows[level]) for level in levels])
        return [parts.faces_of_core(level, settings, level % phases, *faces) for level, *faces in found]


SPHERE = SphereLattice()
