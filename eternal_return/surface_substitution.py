"""Endless substitution tilings on any surface: Penrose's rhombs, and any other substitution.Rule (Darb-i Imam's girih),
each a plug-in to this one engine. What follows is told for Penrose's rhombs; a girih mesh's pieces are labeled instead
by the TILE and IDEAL attributes (Faces), its tiles clipped to their faces (Level.face_sides()).

A surface map (surface.py) whose settings say "rule": "penrose" has a rhomb mesh as its source: every face a Penrose
rhomb, its loop (B, A, C, A') counterclockwise from outside, and its kind (0 thin, 1 thick) in the face attribute
"rhomb_kind". The two Robinson halves (A, B, C) and (A', B, C) split by the substitution forever (penrose.py), in the
face's ideal rhomb (B = 0, A = 1, A' at 144 degrees for a thin one, 72 for a thick one), and each point goes onto the
face's bilinear patch at its ideal (u, v): the way surface.py puts a square's lattice on any quad. A half's leg AB is
split and its leg AC turns into the next level's diagonals, so the faces' labels must agree at every edge (the matching
rule): then each level's points on an edge are the same from both faces, and the tiling runs on across it at every
depth. Corners whose ideal angles don't add up to 360 degrees are the surface's special points, like a square mesh's
odd corners. Any polygon mesh can be labeled so (a thick rhomb per face corner: B at the vertex, C at the face's middle,
A and A' at its sides' middles), and the conformal Penrose sphere and torus are rhomb meshes whose faces are true
Penrose rhombs (~/blender_tests/penrose_surface, the build scripts and checks; ~/blender_tests/penrose_torus).

Everything about where the drone is stays surface.py's: its world (n and the exact anchor A), the point below, auto
scale, loops (which only change units) and the floor, drawn dark under the tiles. What's drawn here is each level's
strapwork, like substitution.py's endless girih floors (motif.Hankin: Hankin lines at 54 degrees by default, each bar cut
to its own half, so two halves' bars never overlap in one plane), on the surface:
- Level d's tiles are the faces' halves split d times, edges phi^-d of a face's. The drawn levels are those whose bars
  are between min_bar_px and the fade band's far end wide under the drone (fade(), substitution.py's), each within
  min(sight, radius tiles) of the point below, in its own object, finer levels on top by the push layering (drivers
  scale each level about the drone camera by 1 + its push), the floor under them all.
- Each level's tiles near the drone are kept between ticks (Level), found from the level above's (its tiles' children,
  those within reach), for a window a little wider than wanted, until the drone leaves it. Level 0's are the faces'
  halves, found by walking out from the face below.
- Exact at any depth: a tile is penrose.py's (kind, rot, mirror, tau), tau in Z[zeta_10] in its level's units, so a
  thousand loops deep its numbers have a thousand bits. Per level and face one root point is placed exactly (Q(sqrt 5)
  over powers of 2: the face's float32 corners are dyadic, and the ideal rhomb's coordinates are in Q(sqrt 5)) from the
  anchor and rounded once; every other tile of that level and face is placed from the root by its small exact difference
  in floats, through the patch's (affine plus twist) map.
- A level's color is the arch palette's in turn (palette[d mod 4]), the same from every face: rotation-based colors
  (substitution.py's classes) would change across a fold, since each face has its own frame.

The map's object holds "surface_substitution": its settings (DEFAULTS); the level objects are its children, made as needed
(LEVEL_KEY names the map), with "substitution_pool" so the flight harness treats them as substitution levels (rebuilt
around the drone, not moved).
"""

import functools
import math
import threading
import time
from fractions import Fraction

import numpy as np

from . import background
from . import penrose
from . import schedule
from . import substitution
from . import surface
from . import tiling
from .cyclotomic import RING10 as RING, float_sqrt, q_add, q_div, q_mul, q_sub
from .motif import Edges, Hankin, Pieces

# The engine in Rust (the eternal_return_core wheel's, which the add-on ships). The Python here does what the core
# leaves to it: a chart it has no core for, numbers past int64 (deep levels' places), cells it left.
from eternal_return_core import _native

PROPERTY = "surface_substitution"
KIND = "rhomb_kind"
LEVEL_KEY = "surface_substitution_level_of"
POOL = "substitution_pool"

# Settings ("surface_substitution" on the map's object):
# - style, half_width: the strapwork (motif.Hankin: "hankin54", or another contact angle), its bars' half width
#   in tiles
# - radius: a level is drawn within this many of its tiles of the point below (and at most sight: window clip ends)
# - min_bar_px, focal: the finest level drawn has bars this wide under the drone, on a screen focal px per unit of
#   distance
# - fade: [in from, in to] px: the finest levels fade in from under a pixel (substitution.fade()); none ever fades out
# - outline: the share of a bar's width that's outline_color on each side (motif.outlined()), 0 for none
# - outline_color: linear RGBA, the floor's if None: diving into an outline comes back to the dark floor
# - palette: the levels' colors in turn (linear RGBA)
# - pieces: a square map's motif (surface_cells.py), its cells' pieces (motif.Pieces): [{"uv": a convex polygon's
#   corners in a cell, u0, v0, u1, v1, ..., counterclockwise, "paint": its paint's name}, ...]; half_width is then half
#   its strips' width (cells), for how wide they are on screen
# - paints: each paint's colors, by level in turn ({name: [linear RGBA, ...]}); a paint not named, the palette's
# - strips: the paints of a motif's own outline strips (its pieces are then not outlined again), drawn in the outline
#   color and left out far off as outlines are; outline is then their share of a band's width (for how far)
DEFAULTS = {"style": "hankin54", "half_width": 0.007, "radius": 12.0, "min_bar_px": 0.3, "focal": 1000.0,
            "fade": [0.3, 1.5], "outline": 0.25, "outline_color": None,
            "palette": [[0.03, 0.10, 0.45, 1.0], [0.0, 0.42, 0.40, 1.0], [0.95, 0.55, 0.06, 1.0],
                        [0.80, 0.16, 0.22, 1.0]], "pieces": None, "paints": None, "strips": None}
# A level's tiles are kept for a window this much wider than wanted, plus this many of its tiles
SLACK, SLACK_TILES = 1.5, 2.0
# A level object is built for a window this much wider than its level's, and again once the view reaches past it
BUILD_SLACK = 1.4
# Climbing, a coarse level (drawn out to the sight) is built out to the sight CLIMB_AHEAD s on, the drone's height
# grown by e^(rate t) (schedule.Motion.descent), but no further than radius of its tiles, where it would be plain: a
# build no bigger than a plain level's, and right for the rest of the climb once there. Built out to the sight as it
# was, each was outgrown in tens of ms (a climb of 7.5 heights' e-folds a second grows it BUILD_SLACK in 45 ms): the
# smooth Penrose monkey's climb back rebuilt some 80 floor levels a second, "not covering" in 96% of their staleness,
# 70% of the workers' time, and its 3D frames waited half a second for a worker.
CLIMB_AHEAD = 0.5
# With builds on the worker thread, a level is drawn as it was built until its new build is written, some 50 to 300 ms
# later: by then the drone has flown on by its speed times that. So a build is asked for once the point below, that
# far ahead, would see past the level's edge, and is built that much wider (at least twice it) and centered ahead of
# the drone along its flight (by the wait and half its slack beyond). Asked for only once the drone was past the edge,
# every build came late, and the finest levels, a fifth of a drone height wide, were drawn short of it in three
# quarters of the ticks at a cruise of a height a second.
# The drone's speed over the surface and the builds' wait: the map's schedule.Motion, shared with its 3D parts.
# A build is centered where the drone will be when it's drawn, plus its slack along the flight, its size the same at any
# speed: faster flight asks for more builds, not bigger ones. With a slack that grew with the speed (twice the flight in
# the wait, up to 1.5 windows) and a center at most that slack ahead, flying faster than 1.5 windows in a wait (low
# glides: hundreds of the finest levels' tiles a second), every build was behind the drone when it was drawn: rebuilt
# again and again, drawn short (bare floor), and its kept tiles six windows across, cut in the tick (a quarter of each
# frame, 13 to 18 frames a second).
# The worker threads' priority: what a build is worth (schedule.value(), by the same rule as the 3D parts'): the share
# of the view it puts right (its level's disc: the core's settle.rs, worth()), how much of its colors it shows there
# (its fade), both as they will be when the build lands, and how soon it's wanted, for its cost. (A table of fixed
# priorities, each tuned against the last failure, always left another: a fast glide kept the workers on bars a pixel
# wide while the levels between were short; a fast dive built each new level just as it turned coarse, the view one
# flat color.)
# Rated as it is when asked for, and its bars' width counted again on top of its fade, a new fine level in a fast dive
# was worth a hundredth of the next 3D parts build; it landed half shown or more after it was wanted, the floor near
# the drone plain, in two ticks of three.
# How much of the view round them a level's bars fill, against the 3D parts' pieces (parts.INK): the same, both are
# what's missing where they'd be
INK = 1.0
# A floor build's cost until one's measured (s): some 20 ms on a worker
COST_FIRST = 0.02
# A build still waiting is handed in again round its new middle once that's moved this share of its reach
FRESH = 0.25
# At most this many tiles in a kept level (the rest dropped, the furthest first): a guard, not a design limit
MAX_TILES = 60000
PUSH_STEP = surface.PUSH_STEP
# Levels whose tiles are small enough that radius of them fit in the sight are "plain": drawn within radius of their
# tiles. Bigger ones are "coarse": drawn out to the sight, cut to a box round the drone (their bars reach far past
# it), and the first whose bar holds the whole box covers everything coarser. Levels whose tiles are more than this many
# of their windows across are "giant": never drawn (their places, from a
# root rounded once, are only good to ~1e-16 of their size), only the floor tinted by the bar the drone is in, if any
# (giant_tint())
GIANT = 1e6
# settle(): deep down, once level 0's tiles are past BIG_TILE map units (products of them with pixel sizes overflowed at
# 2^1000), levels are measured from the coarsest whose tiles are about e^LOG_ROOM
BIG_TILE = 1e150
LOG_ROOM = 300.0
# settle(): the giant levels next to the drawn ones are drawn while one of their bars' edges is within EDGE_DRAW sights
# of the drone's (EDGE_KEEP once drawn), as many as EDGE_LEVELS of them
EDGE_DRAW, EDGE_KEEP, EDGE_LEVELS = 1.0, 2.0, 3
# A coarse level is re-rooted at a tile near the drone once its tiles are further than this from their root (its
# places are good to ~1e-16 of the distance to the root)
COARSE_COEF = 16
# Tiles whose outline strips are at least this wide where they are (px, seen square on) are drawn outlined, the rest
# plain (level_bars()); a level with outlines near the drone is built again once the camera has moved half that reach
OUTLINE_PX = 2.0


def setting(obj, name):
    settings = obj.get(PROPERTY)
    value = settings.get(name) if settings is not None else None
    return DEFAULTS[name] if value is None else value


def rule_of(obj):
    """The map's substitution rule (substitution.Rule), or a square map's cells' (surface_cells.CellRule)"""
    if not surface.is_substitution(obj):
        from . import surface_cells
        return surface_cells.rule_of(obj)
    return substitution.RULES[surface.setting(obj, "rule")]


def periodic(faces):
    """Whether faces are a square map's cells (surface_cells.py), not a substitution rule's labeled mesh"""
    return getattr(faces.rule, "periodic", False)


# ----- each face's ideal polygon -----

# A labeled mesh's faces, either way:
# - a rhomb mesh's (Penrose): the face attribute KIND, each quad's loop (B, A, C, A') a Penrose rhomb, its two halves
#   its level 0's tiles
# - any rule's: each corner's place in the tiling's plane (corner attributes IDEAL + "0" to "3": a ring point in level-0
#   units) and each face's level-0 tile (face attributes TILE + "kind", "rot", "mirror", "tau_0" to "tau_3", in the same
#   plane), the face a piece of it: a triangle, or a quad that's a parallelogram there, its first side a tile edge (unit
#   length, along a power of zeta) and counterclockwise. The tile is drawn cut to the face (Faces.clip), so a tile split
#   into faces any way is drawn whole, and two tiles' faces meet edge to edge. A Darb-i Imam decagon or hexagon is
#   rhombs, a bowtie triangles; and any two girih tiles join seamlessly at a fold (each tile edge is a mirror line of
#   everything drawn across it, at every depth: checked exactly to depth 3).
IDEAL = "ideal_"
TILE = "tile_"


class Faces:
    """A labeled mesh's faces as the levels see them: each face's level 0's tiles (tiles: the rule's, (kind, rot,
    mirror, tau), in the face's own ideal frame: its corner 0 at 0, its first side along 1), its second side's direction
    there (ev_x, ev_y as floats, q_ev_x, q_ev_y exactly: x, and y over sin 36, Q(sqrt 5) pairs), whether its tiles are
    cut to it (clip; then polygon: its corners in its frame, ring points), and how far its point moves for a step in
    its frame (sigma, sigma_hi) and where it is (middle, radius: mesh units)"""

    # Sent to a build process once, then named by key (background.py): every level's build has it
    shared_by_key = True

    def __reduce__(self):
        return background.shared_reduce(self)

    def shared_data(self):
        # (not the core's handles, core() and parts_substitution's: they're made again where they're wanted)
        return {name: value for name, value in self.__dict__.items() if name not in ("_core", "_core_lattice")}

    @classmethod
    def from_shared(cls, data):
        faces = cls.__new__(cls)
        faces.__dict__.update(data)
        return faces

    def core(self, top=None, flat=True):
        """The core's handle on this surface (Rust: its chart, the rule, each face's frame), made once from these
        arrays and top's (the Topology these faces are of; without it, the handle if it's been made); None where the
        core can't take it (a core without it, a face without a frame). A map whose chart isn't flat has a handle too,
        for the calls that work no point of the surface out (its faces' sides, its corners and edges from places
        given): asked for with flat False, else None."""
        found = self.__dict__.get("_core", False)
        if found is False and top is None:
            return None
        if found is False:
            found = None
            if len(self.q_ev_x) == len(top.corners):
                row = lambda a: np.ascontiguousarray(a, dtype=np.float64)
                loops = np.array([v for c in top.corners for v in c], dtype=np.int64)
                more = dict(polygon=self.polygon, side_normals=row(self.side_normals),
                            side_lengths=row(self.side_lengths)) if self.clip else {}
                if top.chart_name != "bilinear":
                    more["flat"] = False
                try:
                    found = _native.Surface(self.rule.name, row(top.positions), np.ascontiguousarray(top.sides, dtype=np.int64),
                                 loops, row(self.ev_x), row(self.ev_y), row(self.sigma), row(self.sigma_hi), self.q_ev_x,
                                 self.q_ev_y, **more)
                except (TypeError, ValueError):
                    found = None
            self._core = found
        if found is not None and flat and not getattr(found, "flat", True):
            return None
        return found

    def __init__(self, top, mesh, rule):
        self.rule = rule
        count = len(mesh.polygons)
        if mesh.attributes.get(KIND) is not None:
            self.rhombs(top, mesh)
        elif mesh.attributes.get(TILE + "kind") is not None:
            self.pieces(top, mesh)
        else:
            raise ValueError(f"surface_substitution: {mesh.name} has neither {KIND} nor {TILE}kind")
        assert len(self.tiles) == count
        # How far a step in the face's frame moves its point at least (its Jacobian from ideal coordinates, (u, v)'s
        # times the inverse of (u, v) -> u + v ev, on a 5 x 5 grid, its least singular value, less a tenth for between)
        grid = np.linspace(0.0, 1.0, 5)
        gu, gv = (g.ravel() for g in np.meshgrid(grid, grid, indexing="ij"))
        inverse = np.zeros((count, 2, 2))
        inverse[:, 0, 0] = 1.0
        inverse[:, 0, 1] = -self.ev_x / self.ev_y
        inverse[:, 1, 1] = 1.0 / self.ev_y
        ju, jv = top.chart.jacobians(np.arange(count)[:, None], gu[None], gv[None])
        jacobian = np.stack([ju, jv], axis=-1) @ inverse[:, None]                   # (F, grid, 3, 2)
        values = np.linalg.svd(jacobian, compute_uv=False)
        self.sigma = 0.9 * values[..., -1].min(axis=1)
        self.sigma_hi = 1.1 * values[..., 0].max(axis=1)
        # Each face's corners' middle and how far its corners are from it (mesh units), for which faces a window reaches
        quad = (top.sides == 4)[:, None, None]
        corners = top.chart.corners()
        self.middle = np.where(quad[:, 0], corners.mean(axis=1), corners[:, :3].mean(axis=1))
        self.radius = np.linalg.norm(corners - self.middle[:, None], axis=2).max(axis=1)

    def rhombs(self, top, mesh):
        """A rhomb mesh's: each face's kind (0 thin, 1 thick), its A' at 144 or 72 degrees, its two halves"""
        kinds = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.attributes[KIND].data.foreach_get("value", kinds)
        if np.any(top.sides != 4):
            raise ValueError(f"surface_substitution: {mesh.name} isn't all quads")
        self.kind = kinds
        angle = np.where(kinds == penrose.THIN, math.radians(144.0), math.radians(72.0))
        self.ev_x, self.ev_y = np.cos(angle), np.sin(angle)
        e2 = {penrose.THIN: RING.power(4), penrose.THICK: RING.power(2)}
        sides = {kind: RING.exact_xy(e2[kind]) for kind in e2}
        self.q_ev_x = [sides[k][0] for k in kinds.tolist()]
        self.q_ev_y = [sides[k][1] for k in kinds.tolist()]
        self.clip, self.polygon = False, None
        self.tiles = []
        for kind in kinds.tolist():
            c = RING.add(RING.one, e2[kind])
            self.tiles.append([penrose.solve(kind, RING.one, RING.zero, c), penrose.solve(kind, e2[kind], RING.zero, c)])

    def pieces(self, top, mesh):
        """Any rule's: each face's corners' ideal places and its tile, put into its own frame (turned so its first side
        is along 1, exactly: a turn by a power of zeta)"""
        count = len(mesh.polygons)
        loops = len(mesh.loops)
        ideal = np.zeros((loops, 4), np.int64)
        for j in range(4):
            values = np.empty(loops, dtype=np.int32)
            mesh.attributes[IDEAL + str(j)].data.foreach_get("value", values)
            ideal[:, j] = values
        tile = {}
        for name in ("kind", "rot", "mirror", "tau_0", "tau_1", "tau_2", "tau_3"):
            values = np.empty(count, dtype=np.int32)
            mesh.attributes[TILE + name].data.foreach_get("value", values)
            tile[name] = values.tolist()
        starts = np.empty(count, dtype=np.int64)
        mesh.polygons.foreach_get("loop_start", starts)
        R = RING
        units = {R.power(k): k for k in range(R.n)}
        self.kind = np.zeros(count, np.int32)
        self.ev_x, self.ev_y = np.zeros(count), np.zeros(count)
        self.q_ev_x, self.q_ev_y, self.tiles, self.polygon = [], [], [], []
        # Each face's corners' labels (ring points, the tiling's plane) and its frame's turn there: a point z of its
        # frame is zeta^turn z + labels[0] (parts_substitution's girih frames join faces by them)
        self.labels, self.turn = [], np.zeros(count, np.int64)
        # Each face's sides' outward unit normals and lengths in its frame (Level.face_sides(), a triangle's last twice)
        self.side_normals, self.side_lengths = np.zeros((count, 4, 2)), np.zeros((count, 4))
        self.clip = True
        for f in range(count):
            n = int(top.sides[f])
            points = [tuple(int(c) for c in ideal[starts[f] + i]) for i in range(n)]
            k = units.get(R.sub(points[1], points[0]))
            if k is None:
                raise ValueError(f"surface_substitution: {mesh.name} face {f}'s first side isn't a tile edge")
            frame = [R.rot(R.sub(p, points[0]), -k % R.n) for p in points]
            self.labels.append(points)
            self.turn[f] = k
            if n == 4 and R.add(frame[1], frame[3]) != frame[2]:
                raise ValueError(f"surface_substitution: {mesh.name} face {f} isn't a parallelogram in the tiling's plane")
            x, y = R.exact_xy(frame[-1])
            if not float_sqrt(y[0], y[1], 5) > 0.0:
                raise ValueError(f"surface_substitution: {mesh.name} face {f} isn't counterclockwise in the tiling's plane")
            self.q_ev_x.append(x)
            self.q_ev_y.append(y)
            self.ev_x[f] = float_sqrt(x[0], x[1], 5)
            self.ev_y[f] = float_sqrt(y[0], y[1], 5) * R.stretch
            self.polygon.append(frame)
            for i in range(n):
                ex, ey = R.xy_float(R.sub(frame[(i + 1) % n], frame[i]))
                self.side_lengths[f, i] = math.hypot(ex, ey)
                self.side_normals[f, i] = (ey / self.side_lengths[f, i], -ex / self.side_lengths[f, i])
            self.side_lengths[f, n:], self.side_normals[f, n:] = self.side_lengths[f, n - 1], self.side_normals[f, n - 1]
            tau = (tile["tau_0"][f], tile["tau_1"][f], tile["tau_2"][f], tile["tau_3"][f])
            kind, rot, mirror = tile["kind"][f], tile["rot"][f], bool(tile["mirror"][f])
            self.kind[f] = kind
            self.tiles.append([(kind, (rot - k) % R.n, mirror, R.rot(R.sub(tau, points[0]), -k % R.n))])

    def uv_exact(self, f, z, d):
        """A ring point z of level d (units LAMBDA^-d of the face's) as the face's (u, v), exactly: Q(sqrt 5) pairs"""
        (xa, xb), y = RING.exact_xy(z)
        v = q_div(y, self.q_ev_y[f])                    # both over sin 36
        u = q_sub((xa, xb), q_mul(v, self.q_ev_x[f]))
        scale = self.rule.q_grow(-d)
        return q_mul(u, scale), q_mul(v, scale)

    def uv_float(self, f, dx, dy):
        """Ideal offsets (floats, any units) as offsets of the face's (u, v) in the same units"""
        dv = dy / self.ev_y[f]
        return dx - dv * self.ev_x[f], dv

    def ideal_exact(self, f, u, v):
        """The face's (u, v) (Fractions) as its ideal point: (x, y over sin 36), Q(sqrt 5) pairs"""
        uq, vq = (Fraction(u), Fraction(0)), (Fraction(v), Fraction(0))
        return q_add(uq, q_mul(vq, self.q_ev_x[f])), q_mul(vq, self.q_ev_y[f])


_faces = {}


def faces_of(obj, top):
    if not surface.is_substitution(obj):
        from . import surface_cells
        return surface_cells.faces_of(obj, top)
    source = obj.get(surface.SOURCE)
    mesh = source.data
    key = (mesh.name, len(mesh.vertices), len(mesh.polygons), id(top), surface.setting(obj, "rule"))
    found = _faces.get(key)
    if found is None:
        found = _faces[key] = Faces(top, mesh, rule_of(obj))
    return found


def exact_offset(world, f, u, v):
    """The face's point at exact (u, v) (Q(sqrt 5) pairs) from the anchor's, in map units, as floats"""
    ax, ad = world.anchor_point()
    # (a smooth chart's by the core, where it has it)
    fast = getattr(world.topology.chart, "exact_offset", None)
    found = None if fast is None else fast(f, u, v, (ax, ad), world.n, world.rho)
    if found is not None:
        return found
    out = []
    for k, coordinate in enumerate(world.topology.chart.point_q5(f, u, v)):
        coordinate = q_sub(coordinate, (Fraction(ax[k], ad), Fraction(0)))
        out.append(float_sqrt(coordinate[0] * (1 << world.n), coordinate[1] * (1 << world.n), 5))
    return world.rho * np.array(out)


# ----- a level's tiles near the drone -----

# keep_near() places the tiles it keeps (by their roots, exactly deep down) to drop those out of the window only when
# it keeps more than this many
FEW_KEPT = 32
# A kept level keeps at least the tiles within this many of its tiles of the point below (its biggest levels: their
# window is a speck in a tile, and the drone stays in what's kept for long)
MIN_KEEP = 0.25
# Shallower than this many loops, levels are placed in float64 from the mesh's own coordinates and tested by their map
# places, all faces at once (a whole object in view has thousands); deeper, exactly, a face at a time (a few are near)
FLOAT_N = 24


def side_uv(s, t, sides=4):
    """The point t along a face's side s (from its corner s), as (u, v)"""
    if sides == 3:
        return ((t, 0), (1 - t, t), (0, 1 - t))[s]
    return ((t, 0), (1, t), (1 - t, 1), (0, 1 - t))[s]


def side_t(u, v, s, sides=4):
    """How far along a face's side s (from its corner s) the point (u, v) is, as side_uv() counts"""
    if sides == 3:
        return (u, (1 + v - u) / 2, 1 - v)[s]
    return (u, v, 1 - u, 1 - v)[s]


class Centers:
    """The point below (foot, map units) as each face near it sees it, (u, v) exactly (Fractions): in its own face,
    from below; in a face across a side from one already placed, the side's point nearest the foot, exactly, moved
    to the foot along the face's patch carried past its side (a least-squares step on its Jacobian there, in floats:
    the step is small). extra is what that step leaves over (map units: the foot's height off the carried patch, ~0
    unless the surface folds there). Faces whose side's point is further than window aren't placed."""

    def __init__(self, world, faces, below, foot, window):
        top = world.topology
        n = world.n
        f0 = below.face
        Ub, Vb = below.base
        scale = Fraction(1, 1 << n)
        u0 = (Fraction(Ub) + Fraction(float(below.d[0]))) * scale
        v0 = (Fraction(Vb) + Fraction(float(below.d[1]))) * scale
        self.uv, self.extra = {f0: (u0, v0)}, {f0: 0.0}
        clamp = lambda x: min(max(x, Fraction(0)), Fraction(1))
        queue = [f0]
        while queue:
            background.give_way()
            f = queue.pop(0)
            u, v = self.uv[f]
            corners = top._corners[f]
            sides = int(top.sides[f])
            for s in range(sides):
                g = top.across(f, s)
                if g is None or g in self.uv:
                    continue
                t = clamp(side_t(u, v, s, sides))
                e = top._side_edge[f][s]
                sides_g = int(top.sides[g])
                s2 = next(k for k in range(sides_g) if top._side_edge[g][k] == e)
                same = top._corners[g][s2] == corners[s]
                ue, ve = side_uv(s2, t if same else 1 - t, sides_g)
                ue, ve = Fraction(ue), Fraction(ve)
                place = exact_offset(world, g, (ue, Fraction(0)), (ve, Fraction(0)))
                gap = foot - place
                if not math.hypot(*gap) <= window:          # hypot: a far face's gap squared overflows
                    continue
                # The step solved in the mesh's units (map units over rho 2^n, as many as there are: 2^n alone is past
                # a float's range 1024 levels down, an endless plane's from the start), then scaled exactly
                jacobian = np.stack(top.chart.jacobians(g, float(ue), float(ve)), axis=1)
                step = np.linalg.lstsq(jacobian, gap, rcond=None)[0]
                unit = Fraction(world.rho) * (1 << n)
                self.uv[g] = (ue + Fraction(float(step[0])) / unit, ve + Fraction(float(step[1])) / unit)
                self.extra[g] = float(np.linalg.norm(jacobian @ step - gap))
                queue.append(g)
        # Each one's ideal point (x, and y over sin 36: both Q(sqrt 5) pairs)
        self.ideal = {f: faces.ideal_exact(f, u, v) for f, (u, v) in self.uv.items()}


# A level's tiles' places are whole-number coefficients from their face's root (int64): re-rooted at a tile near the
# drone once any is bigger than this (a root stays where it is as levels split, so tiles near the drone get further
# from it in their own units by phi a level)
COEF_LIMIT = 2 ** 40


# A face's sides' offsets are worked out in float64 while its corners' ring coefficients (level units, from its root)
# are under this: their distances are then right to some 1e-10 of a tile
FLOAT_SIDES = 1 << 20


def side_offsets(faces, f, corners):
    """Face f's sides' distances from a root, its corners given from it (ring points, level units): n . a for each
    side's outward unit normal n (Faces.side_normals) and its first corner a, padded to 4"""
    n = len(corners)
    out = np.empty(4)
    if max(abs(c) for corner in corners for c in corner) < FLOAT_SIDES:
        c = np.array(corners, dtype=np.float64)
        points = np.stack([c @ faces.rule.basis_x, c @ faces.rule.basis_y], axis=1)
        out[:n] = np.einsum("sj,sj->s", faces.side_normals[f, :n], points)
    else:
        for i in range(n):
            # n . a = (ey ax - ex ay) / |e|, exactly
            e = RING.sub(faces.polygon[f][(i + 1) % n], faces.polygon[f][i])
            (exa, exb), (eya, eyb) = RING.exact_xy(e)
            (axa, axb), (aya, ayb) = RING.exact_xy(corners[i])
            cross = q_sub(q_mul((eya, eyb), (axa, axb)), q_mul((exa, exb), (aya, ayb)))
            out[i] = float_sqrt(cross[0], cross[1], 5) * RING.stretch / faces.side_lengths[f, i]
    out[n:] = out[n - 1]
    return out


class Level:
    """Level d's tiles near where the drone was (center, map units of the world world_text, like surface.FloorBuilt),
    covering window of it (map units): each face's root, an exact ring point of the level (and once drawn, its map place
    and (u, v)), and each tile as arrays: its face, kind, rot, mirror and tau from its face's root as whole-number ring
    coefficients (coef)"""

    def __init__(self, d, world, center, rule):
        self.d, self.world_text, self.n, self.rule = d, world.text(), world.n, rule
        self.center, self.window = np.asarray(center, dtype=float), 0.0
        self.transform = None        # for surface.transform()
        self.roots = {}              # face -> [root tau, map place or None, u_r, v_r]
        self.scale = world.rho * rule.shrink_float(d, world.n)    # map units per (u, v) unit of level d: rho 2^n LAMBDA^-d
        self.set_tiles(np.zeros(0, np.int64), np.zeros(0, np.int8), np.zeros(0, np.int8), np.zeros(0, bool),
                       np.zeros((0, 4), np.int64))

    def set_tiles(self, face, kind, rot, mirror, coef):
        self.face, self.kind, self.rot, self.mirror, self.coef = face, kind, rot, mirror, coef
        self.rel = (np.stack([coef @ self.rule.basis_x, coef @ self.rule.basis_y], axis=1) if len(coef)
                    else np.zeros((0, 2)))
        self.params = None           # face_params() of every tile, until the tiles or their roots change

    def take(self, rows):
        self.set_tiles(self.face[rows], self.kind[rows], self.rot[rows], self.mirror[rows], self.coef[rows])

    def face_sides(self, faces, rows):
        """For tiles rows, of a mesh whose tiles are cut to their faces (Faces.clip): their faces' sides as half planes
        in the level's units from each face's root, (outward unit normals (t, 4, 2), offsets (t, 4)), a point p inside
        all four normal . p <= offset (a triangle's third side twice). Each side's offset is the root's distance from
        it: exactly once its corners are big (deep down a face's corners are far bigger than the tiles' places near the
        drone, and the distance of a line near the drone, from floats of them, would be all rounding), in float64 while
        they're under FLOAT_SIDES (shallow levels, thousands of faces: exactly, they were most of a first build). Kept a
        face and root at a time, whatever the tiles."""
        kept = self.__dict__.setdefault("_face_sides", {})
        fs, index = np.unique(self.face[rows], return_inverse=True)
        offsets = np.empty((len(fs), 4))
        grow = None
        new = [(f, self.roots[f][0]) for f in fs.tolist() if (f, self.roots[f][0]) not in kept]
        core = self.core(faces, None, new, "level_side_offsets", flat=False)
        if core is not None:
            # (Rust: deep down each face's is exact work in Q(sqrt 5))
            found = np.frombuffer(_native.level_side_offsets(core, self.d, new), dtype=np.float64).reshape(-1, 4)
            kept.update(zip(new, found))
        for i, f in enumerate(fs.tolist()):
            root = self.roots[f][0]
            found = kept.get((f, root))
            if found is None:
                if grow is None:
                    grow = self.rule.power(self.d)
                corners = [RING.sub(RING.mul(grow, c), root) for c in faces.polygon[f]]
                found = kept[(f, root)] = side_offsets(faces, f, corners)
            offsets[i] = found
        return faces.side_normals[fs][index], offsets[index]

    def outside(self, faces, rows, points):
        """How far points (t, 2: level units from each one's face's root) of tiles rows are outside their faces (the
        most they're past a side; negative inside)"""
        normals, offsets = self.face_sides(faces, rows)
        with np.errstate(over="ignore", invalid="ignore"):
            return (np.einsum("tsj,tj->ts", normals, points) - offsets).max(axis=1)

    def __getstate__(self):
        # (Its tiles kept in the core for the tint, level_tiles(), stay in this process: a build process doesn't ask,
        # and the core's handle doesn't pickle)
        state = dict(self.__dict__)
        state.pop("_core_tiles", None)
        return state

    def copy(self):
        """The same level for a build on another thread, which trims and re-roots what it's given: its own
        coefficients and roots (and what it's a copy of, for keep_copy())"""
        fresh = type(self).__new__(type(self))
        fresh.__dict__.update(self.__dict__)
        fresh.coef = self.coef.copy()
        fresh.roots = {f: list(r) for f, r in self.roots.items()}
        if "_face_sides" in self.__dict__:
            fresh._face_sides = dict(self._face_sides)
        fresh.source = (self, self.window)
        return fresh

    def core(self, faces, top, roots, call, flat=True):
        """The core's handle on the surface (Faces.core()) if roots ((face, root tau) pairs, some) can go to its call:
        whole-number roots and a surface it has (flat: one that works the surface's points out); else None"""
        if not roots:
            return None
        if not all(type(c) is int for _f, root in roots for c in root):
            return None
        # (a square or triangle map's faces, surface_cells.CellFaces, have no handle: the core has no rule of theirs)
        handle = getattr(faces, "core", None)
        return None if handle is None else handle(top, flat)

    def core_roots(self):
        """The roots as the core's calls take them: (face, root tau, None or (x, y, z, u_r, v_r))"""
        return [(f, r[0], None if r[1] is None else (float(r[1][0]), float(r[1][1]), float(r[1][2]), float(r[2]),
                                                     float(r[3]))) for f, r in self.roots.items()]

    def take_placed(self, world, placed):
        """The roots a core's call placed on its way ((face, x, y, z, u_r, v_r)), kept as place_root() keeps them"""
        for f, x, y, z, ur, vr in placed:
            root = self.roots[f]
            # (a shallow root's (u, v) are numpy's floats, as place_root() leaves them)
            root[1], root[2], root[3] = (np.array([x, y, z]), *((np.float64(ur), np.float64(vr))
                                                                if world.n < FLOAT_N else (ur, vr)))

    def place_roots(self, world, faces, fs):
        """The roots of faces fs that aren't placed yet, placed by the core where it can (Rust: place_root()'s places,
        all at once and without Python's lock. Deep down each is some 2 ms of Fractions here, and a giant level's
        frames place every face's root they're on: most of a Darb map's window)"""
        new = [(f, self.roots[f][0]) for f in fs if self.roots[f][1] is None]
        core = self.core(faces, world.topology, new, "level_place_roots")
        if core is None:
            return
        found = np.frombuffer(_native.level_place_roots(core, self.d, new, world.n, world.rho, world.anchor_point()),
                              dtype=np.float64).reshape(-1, 5)
        shallow = world.n < FLOAT_N
        for (f, _root), row in zip(new, found):
            root = self.roots[f]
            # (a shallow root's (u, v) are numpy's floats, as place_root() leaves them)
            root[1], root[2], root[3] = row[:3].copy(), *((row[3], row[4]) if shallow else (float(row[3]), float(row[4])))

    def place_root(self, world, faces, f):
        """Face f's root's map place and (u, v): exactly from the anchor deep down, in float64 from the mesh's own
        coordinates shallow (FLOAT_N: then float64 places the mesh's points to far under a level-n unit)"""
        root = self.roots[f]
        if root[1] is None:
            if world.n < FLOAT_N:
                x, y = RING.xy_float(root[0])
                scale = self.rule.shrink_float(self.d)
                du, dv = faces.uv_float(f, x, y)
                ur, vr = du * scale, dv * scale
                top = world.topology
                mesh = top.chart.points(f, ur, vr)
                root[1] = world.rho * math.ldexp(1.0, world.n) * (mesh - surface.d_float(world.anchor_point()))
                root[2], root[3] = ur, vr
            else:
                # Some 2 ms of Fractions a face: on a worker thread, the main thread's Python goes first
                background.give_way()
                u, v = faces.uv_exact(f, root[0], self.d)
                root[1] = exact_offset(world, f, u, v)
                root[2], root[3] = float_sqrt(u[0], u[1], 5), float_sqrt(v[0], v[1], 5)
        return root

    def face_params(self, world, faces, rows):
        """For tiles rows: each one's face's root's map place (t, 3), u_r and v_r (t,). Every tile's are worked out
        the first time and kept (a build asks some 15 times, and sorting the tiles' faces each time was a tenth of
        it)."""
        if self.params is None:
            fs, index = np.unique(self.face, return_inverse=True)
            self.place_roots(world, faces, fs.tolist())
            params = [self.place_root(world, faces, int(f)) for f in fs]
            place = np.array([p[1] for p in params]).reshape(-1, 3)
            ur = np.array([p[2] for p in params])
            vr = np.array([p[3] for p in params])
            self.params = (place[index], ur[index], vr[index])
        place, ur, vr = self.params
        return place[rows], ur[rows], vr[rows]

    def tile_frames(self, world, faces, rows, turn):
        """For tiles rows, turned by turn (t, 2, 2): each one's map place (t, 3) and frame G (t, 3, 2), so the point p
        of its prototile is at place + G p + bend's rows times (du^2, du dv, dv^2) of p's (u, v) parts, bend (t, 3, 3)
        and the (u, v) parts' maker B (t, 2, 2: (du, dv) = B p, level units). What map_points() works out a point at a
        time, taken apart into the tile's own share and its prototile's, so a kind's bars' corners are one product for
        all its tiles: with (du0, dv0) the tile's place from its face's root and (du, dv) a point's from the tile, the
        patch's Taylor expansion about the tile, to its second terms: the Jacobian there, and its second derivatives
        times s = phi^-d (a bilinear patch u eu + v ev + u v w's exactly: place + du (eu + (vr + s dv0) w) + dv (ev +
        (ur + s du0) w) + s du dv w; a curved one's to within its third derivatives times the tile's size cubed)."""
        top = world.topology
        face = self.face[rows]
        _place, ur, vr = self.face_params(world, faces, rows)
        small = self.rule.shrink_float(self.d)
        sin, cos = faces.ev_y[face], faces.ev_x[face]
        # Ideal (x, y) to (du, dv): dv = y / sin, du = x - dv cos
        to_uv = np.zeros((len(rows), 2, 2))
        to_uv[:, 0, 0] = 1.0
        to_uv[:, 0, 1] = -cos / sin
        to_uv[:, 1, 1] = 1.0 / sin
        rel = self.rel[rows]
        dv0 = rel[:, 1] / sin
        du0 = rel[:, 0] - dv0 * cos
        at_u, at_v = ur + small * du0, vr + small * dv0
        axes = np.stack(top.chart.jacobians(face, at_u, at_v), axis=2)                               # (t, 3, 2)
        # The patch's second terms about the tile (Taylor's: a curved patch's, du^2 / 2, du dv, dv^2 / 2; a bilinear
        # one's only its twist, du dv, which is all there is of them there)
        uu, uv, vv = top.chart.hessians(face, at_u, at_v)
        bent = (self.scale * small) * np.stack([uu / 2.0, uv, vv / 2.0], axis=1)                    # (t, 3, 3)
        B = to_uv @ turn
        return self.map_points(world, faces, rows, rel), self.scale * (axes @ B), bent, B

    def map_points(self, world, faces, rows, ideal):
        """Ideal points of tiles rows (level units, from each one's face's root: (t, ..., 2)) as map points (this
        world's)"""
        top = world.topology
        face = self.face[rows]
        place, ur, vr = self.face_params(world, faces, rows)
        extra = (1,) * (ideal.ndim - 2)
        shape = lambda a: a.reshape(a.shape[:1] + extra)
        dv = ideal[..., 1] / shape(faces.ev_y[face])
        du = ideal[..., 0] - dv * shape(faces.ev_x[face])
        # (Good to the world's unit, the drone's scale: a coarse level's tiles are many times that)
        offset = top.chart.step(face, ur, vr, du, dv, self.rule.shrink_float(self.d), unit=1 / world.N)
        return place.reshape((len(face),) + extra + (3,)) + self.scale * offset

    def reroot(self, limit=COEF_LIMIT):
        """Faces whose tiles have grown big coefficients (limit) get a tile near their middle as their root"""
        for f in list(self.roots):
            rows = np.flatnonzero(self.face == f)
            if not len(rows) or np.abs(self.coef[rows]).max() < limit:
                continue
            middle = rows[np.argmin(np.linalg.norm(self.rel[rows] - self.rel[rows].mean(axis=0), axis=1))]
            shift = self.coef[middle].copy()
            self.roots[f] = [self.moved_root(self.roots[f][0], shift), None, 0.0, 0.0]
            self.coef[rows] -= shift
        self.set_tiles(self.face, self.kind, self.rot, self.mirror, self.coef)

    def moved_root(self, root, shift):
        """A face's root's place, moved by a tile's coefficients"""
        return RING.add(root, tuple(int(c) for c in shift))

    def keep_near(self, world, faces, centers, window, center):
        """Keep the tiles whose halves come within window (map units) of the point below (center). Shallow, by their
        map places (float64 has them to far under a unit); deep, each face's in its ideal coordinates in the level's
        units, from the point below as that face sees it (exactly, once a face: Centers), which never overflows however
        big the level's tiles are in map units, then by their map places too where those are good enough"""
        rule = self.rule
        top = world.topology
        smooth = None
        core = faces.core(top)
        if core is None and hasattr(top.chart, "_core_ask"):
            # A smooth chart's points by its trees in the core, what they lack asked for and given (the smooth
            # Penrose monkey's builds held Python's lock here and in the steps round it some 9 s of a flight's dive, on
            # the worker threads, the frames waiting on them)
            smooth = top.chart.core()
            core = faces.core(top, flat=False) if smooth is not None else None
        if (core is not None and self.coef.dtype == np.int64 and (centers is not None or world.n < FLOAT_N)
                and all(type(c) is int for root in self.roots.values() for c in root[0])):
            # By the core (Rust: the same tiles kept, the same roots placed, without Python's lock, which this
            # holds on a worker thread for a tenth of a second a level in a deep dive)
            row = np.ascontiguousarray
            roots = self.core_roots()
            seen = ([(f, ideal[0], ideal[1], centers.extra[f]) for f, ideal in centers.ideal.items()]
                    if centers is not None and world.n >= FLOAT_N else [])
            arrays = (row(self.face, dtype=np.int64), row(self.kind, dtype=np.int8), row(self.rot, dtype=np.int8),
                      row(self.mirror, dtype=bool).view(np.uint8), row(self.coef), row(self.rel, dtype=np.float64))
            ask = lambda **chart: _native.level_keep_near(
                core, self.d, self.scale, *arrays, roots, world.n, world.rho, world.anchor_point(), seen,
                float(window), tuple(float(c) for c in center), **chart)
            rows, covered, placed, none = (top.chart._core_ask(smooth, lambda: ask(chart=smooth)) if smooth is not None
                                           else ask())
            self.take_placed(world, placed)
            rows = np.frombuffer(rows, dtype=np.int64)
            if none:
                if len(self.face):
                    self.take(rows)
                self.window = 0.0
                return
            self.take(rows)
            self.center = np.asarray(center, dtype=float)
            self.__dict__.pop("_at", None)       # covers()'s
            kept = set(self.face.tolist())
            self.roots = {f: r for f, r in self.roots.items() if f in kept}
            self.window = covered if len(rows) else 0.0
            self.reroot()
            return
        if faces.clip and len(self.face):
            # Tiles cut to their faces: only those whose descendants can reach the face (a rule's straddle past a tile
            # by its PAD at most) are its
            turn = rule.orient[self.rot, self.mirror.astype(np.int64)]
            cents = self.rel + np.einsum("tij,tj->ti", turn, rule.middles[self.kind])
            mine = self.outside(faces, np.arange(len(self.face)), cents) <= rule.radii[self.kind] + rule.pad
            if not mine.all():
                self.take(np.flatnonzero(mine))
        if not len(self.face):
            self.window = 0.0
            return
        turn = rule.orient[self.rot, self.mirror.astype(np.int64)]                     # (t, 2, 2)
        cents = self.rel + np.einsum("tij,tj->ti", turn, rule.middles[self.kind])
        if world.n < FLOAT_N:
            rows = np.arange(len(self.face))
            places = self.map_points(world, faces, rows, cents)
            reach = rule.radii[self.kind] * self.scale * faces.sigma_hi[self.face]
            with np.errstate(over="ignore", invalid="ignore"):
                away = np.linalg.norm(places - center, axis=1) - reach
                keep = away <= window
            covered = window
        else:
            keep = np.zeros(len(self.face), dtype=bool)
            away = np.full(len(self.face), math.inf)        # map units at least
            covered = math.inf
            grow = rule.q_grow(self.d)
            for f in np.unique(self.face).tolist():
                if f not in centers.ideal:
                    continue
                background.give_way()
                rows = np.flatnonzero(self.face == f)
                (xa, xb), (ya, yb) = RING.exact_xy(self.roots[f][0])
                cx, cy = centers.ideal[f]
                dx = q_sub(q_mul(cx, grow), (xa, xb))
                dy = q_sub(q_mul(cy, grow), (ya, yb))
                here = np.array([float_sqrt(dx[0], dx[1], 5), float_sqrt(dy[0], dy[1], 5) * RING.stretch])
                per = self.scale * max(float(faces.sigma[f]), 1e-300)      # map units an ideal level unit, at least
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    margin = max(window / per if per > 0.0 else 0.0, MIN_KEEP)
                    extra = centers.extra[f] / per if per > 0.0 else 0.0
                if not math.isfinite(margin):
                    margin = math.inf
                gap = np.linalg.norm(cents[rows] - here, axis=1) - rule.radii[self.kind[rows]]
                near = gap <= margin + extra
                with np.errstate(over="ignore", invalid="ignore"):
                    away[rows] = gap * per
                keep[rows[near]] = True
                if near.any():
                    covered = min(covered, margin * per)
            # A face's ideal units are at least per map units, and up to its greatest stretch: on a stretched face
            # (a Catmull-Clark icosahedron's, 3 to 1) that kept ten times the tiles the window reaches, each gone
            # through again by every level under this one and every build. Of those kept, the ones whose map places are
            # out of the window's reach go too, unless the window is a speck in a tile (MIN_KEEP: a
            # big level's places are only good to a ten-thousandth of a tile).
            # A few kept (a giant level's: the window a speck in its tiles) are near whatever their places: placing
            # each face's root exactly was a third of a deep endless plane's first settle (a thousand giant levels for
            # the floor's tint)
            rows = np.flatnonzero(keep)
            if len(rows) > FEW_KEPT:
                size = self.scale * faces.sigma_hi[self.face[rows]]
                with np.errstate(over="ignore", invalid="ignore"):
                    places = self.map_points(world, faces, rows, cents[rows])
                    out = np.linalg.norm(places - center, axis=1) - rule.radii[self.kind[rows]] * size
                    far = np.isfinite(out) & (out > np.maximum(window, MIN_KEEP * size))
                if far.any():
                    keep[rows[far]] = False
                    covered = min(covered, max(window, MIN_KEEP * float(size.min())))
        rows = np.flatnonzero(keep)
        if len(rows) > MAX_TILES:
            # A guard: the nearest kept, and the level said to cover only as far as the first one left out (by their
            # coefficients' size, it kept tiles anywhere in the window and still said it covered all of it)
            order = np.argsort(away[rows], kind="stable")
            dropped = away[rows[order[MAX_TILES]]]
            rows = rows[order[:MAX_TILES]]
            if math.isfinite(dropped):
                covered = min(covered, max(float(dropped), 0.0))
        self.take(rows)
        # What's kept is round center now: a build that trimmed a level round the drone left its old center, and the
        # level then claimed tiles it no longer had (covers())
        self.center = np.asarray(center, dtype=float)
        self.__dict__.pop("_at", None)       # covers()'s
        kept = set(self.face.tolist())
        self.roots = {f: r for f, r in self.roots.items() if f in kept}
        self.window = covered if len(rows) else 0.0
        self.reroot()


def near_faces(world, faces, center, window):
    """The faces whose corners' sphere comes within window of center (map units), shallow (float64)"""
    mesh_center = surface.d_float(world.anchor_point()) + center / (world.rho * math.ldexp(1.0, world.n))
    reach = window / (world.rho * math.ldexp(1.0, world.n))
    return np.flatnonzero(np.linalg.norm(faces.middle - mesh_center, axis=1) - faces.radius <= reach).tolist()


def level_zero(world, faces, centers, center, window):
    """Level 0: the tiles of the faces near the point below (Faces.tiles), each face's root its first tile's place; on
    a curved chart its corner 0 (its own frame's origin), always on the face: a girih tile's place is often a face or
    more off its pieces, and a point off its face is the surface's beyond its sides (relocated()), which around a cone
    corner is two places, one by each way round (the smooth Darb torus's tiles placed 1.3 off). A root is a point, the
    same one at every level below (LAMBDA times its coefficients)."""
    level = Level(0, world, center, faces.rule)
    face, kind, rot, mirror, coef = [], [], [], [], []
    on_face = not world.topology.chart.flat_cells
    for f in (near_faces(world, faces, center, window) if world.n < FLOAT_N else centers.uv):
        tiles = faces.tiles[f]
        root = RING.zero if on_face else tiles[0][3]
        level.roots[f] = [root, None, 0.0, 0.0]
        for k, r, m, tau in tiles:
            face.append(f)
            kind.append(k)
            rot.append(r)
            mirror.append(m)
            coef.append(RING.sub(tau, root))
    level.set_tiles(np.array(face, np.int64), np.array(kind, np.int8), np.array(rot, np.int8), np.array(mirror, bool),
                    np.array(coef, np.int64).reshape(-1, 4))
    return level


def level_below(world, parent, center):
    """The parent level's tiles' children, all of them (the next level's roots LAMBDA times the parent's: the same
    points), each once: a rule whose children straddle their parents' edges (darb_imam.py) lists some under two parents,
    with the same face, kind, turn and whole-number place from the face's root"""
    rule = parent.rule
    level = Level(parent.d + 1, world, center, rule)
    level.roots = {f: [RING.mul(rule.lambda_, r[0]), None, 0.0, 0.0] for f, r in parent.roots.items()}
    if len(parent.face) and parent.coef.dtype == np.int64:
        # By the core (whole numbers: the same arrays, in the same order, and without Python's lock, which this
        # holds on a worker thread)
        row = np.ascontiguousarray
        face, kind, rot, mirror, coef = _native.level_children(
            rule.name, row(parent.face, dtype=np.int64), row(parent.kind, dtype=np.int8), row(parent.rot, dtype=np.int8),
            row(parent.mirror, dtype=bool).view(np.uint8), row(parent.coef))
        level.set_tiles(np.frombuffer(face, dtype=np.int64), np.frombuffer(kind, dtype=np.int8),
                        np.frombuffer(rot, dtype=np.int8), np.frombuffer(mirror, dtype=bool),
                        np.frombuffer(coef, dtype=np.int64).reshape(-1, 4))
        return level
    grown = parent.coef @ rule.lambda_matrix.T
    parts = []
    for kind in rule.kinds:
        rows = np.flatnonzero(parent.kind == kind)
        if not len(rows):
            continue
        table = rule.child[kind]
        r, m = parent.rot[rows].astype(np.int64), parent.mirror[rows].astype(np.int64)
        for slot in range(len(table.kind)):
            parts.append((parent.face[rows], np.full(len(rows), table.kind[slot], np.int8),
                          table.rot[slot][r, m].astype(np.int8), table.mirror[slot][r, m],
                          grown[rows] + table.place[slot][r, m]))
    if parts:
        face, kind, rot, mirror, coef = (np.concatenate([p[i] for p in parts]) for i in range(5))
        if rule.straddle:
            keys = np.column_stack([face, kind.astype(np.int64), rot.astype(np.int64), mirror.astype(np.int64), coef])
            first, _inverse = unique_rows(keys)
            if len(first) < len(face):
                first = np.sort(first)
                face, kind, rot, mirror, coef = face[first], kind[first], rot[first], mirror[first], coef[first]
        level.set_tiles(face, kind, rot, mirror, coef)
    return level



def unique_rows(a):
    """The distinct rows of a whole-number array (n, k): each one's first row, and each row's distinct one's index
    (in sorted order). np.unique(axis=0) was a fifth of a level's build."""
    if not len(a):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    # Mostly the columns' spans multiply to under 2^62: one whole number a row, sorted at once
    low = a.min(axis=0)
    spans = (a.max(axis=0) - low + 1).tolist()
    if math.prod(spans) < 1 << 62:
        code = np.zeros(len(a), dtype=np.int64)
        for k, span in enumerate(spans):
            code = code * span + (a[:, k] - low[k])
        _codes, first, inverse = np.unique(code, return_index=True, return_inverse=True)
        return first, inverse.reshape(-1)
    order = np.lexsort(a.T[::-1])
    ordered = a[order]
    new = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    inverse = np.empty(len(a), dtype=np.int64)
    inverse[order] = np.cumsum(new) - 1
    return order[new], inverse

# ----- per map: the kept levels and the drawn ones -----

class State:
    def __init__(self, key, name):
        self.levels = {}             # d -> Level: never changed once here (the worker threads read them), only replaced
        self.lock = threading.Lock()     # held to go through levels or needs, or change needs
        self.cutting = {}            # d -> a threading.Event set once tiles()'s cut of d under way is in levels
        self.needs = {}              # d -> {engine: (a Drawn: what its latest build of d needs, when)}: tiles()
        self.drawn = {}              # d -> (level object or None (a coarse level with nothing in sight), Drawn)
        self.giant = None            # giant_tint()'s answers: d -> (color, Drawn whose window is how far it holds)
        self.giant_walk = None       # its last walk's: (top, color, the level it's from, Drawn: how far it holds)
        self.giant_tiles = {}        # parts_substitution's giant levels' tiles: d -> (the kept level's origin_of(), its own
                                     # copy, trimmed)
        self.jobs = {}               # d -> a build under way on a worker thread: (when, priority, its middle, the
                                     # world's text, whether coarse, whether wanted by the time it lands)
        self.ready = {}              # d -> its latest finished build still to write (built_level()'s)
        self.failed = set()          # levels whose build failed there: built here, where the error shows
        self.motion = schedule.motion_of(name)       # shared with the map's 3D parts
        self.tint = None             # the floor's tint as written (None: its own colors), and for which floor build
        self.tinted_floor = None
        self.swept = False           # whether the map's level objects not in use have been emptied (FloorTick.finish())
        self.key = key


_states = {}


def state_of(obj, top):
    st = _states.get(obj.name)
    if st is None or st.key != id(top):
        st = _states[obj.name] = State(id(top), obj.name)
    return st


def forget():
    """After loading a file (surface.forget()): another file's levels, labels and motifs don't apply"""
    _states.clear()
    _faces.clear()
    _motifs.clear()
    _colors.clear()
    from . import surface_cells
    surface_cells.forget()
    schedule.forget()
    background.forget()


def covers(world, text, record, center, window):
    """Whether something built for record's world, window and center (Level, Drawn) covers window around center (map
    units, this world: an array or a tuple)"""
    place, reach = placed_at(world, text, record)
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(math.dist(place, tuple(center)) + window <= reach)


def placed_at(world, text, record):
    """Where something built for record's world (Level, Drawn) is in this world's map, as plain floats: (its middle,
    how far its window reaches), kept on it until the world changes (asked of every level twice a tick, and of every
    giant level an endless plane's tint walks down, some 1,000)"""
    at = record.__dict__.get("_at")
    if at is None or at[0] != text:
        offset, scale = surface.transform(world, text, record)
        with np.errstate(over="ignore", invalid="ignore"):
            place = tuple((offset + scale * np.asarray(record.center, dtype=float)).tolist())
            reach = float(scale * record.window)
        at = record._at = (text, place, reach, record.window)
    elif at[3] != record.window:
        # Its window was cut since (keep_near()): the same place, a new reach
        _offset, scale = surface.transform(world, text, record)
        at = record._at = (text, at[1], float(scale * record.window), record.window)
    return at[1], at[2]


# kept_levels() asks this many levels coarser than the finest by default (each tick, whether each covers)
KEPT_ASKED = 48


def kept_levels(world, faces, below, st, finest, center, need, lowest=None):
    """Levels 0 to finest, each covering need(d) around center (map units), cut here and now: each that doesn't (or
    isn't kept yet) cut again from the one above it, which does by then (needs shrink down the levels). Every level from
    lowest (finest - KEPT_ASKED by default) is asked: a need that grows with the drone's speed (settle()) left a coarse
    level short while the finer ones covered, and its builds, short of its window, were stale as soon as they were
    written, built again and again. Coarser ones (giant: only the floor's tint asks for them) only up to the first that
    still covers: deep down there are a thousand and more.

    Only for the levels read in the tick: the giant ones (the floor's tint, the 3D parts' giant pieces). The levels the
    builds draw are cut where they're built (tiles()): cut here, ahead of the drone, they were a quarter of the main
    thread's time in a fast dive, and the 3D parts' builds cut them again for their own windows."""
    text = world.text()
    now = []

    def below_at(point):
        """The point below a cut's own center: deep down, keep_near() keeps a level's tiles round the point its
        Centers were worked out from (below), and says they're round the center it's given. Cut round where the drone
        will be (foot_soon) from the point below it now, a level said it held tiles it didn't, and every level cut from
        it came out empty; the 3D parts' builds failed, in the tick too, which ended the flight"""
        point = np.asarray(point, dtype=float)
        return below if np.array_equal(point, world.rho * below.foot) else surface.Below(world, point)
    lowest = max(0, finest - KEPT_ASKED) if lowest is None else max(0, min(lowest, finest))
    for k in range(lowest - 1, -1, -1):
        level = st.levels.get(k)
        if level is not None and covers(world, text, level, center, need(k)):
            break
        now.insert(0, k)
    for k in range(lowest, finest + 1):
        level = st.levels.get(k)
        if level is None or not covers(world, text, level, center, need(k)):
            now.append(k)
    if now:
        cut_below = below_at(center)
        window = lambda k: need(k) * SLACK + min(SLACK_TILES * surface_tile(world, faces, cut_below, k), 8.0 * need(k))
        # One cut for them all, each from the one cut before it or the kept one above it: its Centers worked out once
        # (a cut a level, a deep endless plane's first settle worked them out a thousand times)
        asked = set(now)
        parents = {k - 1: parent_of(world, faces, st, k) for k in now if k > 0 and k - 1 not in asked}
        cut = cut_levels(world, faces, cut_below, parents, [(k, window(k)) for k in now], center,
                         need(0) * SLACK * 2.0)
        with st.lock:
            st.levels.update(cut)


def let_go(st, finest):
    """The kept levels finer than finest (and what builds needed of them) let go"""
    with st.lock:
        for table in (st.levels, st.needs, st.giant_tiles):
            for k in [k for k in table if k > finest]:
                del table[k]


# A build's need of a level's tiles is widened by tiles() to the other builds' needs of it (want_tiles()) asked for
# within this long (s), as far as this many times the wider of the two
NEED_TIME = 0.5
NEED_MOST = 4.0


def want_tiles(st, engine, d, world, center, window, now):
    """A build of engine's ("floor", "parts") round center out to window (map units, this world) needs level d's
    tiles: for NEED_TIME, every cut of the level (tiles()) is that wide too"""
    record = Drawn(world.text(), world.n, np.array(center, dtype=float), float(window), 1.0)
    with st.lock:
        st.needs.setdefault(d, {})[engine] = (record, now)


def wanted_window(st, world, text, d, center, window, now):
    """How far round center (map units) level d's tiles are wanted: window, or as far as the builds asking for the
    level lately need (want_tiles())"""
    with st.lock:
        records = [r for r, when in st.needs.get(d, {}).values() if now - when <= NEED_TIME]
    widest = window
    for record in records:
        offset, scale = surface.transform(world, text, record)
        with np.errstate(over="ignore", invalid="ignore"):
            reach = scale * record.window
            far = float(np.linalg.norm(offset + scale * record.center - center)) + reach
        if math.isfinite(far):
            widest = max(widest, min(far, NEED_MOST * max(window, reach)))
    return widest


def kept(st, world, faces, text, d, center, window):
    """Kept level d if it covers window round center (map units, this world), in this world (rebased()), else None"""
    level = st.levels.get(d)
    if level is None or not covers(world, text, level, center, window):
        return None
    if level.world_text != text:
        fresh = rebased(world, faces, level)
        with st.lock:
            if st.levels.get(d) is level:
                st.levels[d] = fresh
        level = fresh
    return level


def tiles(st, world, faces, d, center, window):
    """Level d's tiles covering window round center (map units, this world), as a Level of its own (the caller's to trim
    and re-root): a kept level's, or cut from the finest kept level that covers the window, with the levels between,
    each round center and as wide as the builds asking for it lately need (want_tiles()), and kept for the next build,
    the floor's or the 3D parts'. A level being cut is waited for: two builds of a new level (the floor's and the
    parts') cut it once. Levels apart are cut at once (one cut at a time, a worker thread often waited on the other's,
    and the floor's builds were drawn late). Nothing here touches Blender, so it runs where the builds do, on the worker
    threads, or in the tick when a build is done there.

    Cut in the tick round where the drone would be, the floor's levels took a quarter of the main thread's time in a
    fast dive, and each 3D parts' build cut its level again on the worker thread for its own window (some 40% of its
    time there)."""
    if periodic(faces):
        # A square map's cells, found anew: whole numbers from the root, nothing to walk down from the level above
        from . import surface_cells
        return surface_cells.tiles(world, faces, d, center, window)
    text = world.text()
    center = np.asarray(center, dtype=float)
    while True:
        found = kept(st, world, faces, text, d, center, window)
        if found is not None:
            return found.copy()
        k, parent = d - 1, None
        while k >= 0:
            parent = kept(st, world, faces, text, k, center, window)
            if parent is not None:
                break
            k -= 1
        with st.lock:
            busy = next((st.cutting[j] for j in range(k + 1, d + 1) if j in st.cutting), None)
            if busy is None:
                done = threading.Event()
                for j in range(k + 1, d + 1):
                    st.cutting[j] = done
                break
        # (The main thread's wait, when a build's done in the tick: the worker cutting isn't to give way to it)
        with background.waiting():
            busy.wait()
    try:
        # Each level cut as wide as it's wanted, and as any finer one cut from it (its children reach only as far)
        now = time.perf_counter()
        windows, widest = {}, window
        for j in range(d, k, -1):
            widest = max(widest, wanted_window(st, world, text, j, center, window, now))
            windows[j] = widest
        below = surface.Below(world, center)
        keep = lambda j: windows[j] * SLACK + min(SLACK_TILES * surface_tile(world, faces, below, j), 8.0 * windows[j])
        cut = cut_levels(world, faces, below, {} if parent is None else {k: parent},
                         [(j, keep(j)) for j in range(k + 1, d + 1)], center, widest * SLACK * 2.0)
        with st.lock:
            st.levels.update(cut)
    finally:
        with st.lock:
            for j in range(k + 1, d + 1):
                if st.cutting.get(j) is done:
                    del st.cutting[j]
        done.set()
    return cut[d].copy()


def keep_copy(st, level):
    """A copy of a kept level that a build re-rooted, and placed its roots for (exactly, deep down), kept in its place,
    if it still holds what it was copied from (not trimmed) and that's still kept: the same tiles, worked out once.
    Thrown away, every coarse build re-rooted its copy and placed its roots again, some 2 ms a face deep down, in the
    tick for a level never drawn (a climb's new coarse levels). The level isn't changed after this."""
    source = getattr(level, "source", None)
    if source is None or level.window < source[1] or len(level.face) != len(source[0].face):
        return
    with st.lock:
        if st.levels.get(level.d) is source[0]:
            level.source = None
            st.levels[level.d] = level


def parent_of(world, faces, st, k):
    """Level k - 1 as kept, in this world (rebased())"""
    parent = st.levels[k - 1]
    if parent.world_text != world.text():
        parent = st.levels[k - 1] = rebased(world, faces, parent)
    return parent


def cut_levels(world, faces, below, parents, cuts, center, centers_window):
    """Levels cut round center: cuts = [(k, window)] in order, each kept for its window from the level above it (one
    cut here before it, or parents[k - 1]; level 0 from the faces), and holding what its parent's tiles' children
    reach, no more (keep_near() would say the whole window it was cut for); below is the point below center. Returns
    {k: Level}. Nothing here touches Blender or the levels given (it reads them), so it can run on the worker thread."""
    centers = Centers(world, faces, below, center, centers_window) if world.n >= FLOAT_N else None
    out = {}
    for k, window in cuts:
        if k == 0:
            level = level_zero(world, faces, centers, center, window)
            level.keep_near(world, faces, centers, window, center)
        else:
            parent = out.get(k - 1) or parents[k - 1]
            source = parent
            # A parent kept far wider than this window (a coarse level the floor keeps out to the clip end) is cut to
            # what its children can reach first: its children straddle it by its rule's PAD at most (stretched faces
            # allowed for). Cut whole, a Darb-i Imam parent's 211 children a tile were made and thrown away, up to a
            # million a cut, and the 3D frames' builds took seconds.
            reach = window + PAD_STRETCH * parent.rule.pad * surface_tile(world, faces, below, k - 1)
            if len(parent.face) * parent.rule.most_children > TRIM_MIN and parent.window > schedule.OVERBUILT * reach:
                parent = parent.copy()
                parent.keep_near(world, faces, centers, reach, center)
            level = level_below(world, parent, center)
            level.keep_near(world, faces, centers, window, center)
            with np.errstate(over="ignore", invalid="ignore"):
                held = float(source.window - np.linalg.norm(source.center - center))
            if math.isfinite(held):
                level.window = min(level.window, held)
        out[k] = level
    return out


def rebased(world, faces, level):
    """A kept level with its map places worked out in this world (its tiles and roots are the same: the tiles' arrays
    shared, as copy()'s are, their places in level units too, not worked out again from their coefficients, a third
    of a millisecond for a giant level's thousands of tiles at every loop)"""
    offset, scale = surface.transform(world, world.text(), level)
    fresh = Level(level.d, world, offset + scale * level.center, level.rule)
    fresh.window = scale * level.window
    fresh.face, fresh.kind, fresh.rot, fresh.mirror, fresh.coef, fresh.rel = (level.face, level.kind, level.rot,
                                                                              level.mirror, level.coef, level.rel)
    if "_core_tiles" in level.__dict__:
        fresh._core_tiles = level._core_tiles
    fresh.roots = {f: [r[0], None, 0.0, 0.0] for f, r in level.roots.items()}
    fresh.origin = origin_of(level)
    return fresh


def for_build(level):
    """level as a build on another thread or in a process of its own is handed it: a copy of its own (Level.copy(): a
    build trims and re-roots what it's given), without the kept levels it's a copy of (source, origin). Those are
    the map's own, which the tick goes on changing, and they went along with it: a giant level's 27 tiles took the
    35,000 they were cut from with them, 8 MB pickled for every window build of an endless plane's frames where
    0.1 MB was wanted, and now and then while the tick was adding to one (pickle: "dictionary changed size during
    iteration", the build failed)."""
    own = level.copy()
    own.__dict__.pop("source", None)
    own.__dict__.pop("origin", None)
    return own


def origin_of(level):
    """The level a kept one's tiles were cut as: itself, or what it was rebased or copied from (the same tiles)"""
    return level.__dict__.get("origin") or level


def surface_tile(world, faces, below, d):
    """Level d's tile edge where the drone is, map units: the faces' edges blended across the face below from its
    corners' (corner_edges()), so it changes smoothly over the mesh. The face's own edge jumped at every side, and
    every level's window, bars' width on screen and fade with it: crossing onto a face a sixth bigger, every level was
    short of its window at once, sixteen builds were asked for in a tick, and the worker thread fell up to 2.5 s behind
   ."""
    top = world.topology
    f = below.face
    corner = corner_edges(top)[np.asarray(top.corners[f])]
    N = world.N
    # The point's (u, v) as Below has it (a factor k map's N = k^n is past a float's range 646 loops of 3 down)
    inv_n = 1 / N
    u = min(max(surface.quotient(below.base[0], N) + float(below.d[0]) * inv_n, 0.0), 1.0)
    v = min(max(surface.quotient(below.base[1], N) + float(below.d[1]) * inv_n, 0.0), 1.0)
    if len(corner) == 4:
        edge = ((1.0 - u) * (1.0 - v) * corner[0] + u * (1.0 - v) * corner[1] + u * v * corner[2]
                + (1.0 - u) * v * corner[3])
    else:
        edge = (1.0 - u - v) * corner[0] + u * corner[1] + v * corner[2]
    return world.rho * float(edge) * faces.rule.shrink_float(d, world.n)


def corner_edges(top):
    """Each mesh vertex's tile edge: the mean of its faces' (each face's the geometric mean of its sides' lengths at
    its first corner), kept on the topology"""
    found = getattr(top, "_corner_edges", None)
    if found is None:
        edge = top.chart.edge_sizes()
        found = np.array([float(np.mean([edge[f] for f, _c in vf])) if vf else 0.0 for vf in top.vertex_faces])
        top._corner_edges = found
    return found


# ----- drawing -----

_motifs = {}


def motif_of(obj, outline=None, half_width=None):
    """The map's motif: outlined as its settings say, or with outline (0 for plain bars) and half_width"""
    outline = float(setting(obj, "outline")) if outline is None else outline
    half_width = float(setting(obj, "half_width")) if half_width is None else half_width
    rule = rule_of(obj)
    if getattr(rule, "periodic", False):
        # A square map's pieces: outlined, or (outline 0) their cores alone. Kept for the map (read again after a file
        # loads, forget()): going through its pieces' properties every tick would cost more than drawing them
        share = float(setting(obj, "outline"))
        key = (obj.name, rule.name, share, outline > 0.0)
        if key not in _motifs:
            pieces = [(np.reshape(np.array(list(p["uv"]), dtype=float), (-1, 2)), str(p["paint"]))
                      for p in (setting(obj, "pieces") or [])]
            _motifs[key] = Pieces(pieces, share, cores=outline <= 0.0, strips=list(setting(obj, "strips") or []))
        return _motifs[key]
    key = (rule.name, str(setting(obj, "style")), half_width, outline)
    if key not in _motifs:
        _motifs[key] = (Edges if key[1] == "edges" else Hankin)(rule, *key[1:])
    return _motifs[key]


def motifs_of(obj):
    """(outlined, cores) motifs for level_bars(): the bars, and their cores alone (as wide as an outlined bar's core)"""
    core = float(setting(obj, "half_width")) * (1.0 - 2.0 * float(setting(obj, "outline")))
    return motif_of(obj), motif_of(obj, 0.0, core)


# Face codes (level_bars()): a bar's core, an outline strip, and a far bar drawn whole in its core and strips' mean color;
# plus CODES times its paint (motif.Motif.paints: a Hankin motif's are all 0)
CORE, STRIP, BLEND = 0, 1, 2
CODES = 3


def motif_bars(motif, kind, mirror):
    """A motif's bars for a kind and mirroring, laid out for level_bars(): (polygons (p, k, 2), counts (p,), codes
    (p,), their corners in one row (p k, 2), their middles (p, 2), and {corners a polygon: which polygons})"""
    kept = motif.__dict__.setdefault("_laid_out", {})
    found = kept.get((kind, mirror))
    if found is None:
        polygons, counts = (motif.bars_reversed if mirror else motif.bars)[kind]
        codes = (np.where(motif.edges[kind], STRIP, CORE) + CODES * motif.paints[kind]).astype(np.int8)
        valid = np.arange(polygons.shape[1]) < counts[:, None]
        middles = (polygons * valid[..., None]).sum(axis=1) / np.maximum(counts, 1)[:, None]
        by_size = {int(size): np.flatnonzero(counts == size) for size in np.unique(counts)}
        found = kept[(kind, mirror)] = (polygons, counts, codes, polygons.reshape(-1, 2), middles, by_size)
    return found


def push_rooms(frames, camera, distance, height, drop=0.0):
    """For tiles' frames (Level.tile_frames()): how far each one's bars may stand off its surface toward the camera
    (surface.push_room(), for the camera's height over its plane, its distance at most, and the drone's height), and
    how fast a straight piece across it rises off the surface toward the camera, the most it can (map units over level
    units squared: a piece L long stands L^2 / 4 times that off it at its middle), and the camera's height over it
    that room is for: the room for a camera come down by drop, to cut for, and the camera's height over it as it is,
    to measure what's cut by. The rise is the greatest of the tile's curvature form's values along the side the
    camera's on, or
    0 where the surface curves away from the camera every way (a dome's, a tube's outside, seen from outside): there a
    piece sags away, under the layer over it."""
    place, G, bent, B = frames
    normal = np.cross(G[:, :, 0], G[:, :, 1])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    toward = np.einsum("tk,tk->t", normal, camera - place)
    normal *= np.where(toward < 0.0, -1.0, 1.0)[:, None]
    # The surface's rise toward the camera, in (du, dv): q_uu du^2 + q_uv du dv + q_vv dv^2 (bent's rows), then in the
    # prototile's own units, (du, dv) = B p
    q = np.einsum("tk,tik->ti", normal, bent)
    form = np.empty((len(q), 2, 2))
    form[:, 0, 0], form[:, 1, 1] = q[:, 0], q[:, 2]
    form[:, 0, 1] = form[:, 1, 0] = q[:, 1] / 2.0
    form = B.transpose(0, 2, 1) @ form @ B
    a, b, c = form[:, 0, 0], form[:, 0, 1], form[:, 1, 1]
    rise = np.maximum((a + c) / 2.0 + np.sqrt(((a - c) / 2.0) ** 2 + b * b), 0.0)
    room = surface.push_room(np.maximum(np.abs(toward) - drop, 0.0), distance, height)
    over = surface.push_room(np.abs(toward), distance, height) / (surface.PUSH_SHARE * surface.PUSH_STEP)
    return room, rise, over, np.abs(toward)


def descent_room(toward, distance, camera_height, up):
    """How far the camera may come down (map units) before a bar standing up off the surface toward it, toward the
    camera along the surface's normal and distance from it, has more than its room (surface.push_room()). Each of the
    room's three terms falls as the camera comes down, at its own rate: the camera's height over the bar and its
    distance by as much as it comes down at most, the floor of PUSH_LEAST_HEIGHT of the drone's height by that share
    of it, the floor of PUSH_LEAST_ANGLE at the bar's distance by that angle's sine of it; the room is the most of them.
    (It was taken as the room less the bar's rise, as if each term fell as fast as the camera: on a bent face, where a
    bar's room is a floor's, a build was due again a sixth of the way down instead of the whole way, and the smooth
    triangles' monkey's top levels were built again every tick of a slow dive, 11 December 2026. The core's
    bars::descent_room(), the same.)"""
    r = up / (surface.PUSH_SHARE * PUSH_STEP)
    down = np.minimum(toward, distance) - r
    if surface.PUSH_LEAST_HEIGHT > 0.0:
        down = np.maximum(down, camera_height - r / surface.PUSH_LEAST_HEIGHT)
    sine = math.sin(surface.PUSH_LEAST_ANGLE)
    if sine > 0.0:
        down = np.maximum(down, distance - r / sine)
    return down


def camera_height(height):
    """The camera's height now, for a level cut for it come down to height (SPLIT_AHEAD of it: the bars are cut for the
    drone that low, and measured as it is)"""
    return height / SPLIT_AHEAD if SPLIT_AHEAD > 0.0 else height


def level_bars(world, faces, level, motifs, center, window, box=False, camera=None, outline_within=0.0, height=0.0,
               cover_reach=None):
    """Level's bars within window of center, as polygons of map points (this world: level must be of it): (corners
    (m, 3), sizes, codes (CORE, STRIP, BLEND), whether any bar was cut into pieces: its geometry then holds for a
    camera this near, SPLIT_FOLLOW; and the lift, how far the camera may come down before a piece stands off toward it
    by more than the layer over it has room for, halve_off()'s; and with box and cover_reach, the code of a bar that
    holds the disk of that radius round center, as cut to the box before it's cut into pieces, or None: built_level()'s
    cover, which pieces cut short for a camera low over a bend no longer showed, so every coarser level was drawn and
    built too). Each kind and mirroring's bars for all its tiles at once. With box, every bar
    that comes within the box of half side window round center, cut to it (a coarse level's).

    motifs = (outlined, cores): the tiles within outline_within of the camera (map units) are drawn outlined, the rest
    as their cores alone, at a fifth of the faces (outlines everywhere were 42k faces a level). The strips are the
    floor's color, so on the floor the two look the same; only on a coarser level's bar do the strips show, and they're
    narrow by then. (Far bars whole in the mean color looked the same only under a pixel: on the floor, a bar switching
    between the two grew or shrank by its strips, and the flight harness saw it at loops.)

    On a bent face (its blend twisted) a bar is cut across into pieces short enough that each, flat between its
    corners, stays within BAR_FLATNESS of its distance from the camera (at least the drone's height) of the face: drawn
    whole, a long bar's middle sank under the floor, which split finer near the drone, and the floor showed through
    its side, differently after every loop (Catmull-Clark icosahedron).

    Only the tiles that can reach the window (or the box) are gone through at all, and where no bar is cut (no box,
    and the face flat enough for whole bars, as every one is a few loops down), a kind's bars' corners are one product
    for all its tiles, each tile's place and frame times its prototile's bars (Level.tile_frames()): gathering each
    polygon's face and working its corners out one polygon at a time took three times as long."""
    out_corners, out_sizes, out_codes = [], [], []
    split_any = False
    # How far the camera could come down before one of the pieces stood off toward it by more than the layer over it
    # has room for (halve_off()'s lift): -inf where none was measured
    lift = -math.inf
    cover = None
    if not len(level.face):
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.int8), False, lift, cover
    outlined, cores = motifs
    rule = level.rule
    # The level's bars by the core (Rust), and here only the tiles it leaves (none, as it is)
    only = None
    drawn = core_bars(world, faces, level, motifs, center, window, box, camera, outline_within, height, cover_reach)
    if drawn is not None:
        corners, sizes, codes, lift, split_any, cover, left = drawn
        if len(sizes):
            out_corners.append(corners)
            out_sizes.append(sizes)
            out_codes.append(codes)
        only = np.zeros(len(level.face), dtype=bool)
        only[left] = True
    rots = level.rot.astype(np.int64)
    top = world.topology
    twist = top.chart.bend_norms()
    small = rule.shrink_float(level.d)
    for kind in rule.kinds:
        for mirror in (False, True):
            every = np.flatnonzero((level.kind == kind) & (level.mirror == mirror))
            if only is not None:
                every = every[only[every]]
            if not len(every):
                continue
            # Each tile's middle, and how far its corners can be from it (map units): only those that can reach the
            # window, or the box, go on
            turn = rule.orient[rots[every], int(mirror)]
            cents = level.rel[every] + turn @ rule.middles[kind]
            places = level.map_points(world, faces, every, cents)
            reach = rule.radii[kind] * level.scale * faces.sigma_hi[level.face[every]]
            with np.errstate(over="ignore", invalid="ignore"):
                if box:
                    near = np.all(np.abs(places - center) - reach[:, None] <= window, axis=1)
                else:
                    near = np.linalg.norm(places - center, axis=1) - reach <= window
            every, places, reach = every[near], places[near], reach[near]
            # Tiles cut to their faces (Faces.clip): those across a side of theirs go a polygon at a time, cut to it
            crossing = None
            if faces.clip and len(every):
                past = level.outside(faces, every, cents[near])
                mine = past <= rule.radii[kind]
                every, places, reach, crossing = every[mine], places[mine], reach[mine], past[mine] > -rule.radii[kind]
            if not len(every):
                continue
            # Each tile's distance from the camera, for its outlines and its bars' pieces
            distance = np.full(len(every), math.inf)
            if camera is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    distance = np.linalg.norm(places - camera, axis=1)
                    close = distance <= outline_within
                    distance = np.maximum(distance - reach, height)
                groups = ((close, outlined), (~close, cores)) if outlined is not cores else ((close | ~close, outlined),)
            else:
                groups = ((np.ones(len(every), bool), outlined),)
            # The longest piece (level units) where the camera is nearest: a straight piece of length L across a blend
            # with twist w strays from it by at most |w| (L phi^-d in (u, v), times 2 for a rhomb's slant)^2 / 4. Each
            # tile's camera point in its level units (its blend taken as affine there) and how far along a bar the
            # camera's distance has surely grown fourfold (distance over the face's least stretch), for split_along()
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                bend = twist[level.face[every]] * level.scale * small
                longest = np.where(bend > 0.0, np.sqrt(BAR_FLATNESS * distance / bend), math.inf)
                step = 4.0 * distance / (level.scale * np.maximum(faces.sigma[level.face[every]], 1e-300))
            # ... and short enough to stand toward the camera by no more than the layer over this one has room for
            # (surface.push_room()), from each tile's frame (its Taylor expansion's, which the tiles drawn whole are
            # placed by below too)
            frames = None
            rise = over = None
            allowed = BAR_FLATNESS * distance
            if camera is not None and (bend > 0.0).any():
                frames = level.tile_frames(world, faces, every, rule.orient[rots[every], int(mirror)])
                # Cut for the drone come down to height (its SPLIT_AHEAD): a build cut for where it is was due
                # again as soon as it came down at all, and the worker threads did nothing else
                room, rise, over, toward = push_rooms(frames, camera, distance, height, height * (1.0 / SPLIT_AHEAD - 1.0))
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    by_push = np.where(rise > 0.0, np.sqrt(4.0 * room / rise), math.inf)
                    # Out along a bar the room grows with the camera's height over the surface, not with its distance
                    # (split_along()'s bands, each twice as long as the last, were for the distance's room: a coarse
                    # bar deep down, the surface under it nearly flat, was cut for the drone's height near the camera
                    # and was 40,000 heights long pieces near the horizon, standing 10 heights up). Where the surface
                    # rises toward the camera, the camera's height over it grows by that rise: room for pieces twice as
                    # long (four times the height) once the rise is three times the height here
                    push_step = np.sqrt(3.0 * over / np.where(rise > 0.0, rise, 1.0))
                binds = by_push < longest
                longest = np.where(binds, by_push, longest)
                step = np.where(binds, np.minimum(step, push_step), step)
                allowed = np.minimum(allowed, room)
            seen = np.zeros((len(every), 2))
            span = max(bar_span(motif, kind, mirror) for _pick, motif in groups)
            if camera is not None and (longest < span).any():
                frame = level.rel[every][:, None, :] + np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
                p = level.map_points(world, faces, every, frame)                 # (t, 3, 3)
                axes = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)  # (t, 3, 2)
                gram = np.einsum("tki,tkj->tij", axes, axes)
                rhs = np.einsum("tki,tk->ti", axes, camera - p[:, 0])
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    det = gram[:, 0, 0] * gram[:, 1, 1] - gram[:, 0, 1] ** 2
                    a = (gram[:, 1, 1] * rhs[:, 0] - gram[:, 0, 1] * rhs[:, 1]) / det
                    b = (gram[:, 0, 0] * rhs[:, 1] - gram[:, 0, 1] * rhs[:, 0]) / det
                seen = level.rel[every] + np.nan_to_num(np.stack([a, b], axis=1))
            for pick, motif in groups:
                sel = every[pick]
                polygons, counts, codes, flat, middles, by_size = motif_bars(motif, kind, mirror)
                if not len(sel) or not len(polygons):
                    continue
                # The tiles whose bars are all short enough to stay whole (far enough from the camera, or on a face
                # flat enough), unless they're cut to a box: each one's place and frame times the prototile's corners
                tile_long, tile_seen, tile_step = longest[pick], seen[pick], step[pick]
                whole = np.zeros(len(sel), dtype=bool) if box else ~(tile_long < bar_span(motif, kind, mirror))
                if crossing is not None:
                    whole &= ~crossing[pick]
                if whole.any():
                    turn = rule.orient[rots[sel[whole]], int(mirror)]            # (t, 2, 2)
                    if frames is not None:
                        rows_whole = np.flatnonzero(pick)[whole]
                        place, G, bent, B = (part[rows_whole] for part in frames)
                        # A whole tile's longest bar rises rise span^2 / 4 off the surface toward the camera at most:
                        # the lift is the least way down before one of them has more than its room (descent_room())
                        lift = max(lift, float(np.max(-descent_room(
                            toward[rows_whole], distance[rows_whole], camera_height(height),
                            rise[rows_whole] * bar_span(motif, kind, mirror) ** 2 / 4.0))))
                    else:
                        place, G, bent, B = level.tile_frames(world, faces, sel[whole], turn)
                    turned = G.transpose(0, 2, 1)
                    corners = place[:, None, :] + flat @ turned                  # (t, p k, 3)
                    inside = place[:, None, :] + middles @ turned                # (t, p, 3)
                    # The patch's bend within a tile, unless it's under a float32 step of the tile by far (deep down)
                    if np.abs(bent).max() > 1e-12 * np.abs(G).max():
                        for points, out in ((flat, corners), (middles, inside)):
                            uv = points @ B.transpose(0, 2, 1)
                            du, dv = uv[..., 0], uv[..., 1]
                            out += (du * dv)[..., None] * bent[:, None, 1, :]
                            if bent[:, 0].any() or bent[:, 2].any():
                                out += (du * du)[..., None] * bent[:, None, 0, :]
                                out += (dv * dv)[..., None] * bent[:, None, 2, :]
                    if not top.chart.flat_cells:
                        # A curved patch's expansion checked against the surface at the prototile's outermost
                        # corners: a tile it strays from by more than its bars may (BAR_FLATNESS of the distance) goes a
                        # polygon at a time, its corners the surface's own (by a corner where 16 triangles meet, the
                        # smooth Darb torus's, a tile's expansion missed the surface by most of a tile)
                        probe = outermost(flat)
                        ideal_probe = level.rel[sel[whole]][:, None, :] + flat[probe] @ turn.transpose(0, 2, 1)
                        true = level.map_points(world, faces, sel[whole], ideal_probe)
                        with np.errstate(over="ignore", invalid="ignore"):
                            off = np.linalg.norm(true - corners[:, probe], axis=2).max(axis=1)
                            good = off <= (allowed[pick][whole] if frames is not None
                                           else BAR_FLATNESS * distance[pick][whole])
                        if not good.all():
                            corners, inside = corners[good], inside[good]
                            whole[np.flatnonzero(whole)[~good]] = False
                    with np.errstate(over="ignore", invalid="ignore"):
                        inside = np.linalg.norm(inside - center, axis=2) <= window
                    corners = corners.reshape(len(corners), len(polygons), polygons.shape[1], 3)
                    for size, columns in by_size.items():
                        kept = inside[:, columns]
                        if kept.any():
                            out_corners.append(corners[:, columns, :size][kept].reshape(-1, 3))
                            out_sizes.append(np.full(int(kept.sum()), size, dtype=np.int64))
                            out_codes.append(np.broadcast_to(codes[columns], kept.shape)[kept])
                    if whole.all():
                        continue
                    sel, tile_long, tile_seen, tile_step = sel[~whole], tile_long[~whole], tile_seen[~whole], tile_step[~whole]
                # The rest a polygon at a time: cut to the box, or across into pieces
                turn = rule.orient[rots[sel], int(mirror)]
                x, y = polygons[..., 0], polygons[..., 1]
                pts = np.stack([turn[:, 0, 0, None, None] * x + turn[:, 0, 1, None, None] * y,
                                turn[:, 1, 0, None, None] * x + turn[:, 1, 1, None, None] * y], axis=-1)
                pts += level.rel[sel][:, None, None, :]
                # One row a bar polygon: its tile, its corners in level units, how many, its code, its pieces' length
                rows = np.repeat(sel, len(polygons))
                row_counts = np.tile(counts, len(sel))
                row_codes = np.tile(codes, len(sel))
                row_long = np.repeat(tile_long, len(polygons))
                row_seen = np.repeat(tile_seen, len(polygons), axis=0)
                row_step = np.repeat(tile_step, len(polygons))
                ideal = pts.reshape(-1, pts.shape[2], 2)
                if faces.clip:
                    normals, offsets = level.face_sides(faces, rows)
                    for j in range(4):
                        ideal, row_counts = tiling.clip_half_planes(ideal, row_counts, normals[:, j], offsets[:, j])
                    # Slivers left where a bar's side lies along a face's side (kept or not by the last bit) dropped
                    good = (row_counts >= 3) & (np.abs(polygon_areas(ideal, row_counts)) > SLIVER)
                    ideal, row_counts, rows, row_codes = ideal[good], row_counts[good], rows[good], row_codes[good]
                    row_long, row_seen, row_step = row_long[good], row_seen[good], row_step[good]
                if box:
                    # Cut to the box first (in map units, with the level units carried along as two more coordinates:
                    # the cut's new corners are where the same mix of the corners is, on the face), then split what's
                    # left: a coarse level's bars are long, and split whole, most of the pieces were cut away after
                    ideal, row_counts, keep = box_cut(level, world, faces, rows, ideal, row_counts, center, window)
                    rows, row_codes, row_long = rows[keep], row_codes[keep], row_long[keep]
                    row_seen, row_step = row_seen[keep], row_step[keep]
                    if cover_reach is not None and cover is None and len(rows):
                        # Only a bar at least the disk's width across (in level units, at its face's greatest
                        # stretch) can hold it: the rest aren't placed for it (all of them took 0.4 s a coarse build)
                        valid = np.arange(ideal.shape[1]) < row_counts[:, None]
                        lo = np.where(valid[..., None], ideal, np.inf).min(axis=1)
                        hi = np.where(valid[..., None], ideal, -np.inf).max(axis=1)
                        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                            wide = (hi - lo).min(axis=1) >= 2.0 * cover_reach / (
                                level.scale * np.maximum(faces.sigma_hi[level.face[rows]], 1e-300))
                        wide = np.flatnonzero(wide)
                        if len(wide):
                            cut = level.map_points(world, faces, rows[wide], np.nan_to_num(ideal[wide]))
                            cover = covering(cut[valid[wide]], row_counts[wide], row_codes[wide], center, cover_reach)
                corners2, row_counts, parent = split_along(ideal, row_counts, row_long, row_seen, row_step, span)
                split_any |= len(parent) > len(ideal)
                rows, row_codes = rows[parent], row_codes[parent]
                places2 = level.map_points(world, faces, rows, corners2)           # (r, k, 3)
                if frames is not None:
                    # Measured: a coarse level's pieces (its tiles as big as faces, curving every way across one),
                    # and a plain level's where its tile curves up toward the camera (elsewhere they sag away); not
                    # those the face's bound on its bend (bend: over the sag of any piece L long, bend L^2, by four
                    # times at least) already holds to half their room either way (measured, all of them were a
                    # third of a level's build)
                    rising = np.zeros(len(level.face), dtype=bool)
                    rising[every] = rise > 0.0
                    bound = np.zeros(len(level.face))
                    bound[every] = bend
                    least = np.full(len(level.face), np.inf)
                    least[every] = np.minimum(room, BAR_FLATNESS * distance)
                    valid = np.arange(corners2.shape[1]) < row_counts[:, None]
                    lo = np.where(valid[..., None], corners2, np.inf).min(axis=1)
                    hi = np.where(valid[..., None], corners2, -np.inf).max(axis=1)
                    with np.errstate(over="ignore", invalid="ignore"):
                        safe = bound[rows] * np.sum((hi - lo) ** 2, axis=1) <= 0.5 * least[rows]
                    check = (np.ones(len(rows), dtype=bool) if box else rising[rows]) & ~safe
                    corners2, row_counts, rows, row_codes, places2, halved, piece_lift = halve_off(
                        world, faces, level, corners2, row_counts, rows, row_codes, places2, camera, height, check)
                    split_any |= halved
                    lift = max(lift, piece_lift)
                for size in np.unique(row_counts):
                    which = row_counts == size
                    block, flags = places2[which, :size], row_codes[which]
                    if not box:
                        with np.errstate(over="ignore", invalid="ignore"):
                            near = np.linalg.norm(block.mean(axis=1) - center, axis=-1) <= window
                        block, flags = block[near], flags[near]
                    if len(block):
                        out_corners.append(block.reshape(-1, 3))
                        out_sizes.append(np.full(len(block), size, dtype=np.int64))
                        out_codes.append(flags)
    if not out_corners:
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.int8), split_any, lift, cover
    return (np.concatenate(out_corners), np.concatenate(out_sizes), np.concatenate(out_codes), split_any, lift,
            cover)


def core_bars(world, faces, level, motifs, center, window, box, camera, outline_within, height, cover_reach):
    """level_bars() by the core: (corners (m, 3), sizes, codes, the lift, whether a bar was cut into pieces, the cover,
    and the rows of the tiles it left for here: none, as it is). Each tile's place and frame times its prototile's
    bars, the bars to cut cut, as there, in Rust and without Python's lock: a plain level is some 15,000 tiles, and
    what numpy made of them between the chart's kernels was a third of a smooth map's floor builds and most of a
    flat one's. None where the core can't: a chart it hasn't (a flat one's of a map with no rule of its: square
    cells)."""
    native = _native.level_bars
    top = world.topology
    chart = top.chart
    if chart.flat_cells:
        handle = faces.core(top) if hasattr(faces, "core") else None
        ask = lambda call: call()
    else:
        handle = chart.core()
        ask = lambda call: chart._core_ask(handle, call)
    if handle is None:
        return None
    rule = level.rule
    rows = np.arange(len(level.face))
    face = np.ascontiguousarray(level.face, dtype=np.int64)
    place, ur, vr = level.face_params(world, faces, rows)
    floats = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    sides = tuple(floats(a) for a in level.face_sides(faces, rows)) if faces.clip else None
    outlined, cores = motifs
    present = sorted({(int(k), bool(m)) for k, m in zip(level.kind.tolist(), level.mirror.tolist())})

    def bars(motif):
        out = []
        for kind, mirror in present:
            polygons, counts, codes, flat, _middles, _by_size = motif_bars(motif, kind, mirror)
            out.append((kind, mirror, floats(polygons), np.ascontiguousarray(counts, dtype=np.int64),
                        np.ascontiguousarray(codes, dtype=np.int8), int(polygons.shape[1]),
                        float(bar_span(motif, kind, mirror)), np.ascontiguousarray(outermost(flat), dtype=np.int64)))
        return out

    arguments = (handle, face, np.ascontiguousarray(level.kind, dtype=np.int64),
                 np.ascontiguousarray(level.rot, dtype=np.int64), np.ascontiguousarray(level.mirror, dtype=np.uint8),
                 floats(level.rel), floats(place), floats(ur), floats(vr), floats(faces.ev_x[face]),
                 floats(faces.ev_y[face]), floats(faces.sigma[face]), floats(faces.sigma_hi[face]),
                 floats(chart.bend_norms()[face]), sides,
                 [int(k) for k in rule.kinds], floats(rule.orient), floats(rule.middles), floats(rule.radii),
                 float(level.scale), float(rule.shrink_float(level.d)), 1 / world.N, bars(outlined),
                 None if cores is outlined else bars(cores), tuple(float(c) for c in center), float(window),
                 None if camera is None else tuple(float(c) for c in camera), float(outline_within), float(height),
                 (BAR_FLATNESS, surface.PUSH_SHARE, PUSH_STEP, surface.PUSH_LEAST_HEIGHT,
                  math.sin(surface.PUSH_LEAST_ANGLE), SPLIT_AHEAD))
    reach = None if cover_reach is None else float(cover_reach)
    try:
        corners, sizes, codes, lift, split, cover, left = ask(lambda: native(*arguments, bool(box), reach))
    except (ValueError, OverflowError):
        # (a chart's corner the core leaves to this side, a number past a float: all of it here)
        return None
    return (np.frombuffer(corners, dtype=np.float64).reshape(-1, 3), np.frombuffer(sizes, dtype=np.int64),
            np.frombuffer(codes, dtype=np.int8), lift, split, cover, np.frombuffer(left, dtype=np.int64))


# A bar piece strays from its face by at most this share of its distance from the camera: with the floor's own
# (surface.FLOOR_FLATNESS) well inside the push between layers (PUSH_STEP relative, 0.6%)
BAR_FLATNESS = 2e-3


_outermost = {}


def outermost(flat):
    """A prototile's outermost bar corners (indices into flat, (n, 2)): the furthest out in eight directions"""
    flat = np.asarray(flat, dtype=float)
    key = (flat.shape, flat.tobytes())
    found = _outermost.get(key)
    if found is None:
        angles = np.arange(8) * (np.pi / 4.0)
        found = _outermost[key] = (np.unique(np.argmax(flat @ np.stack([np.cos(angles), np.sin(angles)]), axis=0))
                                   if len(flat) else np.zeros(0, np.int64))
    return found
# A level whose bars were cut into pieces is built again once the drone's height is this share of what it was: its
# pieces were cut for that distance, and nearer, their sag grew past the push between layers, so a coarse bar poked
# up through finer levels until its next build (harness dive on the icosphere: 4.5% of pixels at once)
SPLIT_FOLLOW = 0.7
# How much of a floor build's wait a level's rebuilds are led by in a dive (the core's settle::Tunables::dive_lead): a
# level is due again, and built, by the drone's height when the build lands. Its bars get their outlines once the drone
# is near enough to see them, and are cut finer as it comes lower; asked for only once the drone was that low, each
# build landed a wait late for as long as a dive went on, a level's outlines coming in all at once (the Godot host's
# smooth knot at three heights a second: 17 to 29 such changes of 1 to 2% of the picture in 20 s, 12 to 16 led)
DIVE_LEAD = 1.0
# ... and its bars are cut for a drone this much lower than it is: diving, a level cut for the drone's height was due
# again at every 30% of it, most of a dive's builds (532 of 790 on the Penrose sphere), and cut for half
# of it, each holds three times as far down
SPLIT_AHEAD = 0.5
# inside_bar() looks at the tiles within this many level units of the point (for Penrose halves, whose furthest corner
# is PENROSE_RADIUS from their middle; a rule with bigger tiles, as many times as far)
INSIDE_REACH = 2.5
PENROSE_RADIUS = float(substitution.prototile_reach(penrose)[1].max())
# The finest levels fade in in this many steps: each step writes every corner's color again and has Blender send the
# mesh to the GPU again, and with substitution.fade()'s 32, three or four levels fading in at once in a dive came to
# 70 a second, more than one a tick
FADE_STEPS = 8
# A level's fade step changes only once its fade is this share of a step past the step's edge (settle())
FADE_HOLD = 0.25
# A tick writes at most this many faces of finished builds and recolored levels, and one mesh however big: writing a
# level's mesh is half a millisecond here, and then Blender's turn, which evaluates it and sends it to the GPU before
# the next picture (a few ms for a level of 10,000 faces). A dive writes some 30 a second (builds and fade steps), and
# the frames two of them fell on were the ones dropped. The rest wait a tick or two. 20,000: builds a fixed size at any
# speed (settle()) are some 6,000 faces, so 2,000 wrote one a tick, and in a fast glide up to 31 finished builds waited
# to be written, drawn 0.4 to 1 s after they were asked for; 20,000 drew none of them short by more than 2.3 windows
# (5.6 before) at the same frame rates, gliding and cruising.
WRITE_FACES = 20000
# A tick builds levels for at most this long (s); a level already drawn whose rebuild comes due after that waits for
# a later tick (it was due with slack to spare: BUILD_SLACK, half its outlines' reach). Several levels coming due in
# one tick took it to 150-270 ms on bent maps.
BUILD_BUDGET = 0.012
# A bar cut to its face with less area than this (level units: its tile's edge is 1) is a sliver along a face's side
SLIVER = 1e-9


def polygon_areas(corners, counts):
    """Each polygon's area, its corners (r, k, 2) the first counts of each row, counterclockwise"""
    k = corners.shape[1]
    index = np.arange(k)[None, :]
    following = np.where(index + 1 < counts[:, None], index + 1, 0)
    x, y = corners[..., 0], corners[..., 1]
    xn, yn = np.take_along_axis(x, following, axis=1), np.take_along_axis(y, following, axis=1)
    return 0.5 * np.where(index < counts[:, None], x * yn - xn * y, 0.0).sum(axis=1)


def box_cut(level, world, faces, rows, ideal, counts, center, window):
    """Polygons of level units (tiles rows) cut to the box of half side window round center (map units): (their
    corners in level units, counts, which rows are left). Those wholly in the box stay as they are; those across its
    sides are cut in map units with their level units carried along (a cut corner is the same mix of the corners in
    both, so it's mapped back onto the face)."""
    places = level.map_points(world, faces, rows, ideal) - center                   # (r, k, 3)
    valid = np.arange(ideal.shape[1]) < counts[:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        lo = np.where(valid[..., None], places, np.inf).min(axis=1)
        hi = np.where(valid[..., None], places, -np.inf).max(axis=1)
        # (a bar far wider than the box is cut down to it by halves: cut_down(), as the core's bars::cut_down)
        wide = (hi - lo).max(axis=1) > BOX_WIDE * window
        near = np.all((hi >= -window) & (lo <= window), axis=1) & ~wide
        inside = near & np.all((lo >= -window) & (hi <= window), axis=1)
    across = np.flatnonzero(near & ~inside)
    whole = np.flatnonzero(inside)
    cut = []                                                                        # (row, its corners (c, 2))
    if len(across):
        mixed = np.concatenate([places[across], ideal[across]], axis=2)             # (a, k, 5)
        cut_counts = counts[across]
        mixed, cut_counts = box_clip(mixed, cut_counts, window)
        cut += [(int(row), mixed[i, :count, 3:]) for i, (row, count) in enumerate(zip(across, cut_counts))
                if count >= 3]
    for row in np.flatnonzero(wide):
        count = int(counts[row])
        left = cut_down(level, world, faces, rows[row], places[row, :count], ideal[row, :count], center, window)
        if left is not None:
            cut.append((int(row), left))
    if not cut:
        return ideal[whole], counts[whole], whole
    # (those cut, in their rows' order: as the core's)
    cut.sort(key=lambda found: found[0])
    width = max([ideal.shape[1]] + [len(corners) for _row, corners in cut])
    out = np.zeros((len(whole) + len(cut), width, 2))
    out[:len(whole), :ideal.shape[1]] = ideal[whole]
    for i, (_row, corners) in enumerate(cut):
        out[len(whole) + i, :len(corners)] = corners
    return (out, np.concatenate([counts[whole], np.array([len(corners) for _row, corners in cut], dtype=counts.dtype)]),
            np.concatenate([whole, np.array([row for row, _corners in cut], dtype=whole.dtype)]))


# A bar this many times the box's half side wide or more is cut down to it by halves (cut_down()): one narrower is cut
# to the box as the flat polygon through its corners
BOX_WIDE = 4.0


def box_clip(mixed, counts, window):
    """Polygons (a, k, 5: map units from the box's middle, then level units) cut to the box of half side window"""
    for axis in range(3):
        for sign in (1.0, -1.0):
            normal = np.zeros((len(mixed), 5))
            normal[:, axis] = sign
            mixed, counts = tiling.clip_half_planes(mixed, counts, normal, np.full(len(mixed), window))
    return mixed, counts


def cut_down(level, world, faces, tile, places, ideal, center, window):
    """A bar far wider than the box (its corners places from the box's middle, map units; ideal in level units; of
    the level's tile `tile`) cut to the box: to a box a quarter of its width first, what's left put back on the
    surface, and again until it's within BOX_WIDE boxes, then to the box itself (its corners in level units), or None
    if nothing of it is in the box. Between its corners the surface bulges away from the flat polygon through them,
    by more than the box is wide where the bar is hundreds of boxes across: cut once, the bar the drone stood in was
    cut away whole (the smooth Penrose monkey's slow dive in Godot, 22 December 2026; the core's bars::cut_down)."""
    mixed = np.concatenate([places, ideal], axis=1)[None]                           # (1, c, 5)
    counts = np.array([len(places)], dtype=np.int64)
    while True:
        own = mixed[0, :counts[0], :3]
        wide = max(0.0, float((own.max(axis=0) - own.min(axis=0)).max()))
        last = not wide > BOX_WIDE * window
        mixed, counts = box_clip(mixed, counts, window if last else wide / BOX_WIDE)
        if not len(counts) or counts[0] < 3:
            return None
        if last:
            return mixed[0, :counts[0], 3:]
        flat = np.nan_to_num(mixed[:, :counts[0], 3:], nan=0.0, posinf=np.inf, neginf=-np.inf)
        mixed = mixed[:, :counts[0]].copy()
        mixed[0, :, :3] = level.map_points(world, faces, np.array([tile]), flat)[0] - center


# A coarse level's bar covers its box if it holds a disk this share of the box's half side (its cut corners are mapped
# back onto the face, a hair off the box's planes)
COVER_SHARE = 0.999
# split_along(): at most this many pieces a polygon in a band, and bands
MAX_PIECES = 64
MAX_BANDS = 8
# ... and none nearer a polygon's ends than this share of its length: what that would take off is rounding alone. (Bars
# start at their tiles' corners, where every band has a cut: a piece 1e-16 of a tile long was drawn there or not by the
# last digit of a hypot, and its normal, no more than rounding, gave the whole level its lift: the core's END.)
CUT_END = 1e-9


def bar_span(motif, kind, mirror):
    """The longest any of a motif's bar polygons is for a kind and mirroring (level units): no piece is cut from a bar
    whose pieces may be longer"""
    spans = motif.__dict__.setdefault("_spans", {})
    found = spans.get((kind, mirror))
    if found is None:
        polygons, counts = (motif.bars_reversed if mirror else motif.bars)[kind]
        found = 0.0
        for polygon, count in zip(polygons, counts):
            c = polygon[:count]
            if count:
                found = max(found, float(np.linalg.norm(c[:, None] - c[None], axis=2).max()))
        spans[(kind, mirror)] = found
    return found


# halve_off(): at most this many rounds of halving, and this many times the pieces it was given, or HALVED_LEAST if
# that's more: a coarse level's bar holding the view is one piece, or two, and four times that left it as far off
# the surface under the drone as it came
HALVINGS = 16
HALVED_MOST = 4
HALVED_LEAST = 64


def halve_off(world, faces, level, ideal, counts, rows, codes, places, camera, height, check):
    """Bar pieces (ideal (r, k, 2) level units, counts, tiles rows, codes, places (r, k, 3) map points: on the surface
    at their corners, flat between) halved across their long way, again and again, while a piece's middle stands off
    the surface toward the camera by more than the layer over it has room for there (surface.push_room()), or strays
    either way by more than BAR_FLATNESS of its distance: the pieces as measured, not as their tile's curvature and
    split_along()'s bands foretold them (a coarse level's tiles are as big as faces, its pieces cut by one point's
    curvature and at most MAX_PIECES a band: on the knot's inner bend, deep down, pieces 10 drone heights off the
    surface were left). Only the pieces check says are measured; each round, only the halves it made. Returns them,
    whether any was
    halved, and the lift: how far below the camera now a camera would see one of them stand off by more than its room
    (the most any piece's rise over its room exceeds, as camera heights: negative, it holds that much lower)."""
    if not check.any():
        return ideal, counts, rows, codes, places, False, -math.inf
    unchecked = np.flatnonzero(~check)
    done = [(ideal[unchecked], counts[unchecked], rows[unchecked], codes[unchecked], places[unchecked])]
    check = np.flatnonzero(check)
    ideal, counts, rows, codes, places = ideal[check], counts[check], rows[check], codes[check], places[check]
    given = len(counts) + len(unchecked)
    halved = False
    lift = -math.inf
    for _ in range(HALVINGS):
        width = ideal.shape[1]
        valid = np.arange(width) < counts[:, None]
        weight = valid / np.maximum(counts, 1)[:, None]
        flat = np.einsum("rk,rkj->rj", weight, np.nan_to_num(places))
        middle = np.einsum("rk,rkj->rj", weight, np.nan_to_num(ideal))
        true = level.map_points(world, faces, rows, middle[:, None, :])[:, 0]
        # The piece's normal (Newell's), toward the camera
        c = np.where(valid[..., None], np.nan_to_num(places) - flat[:, None, :], 0.0)
        nxt = tiling.take_corners(c, (np.arange(width) + 1) % np.maximum(counts, 1)[:, None])
        normal = np.cross(c, nxt).sum(axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        toward = np.einsum("rj,rj->r", normal, camera - true)
        off = flat - true
        up = np.einsum("rj,rj->r", off, normal) * np.where(toward < 0.0, -1.0, 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            # A piece's distance is its nearest point's (its middle's less its reach), not its middle's: a piece wider
            # than it's far (a coarse level's bar holding the view, cut to its box and no further) passes under the
            # drone with its middle half a sight away, where it may be a thousand times as far off the surface. Held to
            # its middle's distance, the Penrose sphere's coarsest level lay up to a hundredth of the drone's height
            # over the surface under the drone when built, or a tenth under it: a slab over the finer levels a loop
            # later, or a bar missing
            reach = np.sqrt(np.einsum("rkj,rkj->rk", c, c).max(axis=1))
            distance = np.maximum(np.linalg.norm(true - camera, axis=1) - reach, height)
            # Cut for the drone come down to height (SPLIT_AHEAD of it), measured for it as it is
            room = surface.push_room(np.abs(toward), distance, height)
            bad = ((up > surface.push_room(np.maximum(np.abs(toward) - height * (1.0 / SPLIT_AHEAD - 1.0), 0.0),
                                           distance, height))
                   | (np.linalg.norm(off, axis=1) > BAR_FLATNESS * distance))
        bad &= counts >= 3
        # At most HALVED_MOST times the pieces it was given (HALVED_LEAST at least), the worst halved first
        pieces = sum(len(part[1]) for part in done) + len(counts)
        most = max(max(HALVED_MOST * given, HALVED_LEAST) - pieces, 0)
        if bad.sum() > most:
            worst = np.flatnonzero(bad)[np.argsort(-(up / room)[bad])[:most]]
            bad = np.zeros_like(bad)
            bad[worst] = True
        keep = np.flatnonzero(~bad)
        if len(keep):
            # The margin each kept piece has, as how far the camera may come down (descent_room())
            lift = max(lift, float(np.max(-descent_room(np.abs(toward[keep]), distance[keep], camera_height(height),
                                                        up[keep]))))
        done.append((ideal[keep], counts[keep], rows[keep], codes[keep], places[keep]))
        if not bad.any():
            ideal = None
            break
        halved = True
        # Across its longest side's direction, at the middle of its reach along it
        sel = np.flatnonzero(bad)
        pts, cnt = ideal[sel], counts[sel]
        following = tiling.take_corners(pts, (np.arange(width) + 1) % np.maximum(cnt, 1)[:, None])
        edge = following - pts
        ok = np.arange(width) < cnt[:, None]
        length = np.where(ok, np.hypot(edge[..., 0], edge[..., 1]), -1.0)
        direction = edge[np.arange(len(sel)), np.argmax(length, axis=1)]
        direction /= np.maximum(np.hypot(direction[:, 0], direction[:, 1]), 1e-300)[:, None]
        along = np.where(ok, np.einsum("rkj,rj->rk", pts, direction), np.nan)
        cut = (np.nanmin(along, axis=1) + np.nanmax(along, axis=1)) / 2.0
        low, low_n = tiling.clip_half_planes(pts, cnt, direction, cut)
        high, high_n = tiling.clip_half_planes(pts, cnt, -direction, -cut)
        new = max(low.shape[1], high.shape[1])
        ideal = np.full((2 * len(sel), new, 2), np.nan)
        ideal[:len(sel), :low.shape[1]] = low
        ideal[len(sel):, :high.shape[1]] = high
        counts = np.concatenate([low_n, high_n])
        rows, codes = np.tile(rows[sel], 2), np.tile(codes[sel], 2)
        good = counts >= 3
        ideal, counts, rows, codes = ideal[good], counts[good], rows[good], codes[good]
        places = level.map_points(world, faces, rows, np.nan_to_num(ideal))
    if ideal is not None:
        # Still off after HALVINGS rounds: kept as they are
        done.append((ideal, counts, rows, codes, places))
    width = max(part[0].shape[1] for part in done)
    total = sum(len(part[1]) for part in done)
    out_ideal = np.full((total, width, 2), np.nan)
    out_places = np.full((total, width, 3), np.nan)
    at = 0
    for part_ideal, part_counts, _rows, _codes, part_places in done:
        out_ideal[at:at + len(part_counts), :part_ideal.shape[1]] = part_ideal
        out_places[at:at + len(part_counts), :part_places.shape[1]] = part_places
        at += len(part_counts)
    return (out_ideal, np.concatenate([part[1] for part in done]), np.concatenate([part[2] for part in done]),
            np.concatenate([part[3] for part in done]), out_places, halved, lift)


def split_along(corners, counts, spacing, seen, step, span=math.inf):
    """Convex polygons (r, k, 2) cut across their long way (their longest side's direction) into pieces spacing long
    (r,) where the camera is nearest (seen (r, 2), its point in their units, taken onto that direction), each band
    further out twice as long: band j reaches 4^j step (r,) from there (the camera's distance has grown fourfold by
    then, and a piece may be twice as long). The cuts are whole multiples of each band's length along the direction,
    so a bar's core and its strips (parallel, the same tile's camera point and lengths) are cut in the same places and
    meet without cracks, but none within CUT_END of a polygon's end: (corners, counts, the row each piece came from).
    Rows whose spacing is infinite (or longer than they are) stay whole: those whose spacing is at least span (no
    polygon is longer) are left out before anything is worked out for them, which is every bar of a level a few loops
    down, where the surface is flat to far under the pieces' allowance (finding that out a polygon at a time was a tenth
    of a deep build)."""
    r, k = corners.shape[:2]
    with np.errstate(invalid="ignore"):
        maybe = np.flatnonzero(np.isfinite(spacing) & (spacing > 0.0) & (spacing < span) & np.isfinite(step))
    if not len(maybe):
        return corners, counts, np.arange(r)
    if len(maybe) < r:
        out, out_counts, parent = split_along(corners[maybe], counts[maybe], spacing[maybe], seen[maybe], step[maybe])
        rest = np.ones(r, dtype=bool)
        rest[maybe] = False
        rest = np.flatnonzero(rest)
        joined = np.zeros((len(rest) + len(out), max(k, out.shape[1]), 2))
        joined[:len(rest), :k] = corners[rest]
        joined[len(rest):, :out.shape[1]] = out
        return joined, np.concatenate([counts[rest], out_counts]), np.concatenate([rest, maybe[parent]])
    order = np.arange(k)
    valid = order < counts[:, None]
    following = tiling.take_corners(corners, (order + 1) % np.maximum(counts, 1)[:, None])
    edge = following - corners
    length = np.where(valid, np.hypot(edge[..., 0], edge[..., 1]), -1.0)
    direction = edge[np.arange(r), np.argmax(length, axis=1)]
    direction /= np.maximum(np.hypot(direction[:, 0], direction[:, 1]), 1e-300)[:, None]
    flip = (direction[:, 0] < 0.0) | ((direction[:, 0] == 0.0) & (direction[:, 1] < 0.0))
    direction[flip] *= -1.0
    along = np.where(valid, np.einsum("rkj,rj->rk", corners, direction), np.nan)
    lo, hi = np.nanmin(along, axis=1), np.nanmax(along, axis=1)
    mid = np.einsum("rj,rj->r", seen, direction)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        split = np.isfinite(spacing) & (spacing > 0.0) & (spacing < hi - lo) & np.isfinite(step)
        spacing = np.where(split, np.maximum(spacing, (hi - lo) / MAX_PIECES), np.inf)
    rows = np.flatnonzero(split)
    if not len(rows):
        return corners, counts, np.arange(r)
    # Each band's cuts: band 0 within step of mid (spacing), band j from 4^(j-1) step to 4^j step out (spacing 2^j)
    cut_rows, cut_at = [], []
    s0, st, m, l0, h0 = spacing[rows], step[rows], mid[rows], lo[rows], hi[rows]
    for j in range(MAX_BANDS):
        s = s0 * 2.0 ** j
        inner = np.where(j == 0, 0.0, st * 4.0 ** (j - 1))
        outer = st * 4.0 ** j if j < MAX_BANDS - 1 else np.full(len(rows), np.inf)
        for sign in (1.0, -1.0):
            a = m + sign * inner if sign > 0 else m - outer
            b = m + outer if sign > 0 else m - inner
            a, b = np.maximum(a, l0), np.minimum(b, h0)
            with np.errstate(over="ignore", invalid="ignore"):
                first = np.ceil(a / s)
                last = np.floor(b / s)
                n = np.where((b > a) & np.isfinite(first) & np.isfinite(last), last - first + 1.0, 0.0)
            n = np.clip(np.nan_to_num(n), 0, MAX_PIECES).astype(np.int64)
            if not n.any():
                continue
            which = np.repeat(np.arange(len(rows)), n)
            index = np.arange(len(which)) - np.repeat(np.cumsum(n) - n, n)
            cut_rows.append(which)
            cut_at.append((first[which] + index) * s[which])
    if not cut_rows:
        return corners, counts, np.arange(r)
    which, at = np.concatenate(cut_rows), np.concatenate(cut_at)
    end = CUT_END * (h0 - l0)
    inside = (at > (l0 + end)[which]) & (at < (h0 - end)[which])
    which, at = which[inside], at[inside]
    if not len(which):
        return corners, counts, np.arange(r)
    order = np.lexsort((at, which))
    which, at = which[order], at[order]
    fresh = np.r_[True, (which[1:] != which[:-1]) | (at[1:] != at[:-1])]
    which, at = which[fresh], at[fresh]
    # Pieces: each row's cuts in order, from -inf to the first, between each two, and the last to +inf
    cuts = np.bincount(which, minlength=len(rows))
    split_rows = rows[cuts > 0]
    pieces = cuts[cuts > 0] + 1
    parent = np.repeat(split_rows, pieces)
    position = np.arange(len(parent)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    starts = np.cumsum(cuts) - cuts                                            # each row's first cut in `at`
    base = np.repeat(starts[cuts > 0], pieces)
    last = np.repeat(pieces, pieces) - 1
    low = np.where(position == 0, -np.inf, at[np.minimum(base + position - 1, len(at) - 1)])
    high = np.where(position == last, np.inf, at[np.minimum(base + position, len(at) - 1)])
    out, out_counts = corners[parent], counts[parent]
    with np.errstate(invalid="ignore", over="ignore"):
        out, out_counts = tiling.clip_half_planes(out, out_counts, -direction[parent], -low)
        out, out_counts = tiling.clip_half_planes(out, out_counts, direction[parent], high)
    good = out_counts >= 3
    out, out_counts, parent = out[good], out_counts[good], parent[good]
    whole = np.setdiff1d(np.arange(r), split_rows)
    width = max(k, out.shape[1])
    joined = np.zeros((len(whole) + len(out), width, 2))
    joined[:len(whole), :k] = corners[whole]
    joined[len(whole):, :out.shape[1]] = out
    return joined, np.concatenate([counts[whole], out_counts]), np.concatenate([whole, parent])


class Drawn(schedule.Window):
    """What a level was built for (its window, schedule.Window: see stale()), how much of its colors it shows, which of
    its faces are outline strips (edges), whether it was built coarse, and if so, whether a bar holds the whole window
    (cover: its code, level_bars(), or None), and whether it came out empty. placed: placed()'s."""

    def __init__(self, world_text, n, center, window, shown, cover=None, edges=None, coarse=False, camera=None,
                 split_height=None, empty=False, sizes=None, holds=None, urgent=None):
        super().__init__(world_text, n, center, window)
        self.shown = shown
        self.cover, self.edges, self.coarse = cover, edges, coarse
        self.empty = empty           # built coarse, with no bar in its box (stale())
        self.split_height = split_height     # the drone's height if bars were cut into pieces for it (map units then)
        self.holds = holds           # the drone's height its pieces stay under the levels over it down to (holds())
        self.urgent = urgent         # the drone's height below which it's as wrong as missing (urgent_below())
        self.camera = camera         # where the camera was, if outlines were drawn for it (map units then), else None
        self.sizes = sizes           # each face's corners, for recoloring
        self.corner_codes = None     # each corner's code, the first time it's recolored


def placed(world, text, record):
    """Where a drawn level's center and camera are in today's map, and how much bigger map units are than when it was
    built: (text, center, camera or None, scale), as plain floats, kept until the world changes (stale() asks for
    every drawn level every tick, some 50 of them)"""
    kept = record.placed
    if kept is None or kept[0] != text:
        offset, scale = surface.transform(world, text, record)
        with np.errstate(over="ignore", invalid="ignore"):
            center = tuple((offset + scale * record.center).tolist())
            camera = None if record.camera is None else tuple((offset + scale * record.camera).tolist())
        kept = record.placed = (text, center, camera, scale)
    return kept


def given_record(world, text, record):
    """A level's record as the core's floor_decide() takes it: placed in today's map (placed(): its middle, the camera
    its outlines were cut for, how much bigger map units are now), its window (its own units), how much of its colors
    it shows, whether it was built coarse, whether a bar holds its whole window, whether it came out empty, the heights
    it's due again below (split, holds, urgent) and how many faces it has"""
    _text, center, camera, scale = placed(world, text, record)
    return (center, camera, float(scale), float(record.window), float(record.shown), bool(record.coarse),
            record.cover is not None, bool(record.empty), record.split_height, record.holds, record.urgent,
            0 if record.sizes is None else len(record.sizes))


def stale(world, text, record, foot, window, camera, outline_within, height, reach_wanted=None):
    """Whether a drawn level needs building again: its window no longer covering or far wider than a build now would
    be (schedule.OVERBUILT times reach_wanted, window by default), its bars cut into pieces for a drone much higher
    (SPLIT_FOLLOW), or its outlines drawn for a camera half their reach away (or none drawn, and the drone now near
    enough for some). foot and camera as tuples: where they'll be once a build asked for now is drawn.

    Not for having been built the other way (plain or coarse): a level's tiles outgrow the sight with all of it still
    drawn, and it's built coarse the next time it's due (every level was built again right at the switch, 31 ms each,
    1.4 a second diving). Nor an empty one for anything but its cover: no bar in a box is none in a
    smaller one (the coarse levels with no bar in sight, some 30 deep down, were each built again every 1.5 s as the
    sight shrank: 12 builds a second of nothing)."""
    _text, center, record_camera, scale = placed(world, text, record)
    if not record.covers(math.dist(center, foot), window, scale):
        return True
    if record.empty:
        return False
    if record.overbuilt(window if reach_wanted is None else reach_wanted, scale):
        return True
    if record.split_height is not None and height < SPLIT_FOLLOW * scale * record.split_height:
        return True
    if record.holds is not None and height < scale * record.holds:
        return True
    if record.urgent is not None and height < scale * record.urgent:
        return True
    if height >= outline_within:
        return False
    if record_camera is None:
        return True
    return not math.dist(record_camera, camera) <= 0.5 * outline_within


def covering(corners, sizes, codes, center, reach):
    """Whether one of the polygons (corners (m, 3) map points, sizes, codes) holds the disk of radius reach round
    center (in its plane): which, as its code, or None. A polygon's normal by Newell's sum (it's flat but may be cut);
    all polygons with as many corners at once."""
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]) if len(sizes) else np.zeros(0, np.int64)
    for size in np.unique(sizes).tolist():
        rows = np.flatnonzero(sizes == size)
        c = corners[starts[rows, None] + np.arange(size)] - center                  # (r, size, 3), from the center
        nxt = np.roll(c, -1, axis=1)
        normal = np.cross(c, nxt).sum(axis=1)
        length = np.linalg.norm(normal, axis=1)
        ok = length > 0.0
        normal = normal / np.maximum(length, 1e-300)[:, None]
        inward = np.cross(normal[:, None, :], nxt - c)
        inward /= np.maximum(np.linalg.norm(inward, axis=2, keepdims=True), 1e-300)
        # The center's distance inside each side's line (the center is at 0)
        inside = np.einsum("rkj,rkj->rk", -c, inward)
        hold = np.flatnonzero(ok & np.all(inside >= reach, axis=1))
        if len(hold):
            return int(codes[rows[hold[0]]])
    return None


def add_push_drivers(obj):
    """Scale obj about the drone camera by 1 + its "sub_push" (finer levels on top): its location (1 + p) b - p
    (camera - map), b its unpushed place ("sub_bx", "sub_by", "sub_bz", in the map's axes: its empty is neither turned
    nor scaled), and its scale (1 + p) times its unpushed one ("sub_bs"). Made once, by the add-on."""
    if obj.animation_data is not None and obj.animation_data.drivers:
        return
    import sys
    import bpy
    # The flight's camera if one is flying (flight.py's), else the rig's (a build script's first settle)
    flight = sys.modules.get(__package__ + ".flight")
    camera = getattr(flight, "drone_camera", None) or bpy.data.objects.get("Drone_Camera")
    empty = obj.parent
    # Where it stands now: a new map's floor is placed before it's first pushed, and isn't placed again until the map's
    # origin moves
    for key, value in zip(("sub_push", "sub_bx", "sub_by", "sub_bz", "sub_bs"), (0.0, *obj.location, obj.scale[0])):
        if key not in obj:
            obj[key] = float(value)

    def prop(driver, name, key):
        variable = driver.variables.new()
        variable.name = name
        variable.type = 'SINGLE_PROP'
        variable.targets[0].id = obj
        variable.targets[0].data_path = f'["{key}"]'

    for index, axis in enumerate("xyz"):
        driver = obj.driver_add("location", index).driver
        driver.type = 'SCRIPTED'
        prop(driver, "p", "sub_push")
        prop(driver, "b", f"sub_b{axis}")
        for name, target in ((axis, camera), ("o" + axis, empty)):
            variable = driver.variables.new()
            variable.name = name
            variable.type = 'TRANSFORMS'
            variable.targets[0].id = target
            variable.targets[0].transform_type = 'LOC_' + axis.upper()
            variable.targets[0].transform_space = 'WORLD_SPACE'
        driver.expression = f"(1 + p) * b - p * min(1e9, max(-1e9, {axis} - o{axis}))"
        scale = obj.driver_add("scale", index).driver
        scale.type = 'SCRIPTED'
        prop(scale, "p", "sub_push")
        prop(scale, "s", "sub_bs")
        scale.expression = "(1 + p) * s"


def place_pushed(obj, location, scale):
    """Put a pushed object's unpushed place and scale (its drivers do the rest)"""
    changed = False
    for key, value in zip(("sub_bx", "sub_by", "sub_bz", "sub_bs"), (*location, scale)):
        if obj.get(key) != float(value):
            obj[key] = float(value)
            changed = True
    if changed:
        obj["camera_push_scale"] = float(scale)
        obj.update_tag(refresh={'OBJECT'})


def level_object(obj, st, d):
    """A level object for level d: one of the map's free ones, or a new one (parts.map_child())"""
    used = {o.name for o, _r in st.drawn.values() if o is not None}
    for child in obj.children:
        if child.get(LEVEL_KEY) == obj.name and child.name not in used:
            return child
    from . import parts
    level_obj = parts.map_child(obj, f"{obj.name}.substitution", LEVEL_KEY)
    level_obj[POOL] = True
    level_obj.data.materials.append(parts.parts_material())
    parts.no_shadow(level_obj)
    add_push_drivers(level_obj)
    return level_obj


# A map's color settings are taken as read for this long (s): a level's colors are asked for each time it's written or
# faded a step, some fifty times a second, and reading the settings each time (Blender's properties, the palette's
# colors one by one) was more than the rest of it; a color changed in the panel shows this much later at most
COLORS_READ = 0.5
_colors = {}         # map's name -> (when read, floor color, outline color, outline share, palette, paints)


def colors_of(obj):
    """The map's color settings as last read (COLORS_READ): (floor color, outline color, outline share, palette (n, 4),
    paints: [each paint's colors, or None for the palette's], one a motif paint)"""
    now = time.perf_counter()
    found = _colors.get(obj.name)
    if found is None or now - found[0] > COLORS_READ:
        floor_color = np.array(list(surface.setting(obj, "floor_color")), dtype=float)
        outline = setting(obj, "outline_color")
        outline = np.array(list(outline), dtype=float) if outline is not None else floor_color
        palette = np.array([list(c) for c in setting(obj, "palette")], dtype=float)
        paints = setting(obj, "paints")
        by_paint = None
        if paints:
            by_paint = [None if paints.get(name) is None else np.array([list(c) for c in paints.get(name)], dtype=float)
                        for name in motif_of(obj).paint_names]
        found = _colors[obj.name] = (now, floor_color, outline, 2.0 * float(setting(obj, "outline")), palette,
                                     by_paint)
    return found[1:]


def level_color(obj, d, shown):
    floor_color, _outline, _share, palette, _paints = colors_of(obj)
    return floor_color + (palette[d % len(palette)] - floor_color) * shown


def outline_color(obj):
    return colors_of(obj)[1]


def face_colors(obj, d, shown, codes):
    """Each face's linear RGBA by its code (level_bars()): its paint's color (the level's), the outline color, or
    their mean as a bar shows them (each strip outline of the width), all faded in alike"""
    floor_color, outline, share, _palette, _paints = colors_of(obj)
    edge = floor_color + (outline - floor_color) * shown
    table = []
    for color in paint_colors(obj, d, shown):
        table += [color, edge, color + (edge - color) * share]
    return np.array(table)[np.asarray(codes, dtype=np.int64)]


def paint_colors(obj, d, shown):
    """Level d's color for each of the map's motif's paints (the "paints" setting by name, the palette's otherwise),
    faded in by shown"""
    floor_color, _outline, _share, palette, paints = colors_of(obj)
    if not paints:
        return [level_color(obj, d, shown)]
    return [level_color(obj, d, shown) if colors is None else floor_color + (colors[d % len(colors)] - floor_color) * shown
            for colors in paints]


def giant_tint(obj, world, faces, below, st, top, foot, sight):
    """The color of the finest giant level (coarser than top) whose bar the drone is in, None if none: walked down
    from top until one is, each level's answer kept (st.giant: d -> (color, a Drawn whose window is its clearance)) for
    as long as the sight round the drone stays clear of that level's bars' edges. Deep only (giant levels are only
    ever deep).

    The walk's answer is kept whole too (st.giant_walk: top, the color, the level it's from, a Drawn round the foot for
    as far as every answer it went by holds, and those levels, Walked), so a tick asks once however deep the map is:
    with the drone over no bar at all, the walk goes by every giant level there is, 1.4 more of them every loop down,
    and every tick took longer than the last. When that lapses (or after a loop), the levels it went by whose answers
    still hold are answered from Walked's arrays, all at once, and only the rest asked one by one: over no bar on the
    endless Penrose plane, some 970 levels asked one at a time took 8 ms."""
    if world.n < FLOAT_N or top <= 0:
        return None
    text = world.text()
    if st.giant is None:
        st.giant = {}
    walk = st.giant_walk
    stop = 0
    if walk is not None and covers(world, text, walk[3], foot, sight):
        if walk[0] == top:
            return walk[1]
        # Deeper: only the levels new to the giant ones are asked (a finer one's bar wins), the rest answered as before
        if walk[0] < top:
            stop = walk[0]
    kept = None if walk is None else walk[4]
    # (A walk cut short leaves none: the answers it went by may be new)
    st.giant_walk = None
    hold = None
    if kept is not None and not stop:
        hold, lefts = kept.holding(world, text, foot, sight)
        loose = np.flatnonzero(~hold)
    walked = Walked(text)
    centers = [None]
    room = math.inf
    color, source, found_last = None, None, False
    d = top - 1
    while d >= stop:
        i = -1 if hold is None else kept.first - d
        if 0 <= i < len(hold) and hold[i]:
            # Down to the next level whose answer may not hold, all at once
            k = np.searchsorted(loose, i)
            j = int(loose[k]) if k < len(loose) else len(hold)
            room = min(room, float(lefts[i:j].min()))
            walked.take(kept, i, j)
            d -= j - i
            continue
        found, left = giant_answer(obj, world, faces, below, st, d, foot, sight, centers)
        room = min(room, left)
        walked.add(world, st.giant[d][1])
        if found is not None:
            color, source, found_last = found, d, True
            break
        d -= 1
    else:
        if stop:
            # No bar among the new ones: the kept walk's answer, for as far as that still holds
            offset, scale = surface.transform(world, text, walk[3])
            with np.errstate(over="ignore", invalid="ignore"):
                left = scale * walk[3].window - float(np.linalg.norm(offset + scale * walk[3].center - foot)) - sight
            room = min(room, left if math.isfinite(left) else 0.0)
            color, source = walk[1], walk[2]
            if kept is not None and kept.first == stop - 1:
                walked.take(kept.placed(world, text), 0, len(kept.answers))
                found_last = kept.found_last
    if not math.isfinite(room):
        room = 0.0
    st.giant_walk = (top, color, source, Drawn(text, world.n, foot.copy(), sight + max(room, 0.0), 1.0),
                     walked.done(top - 1, found_last))
    return color


class Walked:
    """The giant levels a giant_tint() walk went by, finest (first) down one by one: their answers' Drawns (where each
    was worked out, in its own world), and as arrays their centers and windows there and their places and reaches in
    one world's map (text), as placed_at() works them out, and whether the last is the level the walk's color is
    from. Made by add() and take(), then done()."""

    def __init__(self, text):
        self.text = text
        self.answers = []
        self._rows, self._pieces = [], []

    def add(self, world, answer):
        """One more level, from its answer's Drawn"""
        place, reach = placed_at(world, self.text, answer)
        self.answers.append(answer)
        self._rows.append((answer.center, answer.window, place, reach))

    def take(self, other, i, j):
        """Another walk's levels i up to j, placed in this one's world (other.placed())"""
        self._flush()
        self.answers.extend(other.answers[i:j])
        self._pieces.append((other.centers[i:j], other.windows[i:j], other.places[i:j], other.reaches[i:j]))

    def _flush(self):
        if self._rows:
            centers, windows, places, reaches = zip(*self._rows)
            self._pieces.append((np.array(centers, dtype=float).reshape(-1, 3), np.array(windows, dtype=float),
                                 np.array(places, dtype=float).reshape(-1, 3), np.array(reaches, dtype=float)))
            self._rows = []

    def done(self, first, found_last):
        """The walk went from level first down; found_last: its last level is the one its color is from"""
        self._flush()
        self.centers, self.windows, self.places, self.reaches = (np.concatenate(parts) for parts in zip(*self._pieces))
        self.first, self.found_last = first, found_last
        del self._rows, self._pieces
        return self

    def placed(self, world, text):
        """Itself with its levels placed in this world's map: as placed_at() places each, one world's levels at a
        time (the same numbers, the same arithmetic)"""
        if self.text != text:
            places, reaches = np.empty((len(self.answers), 3)), np.empty(len(self.answers))
            made = {}
            for i, answer in enumerate(self.answers):
                made.setdefault(answer.world_text, []).append(i)
            with np.errstate(over="ignore", invalid="ignore"):
                for rows in made.values():
                    offset, scale = surface.transform(world, text, self.answers[rows[0]])
                    rows = np.asarray(rows)
                    places[rows] = offset + scale * self.centers[rows]
                    reaches[rows] = scale * self.windows[rows]
            self.text, self.places, self.reaches = text, places, reaches
        return self

    def holding(self, world, text, foot, sight):
        """For each level: whether its answer would hold, with no bar, for a walk from foot (the sight round foot clear
        of its edges as covers() finds, with room to spare for the different rounding of math.dist()), and how far it
        reaches past the sight (giant_answer()'s: the same arithmetic, so the same numbers)"""
        self.placed(world, text)
        with np.errstate(over="ignore", invalid="ignore"):
            gap = self.places - np.asarray(foot, dtype=float)
            far = np.sqrt(gap[:, 0] * gap[:, 0] + gap[:, 1] * gap[:, 1] + gap[:, 2] * gap[:, 2])
            left = self.reaches - far - sight
            hold = np.isfinite(far) & (far * (1.0 + 1e-12) + 1e-150 + sight <= self.reaches)
        if self.found_last:
            hold[-1] = False
        return hold, np.where(np.isfinite(left), left, 0.0)


def giant_answer(obj, world, faces, below, st, d, foot, sight, centers):
    """A giant level d's answer for the point below (foot): (the color of its bar the point is in, or None; how much
    further than the sight the nearest of its bars' edges is, map units), kept (st.giant: d -> (color, a Drawn whose
    window is its clearance)) for as long as the sight round the drone stays clear of them. centers: [Centers or None],
    made the first time a substitution level needs it."""
    text = world.text()
    if st.giant is None:
        st.giant = {}
    answer = st.giant.get(d)
    if answer is None or not covers(world, text, answer[1], foot, sight):
        if periodic(faces):
            found, clearance = inside_cell(obj, world, faces, below, d)
        else:
            if centers[0] is None:
                centers[0] = Centers(world, faces, below, foot, sight)
            level = st.levels.get(d)
            if level is not None and level.world_text != text:
                # Kept loops ago: its scale and window in that world's map units, the clearance came out thousands of
                # times too small or too big (the endless Penrose plane's tint kept for a bar long left)
                with st.lock:
                    level = st.levels[d] = rebased(world, faces, level)
            found, clearance = inside_bar(obj, world, faces, below, level, centers[0], d)
        answer = st.giant[d] = (found, Drawn(text, world.n, foot.copy(), clearance, 1.0))
    # How far its window still reaches past the sight: from its place as plain floats (placed_at()), the distance as
    # numpy's norm sums it (the squares left to right)
    place, reach = placed_at(world, text, answer[1])
    gap = [place[k] - float(foot[k]) for k in range(3)]
    left = reach - math.sqrt(gap[0] * gap[0] + gap[1] * gap[1] + gap[2] * gap[2]) - sight
    return answer[0], (left if math.isfinite(left) else 0.0)


def inside_bar(obj, world, faces, below, level, centers, d):
    """Whether the point below is in one of a giant level's bars (in its face's ideal coordinates, exact from the
    anchor however deep), as (its color or None, how far it is from any of its level's bars' edges, map units at least).
    The level is in this world (rebased())."""
    f = below.face
    if level is None or f not in centers.ideal or not len(level.face):
        return None, 0.0
    per = level.scale * max(float(faces.sigma[f]), 1e-300)
    # How far the point is from its face's sides: past them, other faces' bars aren't looked at
    u, v = (float(x) for x in centers.uv[f])
    inside = min(u, v, 1.0 - u - v) if world.topology.sides[f] == 3 else min(u, 1.0 - u, v, 1.0 - v)
    try:
        side = inside * world.rho * math.ldexp(float(world.topology.sigma_lo[f]), world.n)
    except OverflowError:
        side = math.inf                     # deep down (an endless plane's), the face's sides are past any sight
    clearance = min(side, level.window)
    if f not in level.roots:
        return None, clearance
    # The point in the level's own units from its face's root, exactly, then as floats
    rule = level.rule
    (xa, xb), (ya, yb) = RING.exact_xy(level.roots[f][0])
    cx, cy = centers.ideal[f]
    grow = rule.q_grow(d)
    dx = q_sub(q_mul(cx, grow), (xa, xb))
    dy = q_sub(q_mul(cy, grow), (ya, yb))
    here = np.array([float_sqrt(dx[0], dx[1], 5), float_sqrt(dy[0], dy[1], 5) * RING.stretch])
    found, clearance = bar_at(level, rule, motif_of(obj), f, here, per, clearance)
    if found is None:
        return None, clearance
    return (outline_color(obj) if found else level_color(obj, d, 1.0)), clearance


def bar_at(level, rule, motif, f, here, per, clearance):
    """The bar of level's tiles on face f that a point (here: level units from the face's root) is in, as the core
    finds it (bar_at(), Rust: inside.rs: the tiles round the point, the point's signed distance inside each side of
    their bars): (whether it's an outline strip, or None if it's in none; the clearance, the least of clearance and
    how far the point is from any of their bars' edges, times per: map units a level unit). From the level's tiles
    kept in the core (level_tiles(): an ask looks only at those round the point)."""
    return _native.bar_at_tiles(level_tiles(level, rule), int(f), (float(here[0]), float(here[1])), float(per), float(clearance),
                                [int(kind) for kind in rule.kinds], bars_by_kind(motif, rule))


def level_tiles(level, rule):
    """A level's tiles kept in the core with their middles in a grid by face (LevelTiles, Rust: inside.rs's Index), made
    once a level and kept on it while its tiles are the same (rebased() shares it; a pickled level leaves it behind,
    Level.__getstate__()). Handed over whole for each ask, a giant level's tens of thousands of tiles were a third of a
    millisecond an ask, and a walk down the giant levels after a loop asks some twenty (giant_tint())."""
    kept = level.__dict__.get("_core_tiles")
    if kept is None or kept[0] is not level.face:
        whole = lambda a: np.ascontiguousarray(a, dtype=np.int64)
        floats = lambda a: np.ascontiguousarray(a, dtype=np.float64).ravel()
        tiles = _native.LevelTiles(whole(level.face), floats(level.rel), whole(level.rot), whole(level.mirror),
                                   whole(level.kind), floats(rule.orient), floats(rule.middles), floats(rule.radii),
                                   INSIDE_REACH * float(rule.radii.max()) / PENROSE_RADIUS)
        kept = level._core_tiles = (level.face, tiles)
    return kept[1]


def bars_by_kind(motif, rule):
    """A motif's bars per kind of the rule as the core's bar_at() takes them, made once and kept on it"""
    kept = motif.__dict__.get("_core_bars")
    if kept is None or kept[0] != list(rule.kinds):
        whole = lambda a: np.ascontiguousarray(a, dtype=np.int64)
        floats = lambda a: np.ascontiguousarray(a, dtype=np.float64).ravel()
        bars = []
        for kind in rule.kinds:
            polygons, counts = motif.bars[kind]
            bars.append((int(kind), floats(polygons), floats(motif.bars_reversed[kind][0]), int(polygons.shape[1]),
                         whole(counts), whole(motif.edges[kind])))
        kept = motif._core_bars = (list(rule.kinds), bars)
    return kept[1]


def inside_cell(obj, world, faces, below, d):
    """inside_bar() for a square map's cells (surface_cells.inside()): the color of the piece of level d the point below
    is in, or None, and its clearance"""
    from . import surface_cells
    found, clearance = surface_cells.inside(world, faces, below, d, motif_of(obj))
    if found is None:
        return None, clearance
    strip, paint = found
    return (outline_color(obj) if strip else paint_colors(obj, d, 1.0)[paint]), clearance


def clear_point(obj, x, y, kind=0):
    """Whether the point (x, y) of a cell map's cell of kind (its own units: surface_cells' SQUARE, or a triangle
    face's UP half) is clear of the motif's pieces (surface.retop(): a made-up level puts none under the drone)"""
    polygons, counts = motif_of(obj).bars[kind]
    here = np.array([x, y])
    for size in np.unique(counts).tolist():
        c = polygons[np.flatnonzero(counts == size), :size] - here
        e = np.roll(c, -1, axis=1) - c
        inside = (e[..., 0] * -c[..., 1] - e[..., 1] * -c[..., 0]).min(axis=1)
        if (inside >= 0.0).any():
            return False
    return True


def tint_floor(obj, st, color):
    """The floor all one color (a giant level's bar the drone is in), or its own colors again (None)"""
    floor = surface.floor_object(obj)
    built = surface._floors.get(obj.name)
    if built is None:
        return
    key = None if color is None else tuple(np.round(color, 6))
    if key == st.tint and st.tinted_floor is built:
        return
    attribute = floor.data.color_attributes.get("Col")
    if attribute is None or not len(attribute.data):
        return
    if color is None:
        if st.tint is None or st.tinted_floor is not built:
            st.tint, st.tinted_floor = None, built
            return
        colors = built.own_colors
    else:
        if st.tinted_floor is not built or st.tint is None:
            own = np.empty(len(attribute.data) * 4, dtype=np.float32)
            attribute.data.foreach_get("color", own)
            built.own_colors = own
        colors = np.tile(np.asarray(color, dtype=np.float32), len(attribute.data))
    attribute.data.foreach_set("color", colors)
    floor.data.update()
    st.tint, st.tinted_floor = key, built


def settle(obj, camera_world, start=True):
    """At the end of a tick (start False; a flight's start or a map just made: start): the levels to draw where the
    camera ended up, built where they need to be, placed and
    pushed (finer on top, the floor under them all). Nothing fades out: from the finest (bars min_bar_px wide under the
    drone, fading in from there) every level is drawn, the plain ones within radius of their tiles, the coarse ones
    out to the sight, up to the first whose bar holds the whole view; past the giant ones' threshold, the floor takes
    the color of the bar the drone is in, if any. With builds on the worker thread, each is asked for and built ahead of
    the drone's flight by the time builds take (BUILD_SLACK). The tick's map and drone and its levels (FloorTick.of()),
    then what it does with them (FloorTick.act())."""
    tick = FloorTick.of(obj, camera_world, start)
    if tick is not None:
        tick.act()


class FloorTick:
    """One tick of a map's floor (settle()): where the drone and its map are, which levels are drawn and how (finest,
    plain, drawable), and each level's build: its plan, how much of its colors it shows, whether it's due, what a build
    of it is worth now. Made by of(), which also takes in the worker threads' finished builds and cuts the kept levels
    (Penrose's) round where the drone will be; act() does the rest."""

    @classmethod
    def of(cls, obj, camera_world, start=True):
        """The tick, or None with no view at all (a clip end of 0)"""
        world = surface.world_of(obj)
        camera = surface.map_point(obj, camera_world)
        below = surface.below_of(obj, world, camera)
        unit = float(np.linalg.norm(surface.world_vector(obj, (1.0, 0.0, 0.0))))
        clip_end = surface.drone_clip_end() / unit
        if clip_end <= 0.0:
            return None
        tick = cls()
        tick._take(obj, world, camera, below, clip_end, start)
        return tick

    def _take(self, obj, world, camera, below, clip_end, start):
        top = world.topology
        self.freed = False           # a level let go this tick (finish() then empties its object)
        self.obj, self.world, self.camera, self.below = obj, world, camera, below
        self.faces = faces = faces_of(obj, top)
        self.st = st = state_of(obj, top)
        self.text = text = world.text()
        self.height = height = max(abs(below.height) * world.rho, 1e-300)
        self.foot = foot = world.rho * below.foot
        self.sight = sight = float(surface.setting(obj, "window")) * clip_end
        self.motifs = motifs_of(obj)
        # Only the fade in: older maps hold an [in, in, out, out] band, and nothing fades out now
        self.settings = settings = {"fade": list(setting(obj, "fade") or [])[:2]}
        focal = float(setting(obj, "focal"))
        bar = 2.0 * float(setting(obj, "half_width"))
        self.radius = radius = float(setting(obj, "radius"))
        self.min_bar_px = float(setting(obj, "min_bar_px"))
        rule = faces.rule
        # Levels are measured from level r: 0, or deep down, where level 0's tiles are near a float's range (an endless
        # plane is a thousand levels deep from the start), the coarsest whose tiles are about e^LOG_ROOM
        r, shrink = 0, rule.shrink_float
        tile0 = surface_tile(world, faces, below, 0)           # level r's tile edge where the drone is, map units
        if not tile0 < BIG_TILE:
            r = max(0, math.ceil((rule.log_shrink(0, world.n) - LOG_ROOM) / rule.log_loop))
            shrink = lambda d: rule.shrink_float(d - r)
            tile0 = surface_tile(world, faces, below, r)
        self.r, self.shrink, self.tile0 = r, shrink, tile0
        self.px0 = px0 = focal * bar * tile0 / height          # level r's bars' width under the drone, px
        strip = float(setting(obj, "outline")) * bar
        self.outline_within = functools.lru_cache(None)(lambda d: focal * strip * tile0 * shrink(d) / OUTLINE_PX)
        log_level = lambda x: math.log(max(x, 1e-300)) / rule.log_loop
        # Level d's bars are px0 LAMBDA^(r - d) wide and its tiles tile0 LAMBDA^(r - d): the finest drawn has bars
        # min_bar_px wide; plain while radius of its tiles fit in the sight; giant past GIANT
        self.finest = finest = max(0, r + math.ceil(log_level(px0 / self.min_bar_px)))
        self.plain = plain = min(finest, max(0, r + math.ceil(log_level(radius * tile0 / sight))))
        drawable = min(plain, max(0, r + math.ceil(log_level(tile0 / (GIANT * sight)))))
        self.drawn_window = functools.lru_cache(None)(lambda d: min(sight, radius * tile0 * shrink(d)))
        # With nothing drawn yet at a start (a flight's, a map just made), everything is built before the first
        # picture. Not in flight: there nothing drawn is a fast climb outrunning its builds (the coarse levels coming
        # into sight not built yet, the finer ones gone too fine), and every level built here at once froze the flight
        # 1-2 s (the Tile Selected Object button's Suzanne, gliding and climbing back)
        self.first = not st.drawn and start
        # Where the drone will be when a build asked for now is drawn (soon), and each level's build (plan()): its
        # middle, how far it reaches, and how far ahead of the drone it is
        self.now = time.perf_counter()
        self.velocity = velocity = st.motion.velocity(world, text, foot, height, self.now, surface.transform)
        wait = st.motion.wait("floor") if background.enabled and not self.first else 0.0
        self.speed = float(np.linalg.norm(velocity))
        self.flown = st.motion.travel(wait)                    # how far the drone flies in the wait, in s of velocity
        ahead = velocity * self.flown
        self.foot_soon = foot_soon = tuple((foot + ahead).tolist())
        self.camera_soon = tuple((np.asarray(camera, dtype=float) + ahead).tolist())
        # Climbing, the sight CLIMB_AHEAD s on, which a coarse level is built out to (CLIMB_AHEAD)
        self.sight_ahead = sight * math.exp(min(max(st.motion.descent, 0.0) * CLIMB_AHEAD, 30.0))
        self.plan = functools.lru_cache(None)(self._plan)
        # What the worker threads have finished, and the giant levels, read here (giant_tint()), kept round where the
        # drone will be; the levels drawn are cut by their builds (tiles())
        collect(obj, st)
        reach = lambda d: self.plan(d)[1] + self.plan(d)[2]
        if drawable > 0 and not periodic(faces):
            kept_levels(world, faces, below, st, drawable - 1, np.asarray(foot_soon), reach, lowest=drawable - 1)
        # A giant level one of whose bars' edges is within sight is drawn as a coarse level, not left to the tint:
        # tinted, it showed all or nothing (the whole floor its color with the drone in its bar, nothing with the drone
        # beside it), and changed in one frame as the drone shrank it past the threshold, half the view a moment
        # before (the endless Penrose plane's dive: 70% seams at recenters). Drawn until the edge is EDGE_KEEP sights
        # off, so a drone hovering by it doesn't switch it every tick.
        giant_centers = [None]
        for _ in range(EDGE_LEVELS if world.n >= FLOAT_N else 0):
            d = drawable - 1
            if d < 0:
                break
            if not periodic(faces) and d not in st.levels:
                kept_levels(world, faces, below, st, d, np.asarray(foot_soon), reach, lowest=d)
            _found, left = giant_answer(obj, world, faces, below, st, d, foot, sight, giant_centers)
            if left > (EDGE_KEEP if d in st.drawn else EDGE_DRAW) * sight:
                break
            drawable = d
        self.drawable = drawable
        let_go(st, finest + 2)
        # How much of its colors level d shows, in fade steps (asked some 60 times a tick)
        self.fade_steps = functools.lru_cache(None)(lambda d: substitution.fade(settings, px0 * shrink(d)) * FADE_STEPS)
        self.floor_wait = st.motion.wait("floor")
        self.foot_now = tuple(foot.tolist())

    def _plan(self, d):
        """Level d's build: its middle (where the drone will be when it's drawn, and up to its slack further along the
        flight), how far it reaches (its window and slack, or climbing, the sight ahead: CLIMB_AHEAD) and how far its
        middle is past where the drone will be"""
        window = self.drawn_window(d)
        margin = (BUILD_SLACK - 1.0) * window
        past = min(margin, self.speed * self.flown)
        lead = self.speed * self.flown + past
        reach = max(window + margin, min(self.sight_ahead, self.radius * self.tile0 * self.shrink(d)))
        return (self.foot + self.velocity * (lead / self.speed) if lead else self.foot), reach, past

    def shown_of(self, d):
        """How much of its colors level d shows (None: not drawn at all)"""
        if not self.drawable <= d <= self.finest:
            return None
        if d < self.plain:
            return 1.0
        steps = self.fade_steps(d)
        # A drawn level keeps its step until the fade is FADE_HOLD of a step past its edge: a drone holding its height
        # near one switched a level between two steps and back within a tick or two, a flicker
        entry = self.st.drawn.get(d)
        if entry is not None and abs(steps - entry[1].shown * FADE_STEPS) < 0.5 + FADE_HOLD:
            return entry[1].shown
        return round(steps) / FADE_STEPS

    def due(self, d, record):
        """Whether a build of level d drawn as record needs doing again by the time one asked for now is drawn"""
        return stale(self.world, self.text, record, self.foot_soon, self.drawn_window(d), self.camera_soon,
                     self.outline_within(d), self.height, self.plan(d)[1])

    def short(self, d):
        """Whether level d is drawn short of the drone now (or not drawn at all)"""
        entry = self.st.drawn.get(d)
        return entry is None or not covers(self.world, self.text, entry[1], self.foot, self.drawn_window(d))

    def given(self):
        """The tick as the core's floor_decide() takes it (Rust: settle.rs), plain data: its scalars (the levels'
        sizes and outline reaches a level each from drawable to finest, what builds cost), the tunables (this module's
        and schedule's: the source of truth), each level drawn and each finished build still to write (given_record())
        and the levels with builds under way"""
        st = self.st
        levels = range(self.drawable, self.finest + 1)
        cost = lambda kind: st.motion.costs.guess(kind, 1.0, COST_FIRST)
        tick = (self.height, self.foot_now, self.foot_soon, self.camera_soon,
                tuple(np.asarray(self.velocity, dtype=float).tolist()), self.speed, self.flown, st.motion.descent,
                self.floor_wait, self.sight, self.sight_ahead, self.radius, self.tile0, self.px0, self.finest,
                self.plain, self.drawable, [self.shrink(d) for d in levels], [self.outline_within(d) for d in levels],
                self.settings["fade"], self.min_bar_px, cost("floor coarse"), cost("floor plain"))
        tunables = (FADE_STEPS, substitution.FADE_STEPS, FADE_HOLD, INK, URGENT_SHARE, schedule.REFRESH,
                    schedule.VIEW_REACH, schedule.URGENCY_TIME, BUILD_SLACK, schedule.OVERBUILT, SPLIT_FOLLOW,
                    WRITE_FACES, DIVE_LEAD)
        record = functools.partial(given_record, self.world, self.text)
        return (tick, tunables, [(d, level_obj is not None, record(r)) for d, (level_obj, r) in st.drawn.items()],
                [(d, record(built[1])) for d, built in st.ready.items()], list(st.jobs))

    def act(self):
        """The tick's writes and builds: in flight (the worker threads building) as the core decides them
        (floor_decide(), Rust: settle.rs, the rules of worth and priority there; carry_out()), at a start or with no
        worker threads here (decide_here(), every build here and now); then each level wanted placed, the giant
        levels' tint, and the levels pushed apart (finish())"""
        if self.first or not background.enabled:
            wanted, covered = self.decide_here()
        else:
            wanted, covered = self.carry_out(*_native.floor_decide(*self.given()))
        self.finish(wanted, covered)

    def carry_out(self, actions, wanted, covered):
        """The core's decisions (floor_decide()) carried out in their order: finished builds written (or dropped, their
        level not drawn at all now), fade steps, builds asked of the worker threads, levels let go and their builds
        still waiting cancelled. Returns the levels wanted ((d, shown, coarse), finest first) and whether a coarse
        level's bar holds the view."""
        obj, st = self.obj, self.st
        for action in actions:
            kind, d = action[0], action[1]
            if kind == "write":
                write_level(obj, st, d, action[2], st.ready.pop(d))
            elif kind == "drop":
                del st.ready[d]
            elif kind == "recolor":
                recolor(obj, d, *st.drawn[d], action[2])
            elif kind == "ask":
                _kind, d, shown, coarse, priority, urgent, center, reach = action
                self.build(d, shown, coarse, np.asarray(center), reach, wait=False, priority=priority, urgent=urgent)
            elif kind == "free":
                del st.drawn[d]
                self.freed = True
            else:
                background.cancel((obj.name, d))
                st.jobs.pop(d)
        return wanted, covered

    def decide_here(self):
        """The tick's writes and builds at a start, or with no worker threads, every build here and now (the core
        decides those of a tick in flight by the same rules: floor_decide()): the finished builds written (those of
        levels drawn short of the drone first), the levels wanted built, the rest let go. Returns the levels wanted
        ((d, shown, coarse), finest first) and whether a coarse level's bar holds the view."""
        obj, st = self.obj, self.st
        finest, plain, drawable, first = self.finest, self.plain, self.drawable, self.first
        shown_of, due = self.shown_of, self.due
        # Writing, at most WRITE_FACES a tick (and one mesh however big): the finished builds of levels drawn short of
        # the drone first, then a fade step (the level furthest behind its colors), then the rest. A rebuilt level shows
        # the same picture a tick later, but one drawn short shows the floor through, and a level kept waiting for its
        # colors (builds written every tick of a fast dive) jumped several steps at once.
        wrote = write_ready(obj, st, shown_of, self.short, 0, urgent=True)
        behind = [(abs(record.shown - (shown_of(d) or 0.0)), d) for d, (level_obj, record) in st.drawn.items()
                  if level_obj is not None and (shown_of(d) or 0.0) > 0.0]
        if behind and max(behind)[0] > 1e-9 and wrote < WRITE_FACES:
            d = max(behind)[1]
            wrote += recolor(obj, d, *st.drawn[d], shown_of(d))
        wrote += write_ready(obj, st, shown_of, self.short, wrote, urgent=False)
        # What to draw: (d, shown, coarse)
        wanted = {}
        for d in range(plain, finest + 1):
            shown = shown_of(d)
            if shown > 0.0:
                wanted[d] = (shown, False)
        covered = False
        fresh = set()                    # the levels known to be up to date this tick
        for d in range(plain - 1, drawable - 1, -1):
            wanted[d] = (1.0, True)
            entry = st.drawn.get(d)
            # One never drawn is built, whether its bar holds the view saying where the walk ends (by a corner of 3 or 5
            # faces on the smooth pretzel, deep down, one took 16 s). One drawn from a build of when it was plain
            # (diving, every level turns coarse in turn) is built coarse: its plain build reaches past the sight, so
            # it's never due, and it says nothing of a bar holding the view, so the walk went on to the giant levels,
            # every one drawn as it was when plain: 50 levels of 8,500 bars where 20 were wanted
            if entry is None or due(d, entry[1]) or not entry[1].coarse:
                self.build_here(d, 1.0, True)
            fresh.add(d)
            entry = st.drawn.get(d)
            if entry is not None and entry[1].cover is not None:
                covered = True
                break
        # Free the levels not wanted, and their builds still waiting (all but the finest's)
        for d in [d for d in st.drawn if d not in wanted]:
            st.drawn.pop(d)
            self.freed = True
        for d in [d for d in st.jobs if d not in wanted and d != finest]:
            background.cancel((obj.name, d))
            st.jobs.pop(d)
        started = time.perf_counter()
        # The finest first: they're the ones under the drone. Those due wait their turn once a tick has spent
        # BUILD_BUDGET; one never drawn is built whatever it takes.
        for d, (shown, coarse) in sorted(wanted.items(), reverse=True):
            entry = st.drawn.get(d)
            if d not in fresh and (entry is None or (due(d, entry[1]) and
                                                     time.perf_counter() - started < BUILD_BUDGET)):
                self.build_here(d, shown, coarse)
            level_obj, record = st.drawn.get(d, (None, None))
            if level_obj is not None and abs(record.shown - shown) > 1e-9 and (wrote < WRITE_FACES or first):
                wrote += recolor(obj, d, level_obj, record, shown)
        return [(d, shown, coarse) for d, (shown, coarse) in sorted(wanted.items(), reverse=True)], covered

    def build_here(self, d, shown, coarse):
        """Level d built here and now (build()), as its plan says (plan())"""
        center, reach, _past = self.plan(d)
        self.build(d, shown, coarse, center, reach)

    def build(self, d, shown, coarse, center, reach, wait=True, priority=0.0, urgent=True):
        """Level d's build (build_level()) round center out to reach, showing shown of its colors, coarse or not: here
        and now with wait, else on a worker thread at priority, urgent or not. Its tiles, as far as a coarse level's
        box reaches (its corners), kept for the 3D parts' builds too."""
        want_tiles(self.st, "floor", d, self.world, center, reach * (BOX_CORNER if coarse else 1.0), self.now)
        # (on a worker thread: for the drone's height when the build lands, as its camera is where the drone is then,
        # DIVE_LEAD)
        sinking = 0.0 if wait else max(0.0, -self.st.motion.descent) * self.floor_wait * DIVE_LEAD
        build_level(self.obj, self.world, self.faces, self.st, self.motifs, d, shown, coarse, self.foot, center, reach,
                    self.text, self.camera_soon, self.outline_within(d), self.height * math.exp(-sinking), self.below,
                    wait=wait, priority=priority, urgent=urgent)

    def finish(self, wanted, covered):
        """After the tick's writes and builds (wanted: (d, shown, coarse), finest first; covered: a coarse level's bar
        holds the view): any of the map's level objects not in use emptied (after a file loads, the levels it was saved
        with, which nothing here knows of), each level wanted placed, the giant levels' tint, and the levels pushed
        apart (finer on top)"""
        obj, st, world, text = self.obj, self.st, self.world, self.text
        # (Only once a level's let go, or for a state new to the map: a level object only stops being used then, and
        # a map's children are found by going through every object in the file)
        if self.freed or not st.swept:
            used = {o.name for o, _r in st.drawn.values() if o is not None}
            for child in obj.children:
                if child.get(LEVEL_KEY) == obj.name and child.name not in used and len(child.data.polygons):
                    tiling.write_mesh(child, np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 4)))
            st.swept = True
        for d, _shown, _coarse in wanted:
            level_obj, record = st.drawn.get(d, (None, None))
            if level_obj is not None:
                offset, scale = surface.transform(world, text, record)
                place_pushed(level_obj, offset + scale * record.center, scale)
        # The giant levels' tint, from the coarsest level drawn: one that's past the giant ones' threshold now but not
        # drawn yet (its build still on a worker thread, as it comes in from the giant ones at a loop or a dive) tints
        # the floor until it's drawn. Tinted from the threshold, the floor went dark under such a band for the ticks
        # between, and back as it landed: a hovering drone's floor flickered between the band's color and dark
        top = max(self.drawable, min(st.drawn, default=self.drawable))
        tint_floor(obj, st, None if covered else giant_tint(obj, world, self.faces, self.below, st, top, self.foot,
                                                              self.sight))
        # Finer levels on top: the finest unpushed, each coarser a step under; the floor a step under them all
        push = 0.0
        for d in sorted(st.drawn, reverse=True):
            level_obj = st.drawn[d][0]
            if level_obj is None:
                continue
            if abs(level_obj.get("sub_push", -1.0) - push) > 1e-12:
                level_obj["sub_push"] = push
                level_obj.update_tag(refresh={'OBJECT'})
            push += PUSH_STEP
        floor = surface.floor_object(obj)
        add_push_drivers(floor)
        if abs(floor.get("sub_push", -1.0) - push) > 1e-12:
            floor["sub_push"] = push
            floor.update_tag(refresh={'OBJECT'})


def recolor(obj, d, level_obj, record, shown):
    """A drawn level's colors rewritten showing shown of them (a fade step): one attribute written, from each
    corner's color code, not the level built again. Returns how many faces it wrote."""
    colors = level_obj.data.color_attributes.get("Col")
    if colors is not None and len(colors.data):
        if record.corner_codes is None:
            record.corner_codes = np.repeat(record.edges, record.sizes).astype(np.int64)
        table = face_colors(obj, d, shown, np.arange(CODES * len(motif_of(obj).paint_names))).astype(np.float32)
        colors.data.foreach_set("color", table[record.corner_codes].ravel())
        level_obj.data.update()
    record.shown = shown
    return len(record.sizes)


# A curved level built for a drone this many times higher than it is now is built again before what's merely due
# (urgent_below()), at this share of what it'd be worth missing: at its full worth, the 30-odd coarse levels of a
# dive, each crossing it in turn, kept the worker threads from the finer levels, which came undrawn, were built on the
# main thread (0.3 s each), and starved the workers more
STALE_HEIGHT = 64.0
URGENT_SHARE = 0.1


def holds(world, height, lift):
    """How low the drone may come (map units, this world) before a level built for it at height stands off toward the
    camera through the levels over it (its pieces' margins, lift: level_bars()'s), so it's due again (stale(); at the
    worth of a refresh, as a level cut for a drone higher always was: every curved level due at full
    worth each time the drone's height halved kept the worker threads from all else, and new levels came undrawn).
    None for flat faces, whose pieces lie on them at any height, or none measured."""
    if not math.isfinite(lift) or height + lift <= 0.0:
        return None
    return height + lift


def urgent_below(world, level, height):
    """How low the drone may come (map units, this world) before a level built for it at height is wrong (the core's
    settle.rs, worth(): URGENT_SHARE of missing), so it's built again before what's merely due: with a tile on a face
    that bends, STALE_HEIGHT times lower (levels drawn whole for a drone thousands of times higher, never built again
    as it came down and then only as a refresh, stood up through the finer levels as slabs: the knot). None with every
    tile on a flat face, whose pieces lie on it at any height. By the faces' bend, not the chart's kind: a quad mesh's
    twisted faces bend as a smooth chart's do (the Penrose sphere's coarsest level, cut for a drone 150 times higher,
    stood half the drone's height over the floor: half the view one flat color, four times in a dive)."""
    if not len(level.face) or not world.topology.chart.bend_norms()[level.face].any():
        return None
    return height / STALE_HEIGHT


def built_level(world, faces, level, motifs, coarse, foot, center, reach, camera, outline_within, height, below):
    """A level's bars built round center out to reach (map units), the drone's point below at foot, as write_level()
    takes them: plain, within reach; coarse, cut to a box that size, re-rooted near the drone first, and whether a bar
    holds it all (Drawn.cover). Outlined within outline_within of the camera (level_bars()). level is trimmed and
    re-rooted as the build needs it. The build is said to reach only as far as the level's tiles do (it's drawn from
    them): one said to reach further was kept on with a gap in it (its tiles held what a build reaches, but they were
    only kept for the level's window). Nothing here touches Blender, so it can run on the worker
    thread (background.py), given its own world and level."""
    # A level kept far wider than this build wants (cut when the drone was bigger) is cut down first: kept, it held every
    # tile it had when it was small on screen, and coarse builds went through tens of thousands of them deep down
    keep = (reach + float(np.linalg.norm(center - foot))) * SLACK
    with np.errstate(over="ignore", invalid="ignore"):
        if level.window > schedule.OVERBUILT * keep and len(level.face) > TRIM_MIN:
            centers = Centers(world, faces, below, foot, keep) if world.n >= FLOAT_N and not periodic(faces) else None
            level.keep_near(world, faces, centers, keep, foot)
    if coarse and len(level.coef) and np.abs(level.coef).max() > COARSE_COEF:
        level.reroot(COARSE_COEF)
    near = height < outline_within
    cut_for = height * SPLIT_AHEAD
    with np.errstate(over="ignore", invalid="ignore"):
        held = float(level.window - np.linalg.norm(level.center - center))
    window = min(reach, held) if math.isfinite(held) else reach
    corners, sizes, edges, split, lift, cover = level_bars(
        world, faces, level, motifs, center, reach, box=coarse, camera=camera,
        outline_within=outline_within if near else 0.0, height=cut_for,
        cover_reach=window * COVER_SHARE if coarse else None)
    # Bars far bigger than their distance from the camera (a coarse level's band holding the view) cut smaller near it
    # (tiling.split_near(): their depth there would be off by as much as the levels are apart), once the cover's known
    if len(sizes):
        corners, sizes, rows = tiling.split_near_flat(corners, sizes, camera if camera is not None else foot,
                                                      SPLIT_TILE * height)
        edges = np.asarray(edges)[rows]
    record = Drawn(level.world_text, world.n, center.copy(), window, 1.0, cover, edges, coarse,
                   np.array(camera, dtype=float) if near else None, cut_for if split else None,
                   empty=coarse and not len(sizes), sizes=sizes,
                   holds=holds(world, height, lift), urgent=urgent_below(world, level, height))
    return (corners - center).astype(np.float32), record, level


# Bars are cut near the camera into pieces about their distance from it across, down to this share of the drone's
# height (tiling.split_near())
SPLIT_TILE = 0.5
# A build trims a level only if it has more tiles than this (built_level()): trimming a few is more work than it saves,
# and the trimmed copy can't be kept (keep_copy())
TRIM_MIN = 4000
# How much a face may stretch a tile beyond the level's tile edge where the drone is (surface_tile()), for the reach of
# a parent's children past it (cut_levels())
PAD_STRETCH = 4.0
# A coarse level's box (level_bars()) reaches this many times its half side, at its corners
BOX_CORNER = math.sqrt(2.0)


def built_from_tiles(st, world, faces, d, motifs, coarse, foot, center, reach, camera, outline_within, height, below):
    """built_level() of level d's tiles as kept, or cut here (tiles()): the tiles here, where the kept levels are (st),
    and the bars in a build process if there's one (background.call()), most of a build's time"""
    level = tiles(st, world, faces, d, center, reach * (BOX_CORNER if coarse else 1.0))
    # (Not sent: the kept level it's a copy of, which keep_copy() needs as itself, the very one kept)
    source = level.__dict__.pop("source", None)
    built = background.call(built_level, world, faces, level, motifs, coarse, foot, center, reach, camera,
                            outline_within, height, below)
    level = built[2]
    if source is not None:
        level.source = source
    keep_copy(st, level)
    return built


# (background.call(): in a build process of its own)
built_level.builds_apart = True


def built_from_cells(world, faces, d, motifs, coarse, foot, center, reach, camera, outline_within, height, below):
    """built_from_tiles() of a square map's cells (periodic(): cut anew, nothing kept), in a build process of its own
    (background.call()): all in one by the core where it can (core_cells_floor())"""
    built = core_cells_floor(world, faces, d, motifs, coarse, foot, center, reach, camera, outline_within, height)
    if built is not None:
        return built
    return built_from_tiles(None, world, faces, d, motifs, coarse, foot, center, reach, camera, outline_within, height,
                            below)


def core_cells_floor(world, faces, d, motifs, coarse, foot, center, reach, camera, outline_within, height):
    """built_from_cells() as one call to the core (Rust: cells.rs floor(): the walk of surface_cells.tiles(), a coarse
    level's faces re-rooted as built_level() re-roots them, its bars as level_bars() builds them and their cut near the
    camera, without Python's lock), as built_level() answers: (corners from center, float32; the record; no level,
    which nothing keeps for cells). None where it can't: a flat chart (whose bars are numpy's here), a chart with no
    core, or cells it left."""
    native = _native.cells_floor
    top = world.topology
    chart = top.chart
    if chart.flat_cells:
        return None
    core, mesh, handle = chart.core(), top.core_mesh(), world.core()
    if core is None:
        return None
    from . import surface_cells
    rule = faces.rule
    M = world.across(d)
    center = np.asarray(center, dtype=float)
    below = surface.Below(world, center)
    u, v = below.cell_place(d)
    start = (below.face, *surface.nearest_point(top._sides[below.face], u, v, M))
    floats = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    outlined, cores = motifs

    def bars(motif):
        # Every kind's (a cell is never mirrored): the core looks up those its cells are
        out = []
        for kind in rule.kinds:
            polygons, counts, codes, flat, _middles, _by_size = motif_bars(motif, int(kind), False)
            out.append((int(kind), False, floats(polygons), np.ascontiguousarray(counts, dtype=np.int64),
                        np.ascontiguousarray(codes, dtype=np.int8), int(polygons.shape[1]),
                        float(bar_span(motif, int(kind), False)), np.ascontiguousarray(outermost(flat), dtype=np.int64)))
        return out

    near = height < outline_within
    cut_for = height * SPLIT_AHEAD
    scale = world.rho * rule.shrink_float(d, world.n)
    asked = (mesh, handle, core, M, float(scale), tuple(center.tolist()), float(reach * (BOX_CORNER if coarse else 1.0)),
             surface_cells.CELL_REACH, start, bool(coarse), COARSE_COEF, floats(faces.sigma), floats(faces.sigma_hi),
             floats(chart.bend_norms()), [int(k) for k in rule.kinds], floats(rule.orient), floats(rule.middles),
             floats(rule.radii), float(rule.shrink_float(d)), 1 / world.N, bars(outlined),
             None if cores is outlined else bars(cores), float(reach), reach * COVER_SHARE if coarse else None,
             None if camera is None else tuple(float(c) for c in camera), float(outline_within if near else 0.0),
             float(cut_for), (BAR_FLATNESS, surface.PUSH_SHARE, PUSH_STEP, surface.PUSH_LEAST_HEIGHT,
                              math.sin(surface.PUSH_LEAST_ANGLE), SPLIT_AHEAD),
             tuple(float(c) for c in (camera if camera is not None else foot)), SPLIT_TILE * height, tiling.SPLIT_RATIO)
    try:
        corners, sizes, edges, lift, split, cover, bends, left = chart._core_ask(core, lambda: native(*asked))
    except (ValueError, OverflowError):
        return None
    if len(left):
        return None
    sizes, edges = np.frombuffer(sizes, dtype=np.int64), np.frombuffer(edges, dtype=np.int8)
    record = Drawn(world.text(), world.n, center.copy(), reach, 1.0, cover, edges, coarse,
                   np.array(camera, dtype=float) if near else None, cut_for if split else None,
                   empty=coarse and not len(sizes), sizes=sizes, holds=holds(world, height, lift),
                   urgent=height / STALE_HEIGHT if bends else None)
    return np.frombuffer(corners, dtype=np.float32).reshape(-1, 3), record, None


built_from_cells.builds_apart = True


def write_level(obj, st, d, shown, built):
    """A built level (built_level()'s) written into a level object and drawn from now on (st.drawn[d]); a coarse
    level with nothing in its box gets no object"""
    corners, record, _level = built
    entry = st.drawn.get(d)
    level_obj = entry[0] if entry is not None else None
    if record.empty:
        if level_obj is not None:
            tiling.write_mesh(level_obj, np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 4)))
        level_obj = None
    else:
        if level_obj is None:
            level_obj = level_object(obj, st, d)
        tiling.write_mesh(level_obj, corners, record.sizes, face_colors(obj, d, shown, record.edges), convex=True)
    record.shown = shown
    st.drawn[d] = (level_obj, record)


def build_level(obj, world, faces, st, motifs, d, shown, coarse, foot, center, reach, text, camera, outline_within,
                height, below, wait=True, priority=0.0, urgent=True):
    """Level d built round center out to reach (settle()'s plan(): ahead of the drone's point below, foot) and drawn
    (st.drawn[d]): here and now with wait, or if the worker thread can't be used (background.py); otherwise handed to
    it at priority (settle()'s worth of it), in place of a build of it still waiting there (unless one's under way),
    and written in a later tick (write_ready()), the level drawn as it is until then; urgent: wanted by the time it can
    land (its wait is the floor's latency). Its tiles are cut where it's built (built_from_tiles())."""
    key = (obj.name, d)
    if wait or not background.enabled or d in st.failed:
        st.failed.discard(d)
        st.jobs.pop(d, None)
        st.ready.pop(d, None)
        background.cancel(key)
        write_level(obj, st, d, shown, built_from_tiles(st, world, faces, d, motifs, coarse, foot, center, reach,
                                                        camera, outline_within, height, below))
        return
    job = st.jobs.get(d)
    # A build still waiting is handed in again, in its place in line, if its middle has moved FRESH of its reach since
    # it was asked for: waiting behind others in a fast glide, builds asked round where the drone had been were short
    # of it when drawn; or it's plain and a coarse one is asked for. Else it's only rated again.
    if background.pending(key) and (job is None or background.running(key) or (
            job[3] == text and job[4] >= coarse and np.linalg.norm(center - job[2]) < FRESH * reach)):
        background.rate(key, priority)
        if job is not None and not background.running(key):
            st.jobs[d] = job[:1] + (priority,) + job[2:5] + (urgent or job[5],)
        return
    # Its own world (its factor too: one of 2 on a 3 x 3 map placed every level built there wrong): this thread loops on
    own = surface.World.from_text(text, world.rho, world.topology, world.k)
    # A square map's cells are cut anew from whole numbers, nothing kept between builds: in a build process of its own
    # (built_from_cells()). A substitution rule's levels are cut from the kept ones (st): in the worker thread.
    job = (built_from_cells,) if periodic(faces) else (built_from_tiles, st)
    if background.submit(key, *job, own, faces, d, motifs, coarse, foot.copy(), center.copy(), reach,
                         np.array(camera, dtype=float), outline_within, height, below, priority=priority,
                         replace=True):
        st.jobs[d] = (time.perf_counter(), priority, center.copy(), text, coarse, urgent)


def collect(obj, st):
    """The worker threads' finished builds, each level's latest kept to write (st.ready), how long they took to land
    (the map's motion's latency: those wanted by then), and what they cost (the workers' time, by kind)"""
    now = time.perf_counter()
    for key, result in background.finished(obj.name):
        d = key[1]
        job = st.jobs.pop(d, None)
        if result is background.FAILED:
            st.failed.add(d)
        elif job is not None:
            st.ready[d] = result
            st.motion.costs.took("floor coarse" if job[4] else "floor plain", background.ran(key))
            if job[5]:
                st.motion.took("floor", now - job[0])


def write_ready(obj, st, shown_of, short, wrote, urgent):
    """The finished builds still to write (st.ready) of the levels shown, those of levels drawn short of the drone
    (short(d)) with urgent, else the rest, the most shown first and the coarser of those (bigger on the screen), while
    the tick has written under WRITE_FACES faces (wrote of them already); returns how many it wrote. A level not shown
    yet (built ahead, settle()) keeps its build until it is; a level no longer drawn at all loses it."""
    start = wrote
    for d in sorted(st.ready, key=lambda d: (-(shown_of(d) or 0.0), d)):
        if wrote >= WRITE_FACES:
            break
        shown = shown_of(d)
        if shown is None:
            del st.ready[d]
            continue
        if shown <= 0.0 or short(d) != urgent:
            continue
        built = st.ready.pop(d)
        write_level(obj, st, d, shown, built)
        wrote += max(len(built[1].sizes), 1)
    return wrote - start
