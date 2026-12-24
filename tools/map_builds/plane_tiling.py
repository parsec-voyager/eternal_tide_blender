"""Tiling the plane with a motif at every level of a self-similar lattice, as geometry Solid mode draws.

A tiling is a motif of parts in one square cell, repeated over a lattice whose cells split factor x factor at every
level, forever: flat parts, pieces on the floor plane (the Inferno's star outlines and gold lines), and solid ones
standing on it, the pieces their cross-sections from one height to another (its pillars, 2d_time's octagon pillars),
all in cell units, so a part scales with its level. The pieces are convex polygons, thin outlines, bars and posts, so no
level ever covers the whole view, the way filled shapes would at some size. Strips can be outlined (outlined()): a
core between two strips of the floor's color, the look every endless floor shares since 2026-11-15, so with finer
levels on top, the dark floor is in every level's drawing. Each has a paint, which picks a color with
the cell's index, so colorings can repeat over a block of cells (period). The map builds each level's copy of the motif
as its own objects, and moves them: as patches that follow the drone by whole periods, or, for levels too big to repeat
within reach, built exactly by the add-on, from the same parts (its tiling.py, see part_settings() and
tiling_settings()). Colors are per face, the "Col" attribute Solid mode shows.

Layering: where two levels overlap, the bigger one should show, and flat faces in one plane flicker against each
other. Until 2026-10-30 each level was lifted a hair above the finer ones. The depth buffer's step at distance d is
about d^2 / (clip start * 2^24), and two layers h apart, seen from height H, are h * d / H apart along the ray, so out
to the clip end they need h > d * H / (clip start * 2^24), a share of the drone's height. With the drone shrunk far
above the floor by the scale stick, that's more than levels can be lifted without hiding the bottoms of small things
standing on them (lifted 0.35 m, a gold band hid the smallest arcades, a 13% seam when a loop turned it into the
floor's tint) and sliding their patterns apart, and from 900 drone units up the floor flickered over 2 to 8% of the
view.

So each level lies in the floor plane and is pushed away from the drone camera along its own rays instead: scaled about
the camera by 1 + push (push_location_expression()), which moves no point on screen, only deeper. Bigger levels are
pushed least, the floor under them most. Two layers' depths then differ in proportion to the distance, and so does the
depth buffer's step relative to it, d / (clip start * 2^24): biggest at the clip end, clip end / clip start * 2^-24,
0.6% for the user's 100,000 (push_step()). A layer only needs that much more push than the one above where they
overlap, which is no further away than the lower one reaches: a step weighted by its reach over the clip end
(push_weight()), at least PUSH_MINIMUM, since near the camera it's float32 positions, not the depth buffer, that blur
depths. (Or the other way up, finer levels over bigger ones, pushed least: diving into a level's piece, the finer
levels keep showing over it, where under it they were hidden, and the dive ended in its flat color. Then two layers
overlap no further away than the upper, finer one reaches, and that weights the step.) Behind the floor plane, pushed layers hide nothing standing on it. Measured 2026-10-30 in Workbench, one sample
a pixel, from 0.6 to 45,000 drone units up: the floor flickered no more than the camera's own aliasing of thin lines
(0.1 to 2% of the view), against up to 7.5% lifted.

The price is at the clip end: a layer pushed by p reaches it at 1 / (1 + p) of its distance, so the floor, pushed most
(about 4%), ends that much before the strips over it do.

Everything here works in cell units and numpy arrays; the map turns them into meshes.
"""
import math

import numpy as np

# The depth buffer's bits, and how many of its steps at the clip end apart layers are pushed (push_step()). Measured,
# one step was as clean as 1.5 or 4.
DEPTH_BITS = 24
PUSH_MARGIN = 1.0
# The least share of a step a layer is pushed below the one above (push_weight()): near the camera, float32 positions
# blur depths more than the depth buffer's step. With the drone 0.6 m above the floor, 800 m from the map's origin, 0.05
# was as clean as 0.2.
PUSH_MINIMUM = 0.05


def star_polygon(points, outer, inner, center=(0.0, 0.0), angle=0.0):
    """A star's outline as a closed polygon, counterclockwise: points tips at radius outer, starting at angle, and
    between them corners at radius inner. Two squares, one turned 45 degrees, are star_polygon(8, r, r * cos(pi / 4) /
    cos(pi / 8))."""
    k = np.arange(2 * points)
    radius = np.where(k % 2 == 0, outer, inner)
    theta = angle + k * math.pi / points
    return np.stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)], axis=1)


def outline(polygon, width):
    """A closed polygon's outline, width wide and centered on it, as one quad per edge (n, 4, 2), each
    counterclockwise. The quads meet at mitered corners, so the outline has no gaps or overlaps. Quad k runs along
    the edge from corner k to corner k + 1."""
    polygon = np.asarray(polygon, dtype=float)
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # A corner's miter: along the two edges' normals' bisector, as far as keeps both sides width / 2 off the edges
    before, after = np.roll(normals, 1, axis=0), normals
    bisector = before + after
    miter = bisector / (bisector * after).sum(axis=1, keepdims=True) * (width / 2)
    out, inside = polygon + miter, polygon - miter
    quads = np.stack([inside, np.roll(inside, -1, axis=0), np.roll(out, -1, axis=0), out], axis=1)
    return counterclockwise(quads)


def bar(start, end, half_width):
    """A straight bar from start to end, half_width either side of the line, as a counterclockwise quad (4, 2)."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    along = (end - start) / np.linalg.norm(end - start)
    across = np.array([-along[1], along[0]]) * half_width
    return counterclockwise(np.array([start - across, end - across, end + across, start + across])[None])[0]


def strap(start, end, offset, half_width, start_edge, end_edge, start_cut=0.0, end_cut=None):
    """A strip along the line from start to end, offset across it (to its left) and half_width either side of that, its
    ends cut along the lines through start and end square to start_edge and end_edge (unit normals pointing in, toward
    the other end), start_cut and end_cut (the same unless given) in from them: a band ending where it passes under
    another band along that line, the way strapwork shows a crossing. As a counterclockwise quad (4, 2), its corners 0
    to 1 and 3 to 2 running along it, like bar()'s, so split_strips() can cut it."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    along = (end - start) / np.linalg.norm(end - start)
    left = np.array([-along[1], along[0]])

    def corner(point, edge, cut, side):
        # point + left * side + along * t, cut in from the line through point square to edge
        edge = np.asarray(edge, dtype=float) / np.linalg.norm(edge)
        return point + left * side + along * (cut - side * (left @ edge)) / (along @ edge)
    end_cut = start_cut if end_cut is None else end_cut
    low, high = offset - half_width, offset + half_width
    return counterclockwise(np.array([corner(start, start_edge, start_cut, low), corner(end, end_edge, end_cut, low),
                                      corner(end, end_edge, end_cut, high),
                                      corner(start, start_edge, start_cut, high)])[None])[0]


def split_strips(pieces, max_length):
    """pieces ((polygon, paint) pairs) with every long quad cut across into segments at most max_length long (cells):
    the quads outline() and bar() make, whose corners 0 to 1 and 3 to 2 run along the strip. A polygon's depth is
    worked out in float32 from its corners, so a strip of a level kilometers across, with its ends far from where it
    passes the drone, came out millimeters off there, more than the levels' lifts apart. Other pieces as they are."""
    split = []
    for polygon, paint in pieces:
        corners = np.asarray(polygon, dtype=float)
        if len(corners) != 4:
            split.append((corners, paint))
            continue
        length = max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3]))
        t = np.linspace(0.0, 1.0, max(1, math.ceil(length / max_length)) + 1)[:, None]
        near, far = corners[0] + t * (corners[1] - corners[0]), corners[3] + t * (corners[2] - corners[3])
        split += [(np.array([near[k], near[k + 1], far[k + 1], far[k]]), paint) for k in range(len(t) - 1)]
    return split


def across(quad, start, end):
    """The strip of a quad whose corners 0 to 1 and 3 to 2 run along it (outline(), bar(), strap()) from start to end of
    the way across it (0 the side through corners 0 and 1, 1 the other): for a mitered outline quad, a narrower one
    with the same miters, so the strips of neighboring quads still meet edge to edge"""
    quad = np.asarray(quad, dtype=float)
    side, other = quad[[0, 1]], quad[[3, 2]]
    low, high = side + start * (other - side), side + end * (other - side)
    return np.array([low[0], low[1], high[1], high[0]])


def outlined(pieces, share, paint="outline"):
    """pieces ((quad, paint) pairs, quads as across() takes) each drawn as a core between two outline strips, share of
    its width each side, painted paint: the outlined strapwork every endless floor shares (the Penrose surface maps',
    substitution.py's "outline"), where diving into any band reaches the dark floor again through its finer levels'
    outlines. A level's pieces that didn't overlap still don't."""
    out = []
    for quad, piece_paint in pieces:
        out += [(across(quad, share, 1.0 - share), piece_paint), (across(quad, 0.0, share), paint),
                (across(quad, 1.0 - share, 1.0), paint)]
    return out


def cores(pieces, share):
    """outlined() without its outline strips: as it looks where the strips are under a couple of pixels wide, at a
    third of the faces"""
    return [(across(quad, share, 1.0 - share), paint) for quad, paint in pieces]


def outline_reach(width, share, focal, pixels=2.0):
    """How far from the camera, in the units width is in, an outline strip share of a band width wide is still pixels
    wide, on a screen focal pixels per unit of distance: past it, cores() looks the same"""
    return width * share * focal / pixels


def counterclockwise(polygons):
    """Polygons (n, k, 2), each reversed if it winds clockwise, so faces built from them point up."""
    polygons = np.asarray(polygons, dtype=float)
    x, y = polygons[..., 0], polygons[..., 1]
    area = (x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1)
    polygons = polygons.copy()
    polygons[area < 0] = polygons[area < 0, ::-1]
    return polygons


def motif_variants(pieces, color, period=2):
    """The motif in each of the period x period coloring variants, as (verts (n, 3), faces (m, k), colors (m, 4)) per
    variant, variant index i + period * j for a cell whose index is (i, j) modulo period. pieces: (polygon (k, 2),
    paint) pairs, all with the same number of corners k; color(paint, i, j) gives a color for each."""
    polygons = np.stack([np.asarray(polygon, dtype=float) for polygon, _paint in pieces])
    count, corners = polygons.shape[:2]
    verts = np.concatenate([polygons.reshape(-1, 2), np.zeros((count * corners, 1))], axis=1)
    faces = np.arange(count * corners).reshape(count, corners)
    variants = []
    for j in range(period):
        for i in range(period):
            colors = np.array([color(paint, i, j) for _polygon, paint in pieces], dtype=np.float32)
            variants.append((verts, faces, colors))
    return variants


def square(half, center=(0.0, 0.0)):
    """A square half on each side of center, counterclockwise (4, 2), like a pillar's cross-section"""
    (u, v), h = center, half
    return np.array([(u - h, v - h), (u + h, v - h), (u + h, v + h), (u - h, v + h)])


def part_settings(name, pieces, color, period, levels_from, window, low=0.0, high=None, open_faces=(), shading="flat",
                  obj=None, slots=(), floor=None, floor_color=None, tile=None, on_top=None):
    """One part of the add-on's tiling settings (its tiling.py lists them): pieces as (polygon, paint) pairs, and
    color(paint, i, j), worked out for each of the period x period cells' colorings. A solid part (high above low) is
    built into obj, a flat one into slots, finest first: mesh objects, or None to only measure it, as the map's build
    does to choose its start. on_top: a flat part's, which of two overlapping levels the map layers on top, "bigger"
    (the add-on's default) or "finer"."""
    settings = {"name": name, "pieces": [[[float(u), float(v)] for u, v in polygon] for polygon, _paint in pieces],
                "colors": [[[float(c) for c in color(paint, i, j)] for _polygon, paint in pieces]
                           for j in range(period) for i in range(period)],
                "low": float(low), "levels_from": int(levels_from), "window": float(window)}
    if high is not None and high > low:
        settings.update(high=float(high), open=list(open_faces), shading=shading)
        if obj is not None:
            settings["object"] = obj
        return settings
    settings["slots"] = [{"object": slot} for slot in slots]
    if floor is not None:
        settings.update(floor=floor, floor_color=[float(c) for c in floor_color])
    if tile is not None:
        settings["tile"] = float(tile)
    if on_top is not None:
        settings["on_top"] = on_top
    return settings


def tiling_settings(cell, offset, period, parts):
    """The add-on's endless settings' "tiling" (its tiling.py): the lattice, level 0's cells cell across, cell (i, j)'s
    motif point at ((i + offset) * cell, (j + offset) * cell), its colorings repeating every period cells, and its
    parts (part_settings())"""
    return {"cell": float(cell), "offset": float(offset), "period": int(period), "parts": list(parts)}


def push_step(clip_ratio):
    """How much more a layer is pushed than the one above, for a camera whose clip end is clip_ratio times its clip
    start: PUSH_MARGIN depth buffer steps at the clip end, relative to the distance (see the module's docstring)"""
    return PUSH_MARGIN * clip_ratio / 2 ** DEPTH_BITS


def push_weight(reach, clip_end):
    """The share of push_step() a layer needs below the one above: its pieces' reach from the camera over the shortest
    clip end it's seen with (both in the map's units), at least PUSH_MINIMUM"""
    return max(PUSH_MINIMUM, min(1.0, reach / clip_end))


def push_location_expression(position, axis, push):
    """A driver expression for a layer's location along one axis: position (an expression, "0" for none), scaled about
    the drone camera's, the variable named axis, by 1 + push (an expression). The layer's scale is its own times 1 +
    push."""
    if position == "0":
        return f"-({push}) * {axis}"
    return f"(1 + {push}) * ({position}) - ({push}) * {axis}"


def triangle_pieces(shear, inset, frame, frame_core, medial, medial_core, cut):
    """The triangle floor's motif (build_point_line_plane.py --triangles, and the surface maps' --motif triangles) as
    flat pieces in the cell [0, 1] x [0, 1], which shear makes a rhomb of two equilateral triangles, up (0, 0),
    (1, 0), (0, 1) and down (1, 0), (1, 1), (0, 1): drawn in the world's shape and taken back through shear's inverse,
    so its bands are as wide every way. Each triangle has a gold frame inset in from its sides (half width frame, its
    core frame_core), and inside it its medial triangle (through its sides' middles, half width medial, core
    medial_core), cut short of the frame by cut: the medial triangles' sides are the next level's cells' sides, so they
    run on straight from triangle to triangle, through the gutters between frames, where two cross at each side's
    middle, interlaced (the line parallel to the triangle's next side, counterclockwise, on top). Paints: "frame",
    "up" and "down" (each medial triangle's, by its triangle; in a gutter the line on top the up one's), each with
    a "_border" either side."""
    inset, frame, medial, gap = inset, frame, medial, cut
    inner = inset + frame + gap         # where the medial sides start, in from the triangle's sides
    reach = inset - frame - gap         # how far the crossings reach either side of a side, in the gutter
    under = medial + gap                # where the line below starts, from the middle of the one on top
    # Two bands crossing at 60 degrees overlap within medial / sin(60) of the crossing across the gutter (and the line
    # below starts under / sin(60) along itself from it): the gutter must be wider than that
    assert reach > under / math.sin(math.pi / 3) + medial and inner < 1.0 / 6.0
    shear = np.array(shear, dtype=float)[:2, :2]
    to_cell = np.linalg.inv(shear)
    corners = shear @ np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])     # the cell's corners in the world
    p00, p10, p11, p01 = corners.T
    triangles = {"up": (p00, p10, p01), "down": (p10, p11, p01)}

    def band(strip, paint, half, core):
        """A band as its core and a border to each side: strip(offset, half_width) draws one strip, offset across"""
        border = (half - core) / 2
        return [(strip(0.0, core), paint), (strip(-(core + border), border), paint + "_border"),
                (strip(core + border, border), paint + "_border")]

    def inward(a, b, c):
        """The unit normal of side a-b pointing into the triangle (toward c)"""
        along = (b - a) / np.linalg.norm(b - a)
        n = np.array([-along[1], along[0]])
        return n if n @ (c - a) > 0 else -n

    pieces = []
    for name, (a, b, c) in triangles.items():
        middle = (a + b + c) / 3.0
        # The frame: the triangle shrunk about its middle until its sides are inset in from the triangle's (its
        # inradius is a third of its height, 1)
        shrink = (1.0 / 3.0 - inset) / (1.0 / 3.0)

        def frame_strip(offset, half, a=a, b=b, c=c, middle=middle, shrink=shrink):
            k = shrink + offset / (1.0 / 3.0)
            return outline(np.array([middle + k * (p - middle) for p in (a, b, c)]), 2 * half)
        pieces += [(quad, "frame" + paint[len("frame"):]) for strips, paint in band(frame_strip, "frame", frame,
                                                                                    frame_core)
                   for quad in strips]
        # The medial triangle's sides: from each side's middle to the next side's, cut at the frame
        sides = [(a, b, c), (b, c, a), (c, a, b)]
        for k in range(3):
            (p, q, r), (p2, q2, r2) = sides[k], sides[(k + 1) % 3]
            start, end = (p + q) / 2.0, (p2 + q2) / 2.0
            pieces += band(lambda offset, half, start=start, end=end, p=p, q=q, r=r, p2=p2, q2=q2, r2=r2:
                           strap(start, end, offset, half, inward(p, q, r), inward(p2, q2, r2), inner,
                                              inner), name, medial, medial_core)
    # The crossings in the gutters at the up triangle's sides' middles: each side's two lines, parallel to the
    # triangle's other two sides, out to reach either side of it
    a, b, c = triangles["up"]
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        m = (p + q) / 2.0
        n = inward(p, q, r)
        over, below = (r - q) / np.linalg.norm(r - q), (r - p) / np.linalg.norm(r - p)

        def gutter_strap(start, end, start_edge, end_edge, start_cut, paint):
            return band(lambda offset, half: strap(start, end, offset, half, start_edge, end_edge,
                                                                start_cut, 0.0), paint, medial, medial_core)
        t = reach / abs(over @ n)
        s0, s1 = m - t * over, m + t * over
        toward = n if n @ (s1 - s0) > 0 else -n
        pieces += gutter_strap(s0, s1, toward, -toward, 0.0, "up")
        # The line below in two, from the one on top (its normal toward each end) out to the gutter's sides
        across = np.array([-over[1], over[0]])
        t = reach / abs(below @ n)
        for sign in (1.0, -1.0):
            end = m + sign * t * below
            away = across if across @ (end - m) > 0 else -across
            out = n if n @ (end - m) > 0 else -n
            pieces += gutter_strap(m, end, away, -out, under, "down")
    return [(counterclockwise((to_cell @ np.asarray(polygon, dtype=float).T).T[None])[0], paint)
              for polygon, paint in pieces]


def strapwork_pieces(inset, frame, frame_core, diamond, diamond_core, cut):
    """The strapwork floor's motif (build_point_line_plane.py --strapwork, and the surface maps' --motif strapwork) as
    flat pieces in the cell [0, 1] x [0, 1]: the gold frame inset in from the cell's edges (half width frame, core
    frame_core), the four sides of the diamond through the edges' midpoints within it (half width diamond, core
    diamond_core), cut short of the frame by cut, and the interlaced crossings of the diamonds' lines in the gutters at
    the cell's bottom and left midpoints (its neighbors draw the other two). Every band is three strips, its core
    between two borders. Paints: "square" (the frame), "diamond", and "diamond_below" and "diamond_left" (the
    neighbors' lines where they pass under this cell's), each with a "_border"."""
    inset, frame, diamond, gap = inset, frame, diamond, cut
    inner = inset + frame + gap         # where the diamond's sides start, in from the cell's edges
    reach = inset - frame - gap         # how far the crossings in the gutters reach, from the cell's edges
    under = diamond + gap               # where the line below starts, from the middle of the one on top
    # A level's pieces lie in one plane, so they mustn't overlap: two diamond bands crossing at right angles overlap
    # within diamond * sqrt(2) of the crossing along the gutter's middle, so the crossing must reach further than that
    assert reach > diamond * math.sqrt(2) and inner < 0.25

    def band(strip, paint, half, core):
        """A band as its core and a border to each side: strip(offset, half_width) draws one strip, offset across"""
        border = (half - core) / 2
        return [(strip(0.0, core), paint), (strip(-(core + border), border), paint + "_border"),
                (strip(core + border, border), paint + "_border")]

    def frame_strip(offset, half):
        # The frame's outline, offset out from its middle, as one mitered quad per side
        return outline(square(0.5 - inset + offset, (0.5, 0.5)), 2 * half)

    pieces = [(quad, paint) for strips, paint in band(frame_strip, "square", frame, frame_core)
              for quad in strips]

    def strap_band(start, end, start_edge, end_edge, start_cut, end_cut, paint):
        return band(lambda offset, half: strap(start, end, offset, half, start_edge, end_edge, start_cut, end_cut),
                    paint, diamond, diamond_core)

    # The diamond's sides, from the edges' midpoints (the edges' normals there pointing into the cell), cut at the frame
    midpoints = [(0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)]
    inward = [(0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0)]
    for k in range(4):
        n = (k + 1) % 4
        pieces += strap_band(midpoints[k], midpoints[n], inward[k], inward[n], inner, inner, "diamond")
    # The crossings in the gutters, at the bottom midpoint (along x, "/" on top) and the left one (along y, "\" on top),
    # out to reach either side of the cell's edge: the line on top, then the one below in two pieces, from the one on
    # top (its normal pointing to them) to the gutter's sides
    r = reach
    pieces += strap_band((0.5 - r, -r), (0.5 + r, r), (0.0, 1.0), (0.0, -1.0), 0.0, 0.0, "diamond")
    pieces += strap_band((0.5, 0.0), (0.5 - r, r), (-1.0, 1.0), (0.0, -1.0), under, 0.0, "diamond")
    pieces += strap_band((0.5, 0.0), (0.5 + r, -r), (1.0, -1.0), (0.0, 1.0), under, 0.0, "diamond_below")
    pieces += strap_band((-r, 0.5 + r), (r, 0.5 - r), (1.0, 0.0), (-1.0, 0.0), 0.0, 0.0, "diamond")
    pieces += strap_band((0.0, 0.5), (r, 0.5 + r), (1.0, 1.0), (-1.0, 0.0), under, 0.0, "diamond")
    pieces += strap_band((0.0, 0.5), (-r, 0.5 - r), (-1.0, -1.0), (1.0, 0.0), under, 0.0, "diamond_left")
    return pieces
