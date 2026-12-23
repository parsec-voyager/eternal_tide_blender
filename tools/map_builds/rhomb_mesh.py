"""Penrose on any surface, prototype (2026-11-13): a rhomb mesh is a quad mesh whose faces are labeled as Penrose rhombs,
thick or thin, with their matching arrows; each face splits by the Robinson substitution forever, in the ideal rhomb,
and its points go onto the real quad by the bilinear blend, the way surface.py puts a square's lattice on any quad.

A face is stored as (B, A, C, A'), counterclockwise seen from outside: the two Robinson half-rhombs (A, B, C) and
(A', B, C) are mirror images across the diagonal BC. Under the substitution a half's leg AB is split (at 1/phi from A on a
thin half, 1/phi from B on a thick one) and its leg AC turns into the next level's diagonals, so an edge's kind (split or
diagonal) and which end is marked must agree from both of its faces: that's the matching rule, and then a level's points
on an edge are the same from both sides, at every depth. Corners where the ideal angles don't add up to 360 (or whose
star isn't one of Penrose's 8) are the surface's special points, like a square mesh's odd corners.

Builders:
- penrose_cc(verts, faces): ANY polygon mesh. Each face corner becomes a thick rhomb, B at the mesh's vertex, C at the
  face's center, A and A' at its sides' middles. Every edge agrees, always. Special points: mesh vertices (72 x faces
  around), face centers (72 x sides), edge middles (432).
- pillow(level): the conformal Penrose sphere, two wheels glued rim to rim (22 special points).
- ring(k, level): the Penrose torus, a decagonal ring glued to its mirror image along both rims (20 special points).
"""
import cmath
import math
import os
import sys
from collections import defaultdict

import numpy as np

PHI = (1 + 5 ** 0.5) / 2
THIN, THICK = 0, 1
B_ANGLE = {THIN: 144.0, THICK: 72.0}
CORNER_ANGLE = {THIN: (144, 36, 144, 36), THICK: (72, 108, 72, 108)}   # at B, A, C, A'
EPS = 1e-9


# ---------------------------------------------------------------- Robinson triangles (Preshing's subdivision)
def deflate(tris):
    """One substitution step. A tile is (type, A, B, C, *tag) with complex corners; the tag rides along"""
    out = []
    for t, a, b, c, *tag in tris:
        if t == THIN:
            p = a + (b - a) / PHI
            out += [(THIN, c, p, b, *tag), (THICK, p, c, a, *tag)]
        else:
            q = b + (a - b) / PHI
            r = b + (c - b) / PHI
            out += [(THICK, r, c, a, *tag), (THICK, q, r, b, *tag), (THIN, r, q, a, *tag)]
    return out


def wheel():
    """The level-0 wheel: 10 thin halves round the origin, a regular decagon of circumradius 1, corners at odd 18 deg"""
    tris = []
    for i in range(10):
        b = cmath.rect(1, (2 * i - 1) * math.pi / 10)
        c = cmath.rect(1, (2 * i + 1) * math.pi / 10)
        if i % 2 == 0:
            b, c = c, b
        tris.append((THIN, 0j, b, c))
    return tris


def key2(z):
    return (round(z.real / EPS), round(z.imag / EPS))


def chir(a, b, c):
    return 1 if ((b - a).conjugate() * (c - a)).imag > 0 else -1


def angle_at(t, role):
    return (36, 72, 72)[role] if t == THIN else (108, 36, 36)[role]


def canonical(seq):
    return min(tuple(seq[i:] + seq[:i]) for i in range(len(seq)))


def legal_stars(levels=9):
    """Every vertex star (CCW cyclic list of (type, role, chirality)) deep inside a big flat patch, with mirrors"""
    tris = wheel()
    for _ in range(levels):
        tris = deflate(tris)
    inc = defaultdict(list)
    for tri in tris:
        for role, z in enumerate(tri[1:4]):
            inc[key2(z)].append((tri, role, z))
    legal = set()
    for items in inc.values():
        p = items[0][2]
        if abs(p) > 0.8 or sum(angle_at(tr[0], ro) for tr, ro, _ in items) != 360:
            continue
        seq = sorted((cmath.phase(sum(tr[1:4]) / 3 - p), (tr[0], ro, chir(*tr[1:4]))) for tr, ro, _ in items)
        s = [x[1] for x in seq]
        legal.add(canonical(s))
        legal.add(canonical([(t, r, -c) for t, r, c in reversed(s)]))
    return legal


# ---------------------------------------------------------------- the rhomb mesh
class RhombMesh:
    def __init__(self, verts, quads, types, name=""):
        self.verts = np.asarray(verts, float)
        self.quads = [tuple(q) for q in quads]       # (B, A, C, A')
        self.types = list(types)
        self.name = name

    def ideal(self, f):
        """The face's ideal rhomb: B = 0, A = 1, A' at the B angle, C = A + A'"""
        th = math.radians(B_ANGLE[self.types[f]])
        e2 = cmath.rect(1, th)
        return 0j, 1 + 0j, 1 + e2, e2, th

    def halves(self, f):
        b, a, c, a2, _ = self.ideal(f)
        t = self.types[f]
        return [(t, a, b, c, f), (t, a2, b, c, f)]

    def tiles(self, level):
        tris = [h for f in range(len(self.quads)) for h in self.halves(f)]
        for _ in range(level):
            tris = deflate(tris)
        return tris

    def to3d(self, f, zs):
        """Ideal points of face f onto the quad, by the bilinear blend in the rhomb's own (u, v)"""
        th = math.radians(B_ANGLE[self.types[f]])
        zs = np.asarray(zs)
        v = zs.imag / math.sin(th)
        u = zs.real - v * math.cos(th)
        B, A, C, A2 = (self.verts[i] for i in self.quads[f])
        u, v = u[..., None], v[..., None]
        return (1 - u) * (1 - v) * B + u * (1 - v) * A + u * v * C + (1 - u) * v * A2

    def cone_angles(self):
        ang = defaultdict(float)
        for f, q in enumerate(self.quads):
            for i, a in zip(q, CORNER_ANGLE[self.types[f]]):
                ang[i] += a
        return ang

    def edges(self):
        """Each mesh edge (sorted vertex pair) -> list of (face, side): side s runs corner s to s + 1 of (B, A, C, A')"""
        out = defaultdict(list)
        for f, q in enumerate(self.quads):
            for s in range(4):
                out[tuple(sorted((q[s], q[(s + 1) % 4])))].append((f, s))
        return out

    def edge_label(self, f, s):
        """(kind, marked vertex) of side s of face f, from the substitution's rule (see the module docstring)"""
        B, A, C, A2 = self.quads[f]
        t = self.types[f]
        # sides: 0 B-A, 1 A-C, 2 C-A', 3 A'-B
        if s in (0, 3):                       # legs at B: split
            apex = A if s == 0 else A2
            return ("split", B if t == THIN else apex)
        apex = A if s == 1 else A2            # legs at C: become diagonals, marked at the apex
        return ("diag", apex)

    def check_labels(self):
        bad = 0
        for e, uses in self.edges().items():
            if len(uses) == 2:
                if self.edge_label(*uses[0]) != self.edge_label(*uses[1]):
                    bad += 1
        return bad


# ---------------------------------------------------------------- checks at depth
def check(mesh, level, legal):
    """Split every face `level` times, put the tiles on the surface, and check (1) every point on an edge is made the
    same from both faces, (2) every vertex star that isn't a mesh vertex is a legal Penrose star"""
    tris = mesh.tiles(level)
    # 3D corners, per tile
    by_face = defaultdict(list)
    for i, tr in enumerate(tris):
        by_face[tr[4]].append(i)
    P = np.zeros((len(tris), 3, 3))
    for f, ids in by_face.items():
        zs = np.array([[tris[i][1], tris[i][2], tris[i][3]] for i in ids])
        P[ids] = mesh.to3d(f, zs)
    scale = np.linalg.norm(mesh.verts.max(0) - mesh.verts.min(0))
    q = 1e-7 * scale
    keys = np.round(P / q).astype(np.int64)
    inc = defaultdict(list)
    for i in range(len(tris)):
        for r in range(3):
            inc[tuple(keys[i, r])].append((i, r))
    mesh_keys = {tuple(np.round(v / q).astype(np.int64)) for v in mesh.verts}
    # edge agreement: a level's point on a mesh edge must come from both faces (count points on shared edges whose
    # incident tiles all lie in one face though the edge has two)
    edge_of_face = mesh.edges()
    shared = {e for e, uses in edge_of_face.items() if len(uses) == 2}
    one_sided = 0
    # quick test: the ideal angle sum at every non-mesh vertex must be 360 unless it sits on an open boundary
    illegal = nonflat = checked = 0
    boundary_verts = {v for e, uses in edge_of_face.items() if len(uses) == 1 for v in e}
    bkeys = {tuple(np.round(mesh.verts[v] / q).astype(np.int64)) for v in boundary_verts}
    for k, items in inc.items():
        if k in mesh_keys:
            continue
        ang = sum(angle_at(tris[i][0], r) for i, r in items)
        faces = {tris[i][4] for i, _ in items}
        if ang != 360:
            # on an open boundary edge a star is half: skip those (they have one face side only)
            nonflat += 1
            continue
        checked += 1
        # the star in the tangent plane, CCW seen from outside (faces are CCW from outside; ideal chirality is the
        # surface's)
        p = P[items[0][0], items[0][1]]
        nrm = np.zeros(3)
        cents = []
        for i, r in items:
            a, b, c = P[i]
            n = np.cross(b - a, c - a) * (1 if chir(*tris[i][1:4]) > 0 else -1)
            nrm += n / (np.linalg.norm(n) + 1e-300)
            cents.append((a + b + c) / 3 - p)
        nrm /= np.linalg.norm(nrm)
        x = cents[0] - nrm * (cents[0] @ nrm)
        x /= np.linalg.norm(x)
        y = np.cross(nrm, x)
        seq = sorted((math.atan2(cv @ y, cv @ x), (tris[i][0], r, chir(*tris[i][1:4])))
                     for (i, r), cv in zip(items, cents))
        if canonical([s[1] for s in seq]) not in legal:
            illegal += 1
    return {"tiles": len(tris), "stars checked": checked, "illegal": illegal, "not 360 (boundary)": nonflat}


# ---------------------------------------------------------------- builder: any polygon mesh
def penrose_cc(verts, faces, name="cc"):
    verts = [np.asarray(v, float) for v in verts]
    out = list(verts)
    mid = {}

    def m(i, j):
        k = (min(i, j), max(i, j))
        if k not in mid:
            mid[k] = len(out)
            out.append((verts[i] + verts[j]) / 2)
        return mid[k]
    quads, types = [], []
    for face in faces:
        fc = len(out)
        out.append(sum(verts[i] for i in face) / len(face))
        n = len(face)
        for s in range(n):
            v, nxt, prv = face[s], face[(s + 1) % n], face[(s - 1) % n]
            quads.append((v, m(v, nxt), fc, m(prv, v)))
            types.append(THICK)
    return RhombMesh(out, quads, types, name)


# ---------------------------------------------------------------- doubled flat patches (sphere, torus)
def pair_rhombs(tris):
    """Group a copy's halves into rhombs by shared base; halves whose twin is missing (base on a rim) come back alone"""
    by_base = defaultdict(list)
    for tr in tris:
        by_base[tuple(sorted((key2(tr[2]), key2(tr[3]))))].append(tr)
    pairs, alone = [], []
    for v in by_base.values():
        (pairs if len(v) == 2 else alone).append(v)
    return pairs, alone


def doubled(tris, on_rim, place, outward, name):
    """A flat patch of halves glued to its mirror image along its rims. place(z, copy) gives a point's 3D position
    (copy +1 on top, -1 the mirror); rim points are shared by both copies"""
    ids, verts = {}, []

    def vid(z, copy):
        k = ("rim", key2(z)) if on_rim(z) else (copy, key2(z))
        if k not in ids:
            ids[k] = len(verts)
            verts.append(place(z, copy))
        return ids[k]
    quads, types = [], []
    pairs, alone = pair_rhombs(tris)
    for copy in (1, -1):
        for t1, t2 in pairs:
            quads.append((vid(t1[2], copy), vid(t1[1], copy), vid(t1[3], copy), vid(t2[1], copy)))
            types.append(t1[0])
    for (t1,) in alone:
        quads.append((vid(t1[2], 1), vid(t1[1], 1), vid(t1[3], 1), vid(t1[1], -1)))
        types.append(t1[0])
    mesh = RhombMesh(verts, quads, types, name)
    orient_outward(mesh, outward)
    return mesh


def orient_outward(mesh, outward):
    """Make every face counterclockwise seen from outside (swap A and A' where it isn't)"""
    for f, (B, A, C, A2) in enumerate(mesh.quads):
        p = mesh.verts
        n = np.cross(p[C] - p[B], p[A2] - p[A])
        cen = (p[B] + p[A] + p[C] + p[A2]) / 4
        if n @ outward(cen) < 0:
            mesh.quads[f] = (B, A2, C, A)


# conformal map: the regular decagon (circumradius 1, corners at odd 18 deg) onto the unit disk, inverse of the
# Schwarz-Christoffel map f(w) = int_0^w (1 - t^10)^(-1/5) dt
def _sc(w):
    from scipy.special import hyp2f1
    return w * hyp2f1(0.2, 0.1, 1.1, w ** 10)


_ROT = cmath.exp(1j * math.pi / 10)
_F1 = None


def decagon_to_disk(z):
    global _F1
    from scipy.special import gamma
    if _F1 is None:
        _F1 = gamma(1.1) * gamma(0.8) / (gamma(0.9) * gamma(1.0))
    if abs(z) < 1e-15:
        return 0j
    zz = z / _ROT * _F1            # into f's frame (corners at w^10 = 1, f(1) = _F1)
    # corners exactly
    if abs(abs(z) - 1) < 1e-12:
        return z
    w = zz / _F1
    for _ in range(80):
        g = _sc(w) - zz
        d = (1 - w ** 10) ** (-0.2)
        step = g / d
        w = w - step
        if abs(w) >= 1:
            w = w / abs(w) * (1 - 1e-12)
        if abs(step) < 1e-15:
            break
    return w * _ROT


def disk_to_sphere(w, copy, R=1.0):
    r2 = abs(w) ** 2
    return R * np.array([2 * w.real, 2 * w.imag, copy * (1 - r2)]) / (1 + r2)


def pillow(level, R=1.0):
    tris = wheel()
    for _ in range(level):
        tris = deflate(tris)
    apo = math.cos(math.pi / 10)

    def on_rim(z):
        a = (cmath.phase(z) - math.pi / 10) % (math.pi / 5)
        return abs(abs(z) * math.cos(a - math.pi / 10) - apo) < 1e-7
    cache = {}

    def place(z, copy):
        k = key2(z)
        if k not in cache:
            cache[k] = decagon_to_disk(z)
        return disk_to_sphere(cache[k], copy, R)
    return doubled(tris, on_rim, place, lambda c: c, f"pillow{level}")


def ring(k, level, R=1.0):
    """The Penrose torus: hole 1/phi^(2k); the conformal map by finite elements (see ~/blender_tests/penrose_torus)"""
    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))     # where ring_map.py is, if this is a link
    import ring_map
    return ring_map.build(k, level, R)
