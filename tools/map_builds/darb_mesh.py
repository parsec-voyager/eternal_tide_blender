"""Darb-i Imam on a surface, the meshes (2026-11-21, phase 3 of the engine plan): a mesh whose faces are pieces of girih
tiles, each corner labeled with its exact place in the tiling's plane and each face with its tile (surface_substitution.py's
second labeling: IDEAL corners, TILE faces). Every girih tile edge is a mirror line of everything drawn across it at
every depth (scratchpad darb_mirror.py, 2026-11-21), so girih tiles glued edge to edge in any way join seamlessly.

- sphere: the Darb pillow. A big decagon cut once by the rule (211 tiles), glued rim to rim to its mirror image, mapped
  onto the sphere conformally (rhomb_mesh.py's decagon -> disk Schwarz-Christoffel map, then stereographic): 10 special
  points at the big decagon's corners (288 degrees).
- torus: the Darb torus (2026-11-23), the Penrose torus's construction (~/blender_tests/penrose_torus): the big
  decagon's children without the middle one (concentric, turned the same, 1/LAMBDA its size: the only hole among the
  children with a decagon's rim; any bigger central patch puts 30 to 90 special points on the inner rim), glued to its
  mirror image along both rims: 10 special points on the outer equator (288 degrees) and 10 on the inner (432). Put on
  a torus of revolution by the annulus's conformal map (conformal_ring(), finite elements), the tube sized so the map
  is conformal: r/R = 0.56, and the tiles on the inner equator ~2.4 times the outer ones' size (the Penrose torus's
  hole is 1/phi^2 of its rim: 1.4 times).

Each tile is cut into triangles whose first side is one of its edges (the engine's frame wants a unit first side):
a decagon from its middle, a hexagon from its first corner, a bowtie's two trapezoids each from theirs.

    ~/blender_tests/penrose_surface/venv/bin/python tools/map_builds/darb_mesh.py sphere|torus
    -> ~/blender_tests/darb_surface/darb_sphere.json, darb_torus.json
"""
import cmath
import importlib
import json
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))     # tools/map_builds, through a link to this script too
OUT = os.path.expanduser("~/blender_tests/darb_surface")        # beside the maps built from it
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "eternal_return")
package = types.ModuleType("er")
package.__path__ = [REPO]
sys.modules["er"] = package
D = importlib.import_module("er.darb_imam")
R = D.RING
sys.path.insert(0, HERE)
import rhomb_mesh as RM


def conj(z):
    """Complex conjugate in Z[zeta_10]"""
    out = (z[0], 0, 0, 0)
    for j in (1, 2, 3):
        out = R.add(out, R.scale(R.power(R.n - j), z[j]))
    return R.tidy(out)


def as_complex(z):
    x, y = R.xy_float(z)
    return complex(x, y)


def tile_of(points):
    """The canonical darb_imam tile whose corners are the set points (ring points)"""
    want = set(points)
    for kind in D.KINDS:
        if len(D.PROTOTILE[kind]) != len(points):
            continue
        for rot in range(R.n):
            for p in points:
                if set(R.tidy(v) for v in D.vertices(kind, rot, p)) == want:
                    k, r, m, tau = D.canonical(kind, rot, p)
                    return k, r, m, R.tidy(tau)
    raise ValueError("no tile has these corners")


def triangles(tile):
    """The tile as triangles of ring points, counterclockwise, each one's first side an edge of the tile"""
    kind = tile[0]
    v = [R.tidy(p) for p in D.vertices(kind, tile[1], tile[3])]
    if kind == D.DECAGON:
        # A decagon turned 0 has its middle phi along from its place (darb_imam.start_tile()), and turns only by 0
        middle = R.tidy(R.add(tile[3], R.rot(D.PHI, tile[1])))
        assert abs(as_complex(middle) - sum(as_complex(p) for p in v) / 10) < 1e-9
        return [(v[i], v[(i + 1) % 10], middle) for i in range(10)]
    if kind == D.HEXAGON:
        return [(v[0], v[1], v[2])] + [(v[i], v[i + 1], v[0]) for i in range(2, 5)]
    # bowtie: its trapezoids (0, 1, 2, 5) and (2, 3, 4, 5) (darb_imam.pieces()), each as two triangles
    return [(v[0], v[1], v[2]), (v[5], v[0], v[2]), (v[2], v[3], v[4]), (v[4], v[5], v[2])]


def area2(a, b, c):
    a, b, c = as_complex(a), as_complex(b), as_complex(c)
    return ((b - a).conjugate() * (c - a)).imag


class Patch:
    """The big decagon's children, as triangles inside it (triangles()), in the plane: std() takes a ring point to the
    standard decagon's frame (middle 0, circumradius 1, corners at odd multiples of 18 degrees)"""

    def __init__(self):
        big = (D.DECAGON, 0, False, R.zero)
        self.children = [(k, r, m, R.tidy(t)) for k, r, m, t in D.children(big)]
        self.big_v = [as_complex(R.mul(p, D.LAMBDA)) for p in D.PROTOTILE[D.DECAGON]]
        self.center = sum(self.big_v) / 10
        self.radius = abs(self.big_v[0] - self.center)
        # The standard decagon's corners are at odd multiples of 18 degrees: turn ours onto it
        a0 = cmath.phase(self.big_v[0] - self.center)
        self.turn = cmath.exp(1j * (math.radians(18) - a0))
        for p in self.big_v:
            q = self.std_c(p)
            k = (cmath.phase(q) - math.radians(18)) / math.radians(36)
            assert abs(k - round(k)) < 1e-9 and abs(abs(q) - 1) < 1e-12

    def std_c(self, c):
        return (c - self.center) / self.radius * self.turn

    def std(self, z):
        return self.std_c(as_complex(z))

    def on_decagon(self, z, size=1.0):
        """Whether ring point z is on the standard decagon's rim scaled by size"""
        w = self.std(z)
        a = (cmath.phase(w) - math.pi / 10) % (math.pi / 5)
        return abs(abs(w) * math.cos(a - math.pi / 10) - size * math.cos(math.pi / 10)) < 1e-9

    def middle_tile(self, tile):
        return sum(self.std(p) for p in D.vertices(tile[0], tile[1], tile[3])) / len(D.PROTOTILE[tile[0]])

    def pieces(self, keep=lambda tile: True):
        """(tile, its triangles inside the big decagon) for the children keep() keeps. The children straddle the big
        decagon's edges (a decagon on each edge's middle, a hexagon by each end), each cut by the edge along a mirror
        line of its own, which its triangles' fan splits along: only the triangles inside are the patch's (their faces
        still carry the whole tile, drawn cut to them)"""
        big_v = self.big_v
        inside = lambda t: all(((b - a).conjugate() * (sum(as_complex(p) for p in t) / 3 - a)).imag > 1e-9
                               for a, b in zip(big_v, big_v[1:] + big_v[:1]))
        out = []
        for tile in self.children:
            if not keep(tile):
                continue
            tris = triangles(tile)
            assert abs(sum(area2(*t) for t in tris) / 2 - {0: 7.6942, 1: 2.1266, 2: 1.3143}[tile[0]]) < 1e-3, tile
            out.append((tile, [t for t in tris if inside(t)]))
        return out


def doubled(pieces, on_rim, place, outward):
    """The patch's triangles glued to their mirror image along the rim: the top copy as it is, the mirror copy
    reflected (conj maps the big decagon onto itself), its loops turned around so they're counterclockwise there too,
    first sides still tile edges. place(z, copy) puts ring point z of copy (1 top, -1 mirror) in space; points on_rim
    are both copies'; outward(point) is a direction off the surface there (to check each face's turn)"""
    verts, ids = [], {}

    def vid(z, copy):
        key = ("rim", z) if on_rim(z) else (copy, z)
        if key not in ids:
            ids[key] = len(verts)
            verts.append([float(c) for c in place(z, copy)])
        return ids[key]
    faces, ideal, tiles, kinds = [], [], [], []
    for tile, tris in pieces:
        mirrored = tile_of([conj(p) for p in D.vertices(tile[0], tile[1], tile[3])])
        for t in tris:
            assert area2(*t) > 0
            assert R.tidy(R.sub(t[1], t[0])) in [R.power(k) for k in range(R.n)]
            for copy, loop, labels, label_tile in ((1, t, t, tile),
                                                   (-1, (t[1], t[0], t[2]), [conj(p) for p in (t[1], t[0], t[2])],
                                                    mirrored)):
                faces.append([vid(z, copy) for z in loop])
                ideal.append([list(z) for z in labels])
                tiles.append([label_tile[0], label_tile[1], int(label_tile[2]), *label_tile[3]])
                kinds.append(tile[0])
    verts = np.array(verts)
    # Counterclockwise seen from outside, every face
    bad = []
    for f in faces:
        p = verts[f]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        bad.append(bool(n @ outward(p.mean(axis=0)) <= 0))
    print("inward: top", sum(bad[0::2]), "of", len(bad) // 2, ", mirror", sum(bad[1::2]))
    assert not any(bad), "faces turned inward"
    return {"verts": verts.tolist(), "faces": faces, "ideal": ideal, "tiles": tiles, "kinds": kinds}, ids


def patch_area(pieces):
    return sum(area2(*t) for _tile, tris in pieces for t in tris) / 2


def polygon_area(v):
    return sum(((b - v[0]).conjugate() * (c - v[0])).imag for b, c in zip(v[1:], v[2:])) / 2


def sphere():
    patch = Patch()
    pieces = patch.pieces()
    big_area = polygon_area(patch.big_v)
    assert abs(patch_area(pieces) - big_area) < 1e-6 * big_area, (patch_area(pieces), big_area)
    disk = {}

    def place(z, copy):
        if z not in disk:
            disk[z] = RM.decagon_to_disk(patch.std(z))
        return RM.disk_to_sphere(disk[z], copy, 16.0)
    data, ids = doubled(pieces, patch.on_decagon, place, lambda p: p)
    # The special points: the big decagon's corners (shared by both copies)
    data["cones"] = sorted(ids[("rim", R.tidy(R.mul(p, D.LAMBDA)))] for p in D.PROTOTILE[D.DECAGON])
    return data


def laplacian(P, T):
    """The cotangent Laplacian of triangles T on points P (2D)"""
    import scipy.sparse as sp
    I, J, V = [], [], []
    for k in range(3):
        i, j, l = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        a, b = P[i] - P[l], P[j] - P[l]
        w = 0.5 * (a * b).sum(1) / np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        I += [i, j, i, j]
        J += [j, i, i, j]
        V += [-w, -w, w, w]
    n = len(P)
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))


def dirichlet(L, fixed, values):
    import scipy.sparse.linalg as spl
    free = ~fixed
    x = values.copy()
    x[free] = spl.spsolve(L[free][:, free].tocsc(), -L[free][:, fixed] @ values[fixed])
    return x


def conformal_ring(rho, n_s=160, n_t=480):
    """The conformal map of the decagonal annulus between the standard decagon (circumradius 1) and the same decagon
    scaled by rho onto a cylinder, w = s + i theta: s = 0 on the outer rim, M on the inner, theta the angle. By finite
    elements on one 36 degree sector between the corner rays at -18 and 18 degrees (both are mirror lines of the whole:
    s has no flow across them, theta is fixed on them; s is fixed on the rims, theta has no flow across them), on a grid
    of trapezoids k C(a): a along the sector's outer edge's chord C, k from rho to 1 in a geometric progression (cells
    about square in the log scale the map has). Returns (M, map(w) -> (s, theta)) for points of the annulus."""
    e0, e1 = cmath.exp(-1j * math.pi / 10), cmath.exp(1j * math.pi / 10)
    a = np.linspace(0.0, 1.0, n_s + 1)
    k = rho ** (1.0 - np.linspace(0.0, 1.0, n_t + 1))
    chord = (1 - a) * e0 + a * e1
    Z = (k[:, None] * chord[None, :]).ravel()              # node (it, ia) at it * (n_s + 1) + ia
    P = np.stack([Z.real, Z.imag], 1)
    node = lambda it, ia: it * (n_s + 1) + ia
    T = []
    for it in range(n_t):
        for ia in range(n_s):
            p, q, r_, s_ = node(it, ia), node(it, ia + 1), node(it + 1, ia + 1), node(it + 1, ia)
            T += [(p, q, r_), (p, r_, s_)]
    T = np.array(T)
    L = laplacian(P, T)
    it_of = np.repeat(np.arange(n_t + 1), n_s + 1)
    ia_of = np.tile(np.arange(n_s + 1), n_t + 1)
    inner, outer = it_of == 0, it_of == n_t
    u = dirichlet(L, inner | outer, np.where(inner, 1.0, 0.0))
    # Energy of the whole annulus: ten sectors
    M = 2 * math.pi / (10 * (u @ (L @ u)))
    lo, hi = ia_of == 0, ia_of == n_s
    theta = dirichlet(L, lo | hi, np.where(hi, math.pi / 5, 0.0)) - math.pi / 10
    S = (M * u).reshape(n_t + 1, n_s + 1)
    TH = theta.reshape(n_t + 1, n_s + 1)

    def at(w):
        j = math.floor((cmath.phase(w) + math.pi / 10) / (math.pi / 5))
        turn = cmath.exp(-1j * j * math.pi / 5)
        x = w * turn                                     # into the sector between -18 and 18 degrees
        # where the ray through x meets the chord, and how far out x is along it
        d = x / abs(x)
        # solve (1 - a) e0 + a e1 = lam d for a
        m = np.array([[(e1 - e0).real, -d.real], [(e1 - e0).imag, -d.imag]])
        aa, lam = np.linalg.solve(m, [-e0.real, -e0.imag])
        aa = min(max(aa, 0.0), 1.0)
        kk = min(max(abs(x) / lam, rho), 1.0)
        fa = aa * n_s
        ft = (1.0 - math.log(kk) / math.log(rho)) * n_t
        ia, it = min(int(fa), n_s - 1), min(int(ft), n_t - 1)
        ga, gt = fa - ia, ft - it
        bil = lambda F: ((1 - ga) * (1 - gt) * F[it, ia] + ga * (1 - gt) * F[it, ia + 1] + ga * gt * F[it + 1, ia + 1]
                         + (1 - ga) * gt * F[it + 1, ia])
        return bil(S), bil(TH) + j * math.pi / 5
    return M, at


def torus(R_ring=40.0):
    patch = Patch()
    middle = [t for t in patch.children if t[0] == D.DECAGON and abs(patch.middle_tile(t)) < 1e-9]
    assert len(middle) == 1
    middle = middle[0]
    hole = [patch.std(p) for p in D.vertices(middle[0], middle[1], middle[3])]
    rho = abs(hole[0])
    assert all(abs(abs(w) - rho) < 1e-12 for w in hole) and abs(rho * D.LOOP - 1) < 1e-9, rho
    # turned as the big decagon: corners on the same rays
    for w in hole:
        kk = (cmath.phase(w) - math.radians(18)) / math.radians(36)
        assert abs(kk - round(kk)) < 1e-9
    pieces = patch.pieces(lambda tile: tile != middle)
    ring_area = polygon_area(patch.big_v) * (1 - rho ** 2)
    assert abs(patch_area(pieces) - ring_area) < 1e-6 * ring_area, (patch_area(pieces), ring_area)
    M, at = conformal_ring(rho)
    q = M / math.pi
    r = R_ring * q / math.sqrt(1 + q * q)
    kk = math.sqrt((R_ring + r) / (R_ring - r))
    c = math.sqrt(R_ring * R_ring - r * r) / (2 * r)
    print(f"torus: hole {rho:.4f} of the rim, modulus M {M:.4f} (a round ring's {-math.log(rho):.4f}), "
          f"q {q:.4f}, r/R {r / R_ring:.4f}")
    cache = {}

    def place(z, copy):
        if z not in cache:
            cache[z] = at(patch.std(z))
        s, th = cache[z]
        ph = copy * 2 * math.atan2(kk * math.sin(s * c), math.cos(s * c))
        return np.array([(R_ring + r * math.cos(ph)) * math.cos(th), (R_ring + r * math.cos(ph)) * math.sin(th),
                         r * math.sin(ph)])

    def on_rim(z):
        return patch.on_decagon(z) or patch.on_decagon(z, rho)

    def outward(p):
        ring = np.array([p[0], p[1], 0.0])
        return p - ring / np.linalg.norm(ring) * R_ring
    data, ids = doubled(pieces, on_rim, place, outward)
    corners = [R.tidy(R.mul(p, D.LAMBDA)) for p in D.PROTOTILE[D.DECAGON]]
    inner = [R.tidy(p) for p in D.vertices(middle[0], middle[1], middle[3])]
    data["cones"] = sorted(ids[("rim", z)] for z in corners + inner)
    data["torus"] = {"R": R_ring, "r": r, "q": q, "M": M}
    tile_sizes(data)
    return data


def tile_sizes(data):
    """How the faces' sizes vary: each face's area over its ideal area, as a length scale"""
    v = np.array(data["verts"])
    scale = []
    for f, z in zip(data["faces"], data["ideal"]):
        p = v[f]
        area = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) / 2
        ideal = area2(*[tuple(c) for c in z]) / 2
        scale.append(math.sqrt(area / ideal))
    scale = np.array(scale)
    med = np.median(scale)
    print(f"tile size: median {med:.3f}, 5-95% {np.percentile(scale, 5) / med:.2f}..{np.percentile(scale, 95) / med:.2f}"
          f", min..max {scale.min() / med:.2f}..{scale.max() / med:.2f} of the median")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "sphere"
    data = {"sphere": sphere, "torus": torus}[name]()
    with open(os.path.join(OUT, f"darb_{name}.json"), "w") as f:
        json.dump(data, f)
    print(f"darb_{name}.json: {len(data['verts'])} vertices, {len(data['faces'])} faces, {len(data['cones'])} special")
