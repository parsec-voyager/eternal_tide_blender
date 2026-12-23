"""The Penrose torus as a rhomb mesh: the decagonal ring (hole 1/phi^(2k)) glued to its mirror image along both rims,
its points put on a torus of revolution by the conformal map (finite elements: u harmonic between the rims, the angle
harmonic in each 36 deg sector between the corner rays), the torus's tube sized so the map is conformal"""
import cmath
import math
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import rhomb_mesh as RM


def convex_hole(tris):
    """The central corona, grown until its outline is convex: a regular decagon here"""
    hole = [t for t in tris if any(abs(z) < 1e-9 for z in t[1:4])]
    while True:
        hk = {id(t) for t in hole}
        rest = [t for t in tris if id(t) not in hk]
        inc = defaultdict(float)
        for t in rest:
            for role, z in enumerate(t[1:4]):
                inc[RM.key2(z)] += RM.angle_at(t[0], role)
        hv = {RM.key2(z) for t in hole for z in t[1:4]}
        bad = {k for k in hv if 0 < inc.get(k, 0) < 180}
        if not bad:
            return hole, rest
        hole = hole + [t for t in rest if any(RM.key2(z) in bad for z in t[1:4])]


def laplacian(P, T):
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
    free = ~fixed
    x = values.copy()
    x[free] = spl.spsolve(L[free][:, free].tocsc(), -L[free][:, fixed] @ values[fixed])
    return x


def on_decagon(z, R):
    a = (cmath.phase(z) - math.pi / 10) % (math.pi / 5)
    return abs(abs(z) * math.cos(a - math.pi / 10) - R * math.cos(math.pi / 10)) < 1e-7


def conformal_map(annulus, Ri, fine_tris=40000):
    fine = annulus
    while len(fine) < fine_tris:
        fine = RM.deflate(fine)
    ids, pts, T = {}, [], []
    for t in fine:
        row = []
        for z in t[1:4]:
            k = RM.key2(z)
            if k not in ids:
                ids[k] = len(pts)
                pts.append(z)
            row.append(ids[k])
        T.append(row)
    Z = np.array(pts)
    T = np.array(T)
    P = np.stack([Z.real, Z.imag], 1)
    L = laplacian(P, T)
    outer = np.array([on_decagon(z, 1.0) for z in Z])
    inner = np.array([on_decagon(z, Ri) for z in Z])
    u = dirichlet(L, outer | inner, np.where(inner, 1.0, 0.0))
    M = 2 * math.pi / (u @ (L @ u))
    ang = np.angle(Z)
    theta = np.zeros(len(Z))
    cen = P[T].mean(1)
    cang = np.arctan2(cen[:, 1], cen[:, 0])
    for j in range(10):
        lo = math.pi / 10 + j * math.pi / 5
        Ts = T[(cang - lo) % (2 * math.pi) < math.pi / 5]
        nodes = np.unique(Ts)
        rel = (ang[nodes] - lo + 1e-9) % (2 * math.pi) - 1e-9
        on_lo, on_hi = np.abs(rel) < 1e-7, np.abs(rel - math.pi / 5) < 1e-7
        loc = np.full(len(Z), -1)
        loc[nodes] = np.arange(len(nodes))
        Ls = laplacian(P[nodes], loc[Ts])
        v = dirichlet(Ls, on_lo | on_hi, np.where(on_hi, math.pi / 5, 0.0))
        theta[nodes] = v + lo
    return ids, M * u, theta, M


def build(k, level, R=1.0):
    m = 2 * k + 1
    tris = RM.wheel()
    for _ in range(m):
        tris = RM.deflate(tris)
    hole, annulus = convex_hole(tris)
    Ri = max(abs(z) for t in hole for z in t[1:4])
    coarse = annulus
    for _ in range(level):
        coarse = RM.deflate(coarse)
    ids, s, theta, M = conformal_map(annulus, Ri)
    q = M / math.pi
    r = R * q / math.sqrt(1 + q * q)
    kk = math.sqrt((R + r) / (R - r))
    c = math.sqrt(R * R - r * r) / (2 * r)

    def place(z, copy):
        i = ids[RM.key2(z)]
        ph = copy * 2 * math.atan2(kk * math.sin(s[i] * c), math.cos(s[i] * c))
        th = theta[i]
        return np.array([(R + r * math.cos(ph)) * math.cos(th), (R + r * math.cos(ph)) * math.sin(th), r * math.sin(ph)])

    def on_rim(z):
        return on_decagon(z, 1.0) or on_decagon(z, Ri)

    def outward(cpt):
        ring = np.array([cpt[0], cpt[1], 0.0])
        return cpt - ring / np.linalg.norm(ring) * R
    mesh = RM.doubled(coarse, on_rim, place, outward, f"ring{k}_{level}")
    mesh.torus = (R, r, q)
    return mesh
