"""An endless substitution plane's mesh (2026-11-23, phase 5 step 2): a Penrose or Darb-i Imam universe made up LEVELS
levels above the drone, its top tile as a labeled mesh (surface_substitution.py's general labeling: IDEAL corners, TILE
faces), and the drone's place in it as a surface.py anchor.

The universe is built as substitution.py's start() builds the plane's: from the rule's start tile, which holds O (the
drone's place), random parents (seeded), each with O inside what it decides; of those, only parents none of whose bars
comes within SIGHT tiles of O (substitution.shows()), so no made-up level ever puts a bar under the drone. The top tile is
moved to the ideal plane's origin (its place 0: the labels are whole numbers), O with it (a ring point with Fraction
coefficients for Darb-i Imam: LAMBDA isn't a unit). The mesh is the top cut into pieces (darb_mesh.py's triangles(); a
Penrose half is one triangle), its points the ideal plane's at z 0. The anchor is the point of the mesh's binary lattice
of n levels nearest O, its (u, v) in its face worked out exactly in Q(sqrt 5) (the y's common stretch cancels): 2^n rho
units of the map a mesh unit, rho in [1, 2), with 2^n rho = LAMBDA^LEVELS (the top's tiles are LAMBDA^LEVELS level-0
tiles across).

    Blender -b --factory-startup --python tools/map_builds/plane_mesh.py -- penrose|darb_imam [levels] [seed]
    -> ~/blender_tests/substitution_plane/plane_<rule>.json
"""
import importlib
import json
import math
import os
import random
import sys
import types
from decimal import Decimal, getcontext
from fractions import Fraction

HERE = os.path.dirname(os.path.realpath(__file__))     # tools/map_builds, through a link to this script too
OUT = os.path.expanduser("~/blender_tests/substitution_plane")        # beside the maps built from it
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "eternal_return")
package = types.ModuleType("er")
package.__path__ = [REPO]
sys.modules["er"] = package
S = importlib.import_module("er.substitution")
M = importlib.import_module("er.motif")
CY = importlib.import_module("er.cyclotomic")
sys.path.insert(0, HERE)

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
RULE = ARGS[0] if len(ARGS) > 0 else "darb_imam"
LEVELS = int(ARGS[1]) if len(ARGS) > 1 else 1000
SEED = int(ARGS[2]) if len(ARGS) > 2 else 1
# How far (level-0 tiles) no made-up level's bar may come of O: the drone's sight is some thousands of its tiles; from
# levels this many times the sight across (past what the drone sees whole)
SIGHT = 4000.0
CLEAR_FROM = 4.0

rule = S.RULES[RULE]
R, mod = rule.ring, rule.module
motif = M.Hankin(rule)


def universe():
    """The made-up chain, LEVELS parents up from the start tile: at each level a random parent with O inside, and past
    the sight (levels whose tiles are more than CLEAR_FROM times SIGHT across, which a drone near O sees only part of),
    one none of whose bars comes within SIGHT of O (substitution.shows()). Where no parent is clear (O's place, fixed
    by the levels below, is under a bar in every one: 5 levels of a thousand, for Penrose), the chain backs up a level
    and tries that level's other parents, depth first."""
    rng = random.Random(SEED)
    start = mod.start_tile()
    stack = [(start, None)]                      # (tile, its untried parents at the next level up, shuffled)
    backtracks = 0
    while len(stack) <= LEVELS:
        tile, options = stack[-1]
        level = len(stack) - 1
        if options is None:
            options = [p for _c, p in mod.parents(tile) if mod.inside(p) > 0]
            if rule.size(level + 1) > CLEAR_FROM * SIGHT:
                options = [p for p in options if not S.shows(p, level + 1, SIGHT, motif)]
            rng.shuffle(options)
            stack[-1] = (tile, options)
        if options:
            stack.append((options.pop(), None))
            continue
        # A dead end: back up
        backtracks += 1
        stack.pop()
        if not stack:
            raise RuntimeError("no universe")
    print(f"universe: {LEVELS} levels, {backtracks} backtracks")
    return stack[-1][0]


def pieces(top):
    """The top (moved to place 0) as triangles of ring points, counterclockwise, each one's first side a tile edge"""
    if RULE == "darb_imam":
        import darb_mesh
        tris = darb_mesh.triangles(top)
        return [t if darb_mesh.area2(*t) > 0 else (t[1], t[0], t[2]) for t in tris]
    corners = [mod.place(top, v) for v in mod.PROTOTILE[top[0]]]           # apex, then the unit leg's end, then ...
    a, b, c = corners
    return [(a, b, c) if not top[2] else (a, c, b)]


def q_xy(z):
    """A ring point's (x, y / stretch), each a + b sqrt 5 (Fraction pairs)"""
    return R.exact_xy(z)


def solve_uv(tri, o):
    """o = tri[0] + u (tri[1] - tri[0]) + v (tri[2] - tri[0]), exactly in Q(sqrt 5)"""
    p0, p1, p2 = (q_xy(z) for z in tri)
    ox, oy = q_xy(o)
    e1 = (CY.q_sub(p1[0], p0[0]), CY.q_sub(p1[1], p0[1]))
    e2 = (CY.q_sub(p2[0], p0[0]), CY.q_sub(p2[1], p0[1]))
    r = (CY.q_sub(ox, p0[0]), CY.q_sub(oy, p0[1]))
    det = CY.q_sub(CY.q_mul(e1[0], e2[1]), CY.q_mul(e2[0], e1[1]))
    u = CY.q_div(CY.q_sub(CY.q_mul(r[0], e2[1]), CY.q_mul(e2[0], r[1])), det)
    v = CY.q_div(CY.q_sub(CY.q_mul(e1[0], r[1]), CY.q_mul(r[0], e1[1])), det)
    return u, v


def rounded(q, N, digits):
    """q (a + b sqrt 5) times N, rounded to a whole number. a and b are Fractions hundreds of bits long whose terms
    nearly cancel (q is under 1), so the digits are counted from their size as well as N's: with only N's, the anchor
    came out a level-337 tile off O on a 450-level Penrose plane (2^-234 of the top, against 2^-312 asked for), and the
    made-up levels the drone was in weren't the clear ones chosen"""
    size = max(abs(x.numerator).bit_length() + x.denominator.bit_length() for x in q)
    digits = max(digits, (size + N.bit_length()) * 31 // 100 + 60)
    getcontext().prec = digits
    root = Decimal(5).sqrt()
    value = (Decimal(q[0].numerator) / Decimal(q[0].denominator)
             + Decimal(q[1].numerator) / Decimal(q[1].denominator) * root) * Decimal(N)
    return int(value.to_integral_value())


def main():
    made = universe()
    kind, rot, mirror, tau = made
    top = (kind, rot, mirror, R.zero)
    o = R.tidy(R.neg(tau))                       # O, with the top moved to place 0
    tris = pieces(top)
    for t in tris:
        assert R.tidy(R.sub(t[1], t[0])) in [R.power(k) for k in range(R.n)], "first side isn't a unit tile edge"
    log2_lambda = math.log2(rule.loop)
    n = int(math.floor(LEVELS * log2_lambda))
    rho = 2.0 ** (LEVELS * log2_lambda - n)
    N = 1 << n
    face, uv = None, None
    for f, t in enumerate(tris):
        u, v = solve_uv(t, o)
        fu, fv = CY.q_float(u), CY.q_float(v)
        if fu >= 0.0 and fv >= 0.0 and fu + fv <= 1.0:
            face, uv = f, (u, v)
            break
    assert face is not None, "O isn't in the top"
    digits = n // 3 + 60
    I, J = rounded(uv[0], N, digits), rounded(uv[1], N, digits)
    verts, ids, faces, ideal = [], {}, [], []
    for t in tris:
        row = []
        for z in t:
            if z not in ids:
                ids[z] = len(verts)
                x, y = R.xy_float(z)
                verts.append([x, y, 0.0])
            row.append(ids[z])
        faces.append(row)
        ideal.append([list(map(int, z)) for z in t])
    tiles = [[top[0], top[1], int(top[2]), 0, 0, 0, 0] for _ in tris]
    data = {"verts": verts, "faces": faces, "ideal": ideal, "tiles": tiles, "kinds": [top[0]] * len(tris), "cones": [],
            "anchor": {"face": face, "U": str(I), "V": str(J), "n": n, "rho": rho},
            "universe": {"rule": RULE, "levels": LEVELS, "seed": SEED}}
    path = os.path.join(OUT, f"plane_{RULE}.json")
    with open(path, "w") as fh:
        json.dump(data, fh)
    print(f"{path}: top {made[:3]}, {len(tris)} faces, anchor in face {face} at u {CY.q_float(uv[0]):.6f} "
          f"v {CY.q_float(uv[1]):.6f}, n {n}, rho {rho:.6f}")


if __name__ == "__main__":
    main()
