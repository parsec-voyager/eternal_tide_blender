"""What the engine's recorders of whole substitution maps share (record_engine_levels.py, record_engine_built.py): the
add-on's Python loaded outside Blender, the calls recorded in flight read back (the add-on's
tools/probes/record_calls.py: each carries its world and the map's faces), a map's whole surface written as the
engine's tests read it (vectors/engine/map_<name>.json, crates/engine/tests/common/sub_map.rs), and a level's summary
with a hash of its tiles and roots that the tests work out again.

A map's file: its rule's name, rho, the mesh (positions, each face's corners), each vertex's tile edge
(corner_edges), each face's bend (the chart's bend_norms()) and the rule's frame on it: sigma and sigma_hi a face,
the rest (ev_x, ev_y, q_ev_x, q_ev_y, and cut to its faces polygon, side_normals, side_lengths) as the distinct
"shapes" and each face's ("shape_of"), its level 0 tiles the same way ("tile_sets", "tiles_of"), and the
ball round each face (middle, radius: the faces' own, a rounding off the chart's). Where the rule's tiles are cut
to the faces (clip), also each face's frame's turn in the tiling's plane ("turn") and its first corner's label there
("first": a ring point): what joins the faces into frames (sub_pieces::lattice). Floats as their 64 bits, whole
numbers of any size in decimal, fractions as [numerator, denominator].
"""
import base64, importlib, json, os, pickle, struct, sys, types
from fractions import Fraction
import numpy as np

bits = lambda x: struct.unpack("<Q", struct.pack("<d", float(x)))[0]
B = lambda a: [bits(x) for x in np.asarray(a, dtype=float).ravel()]
# A long array of floats as one string: their 64 bits each, little endian, in base64 (11 characters a float where B()'s
# list is 21): what keeps a map of two thousand faces' file under the vectors' size limit (the tests' `floats()` reads both)
PB = lambda a: base64.b64encode(np.asarray(a, dtype="<f8").ravel().tobytes()).decode().rstrip("=")
def read_floats(value):
    """A map file's float array (B()'s list of bits, or PB()'s string) as numpy floats"""
    if isinstance(value, str):
        return np.frombuffer(base64.b64decode(value + "=" * (-len(value) % 4)), dtype="<f8")
    return np.array([struct.unpack("<d", struct.pack("<Q", w))[0] for w in value])


I = lambda x: str(int(x))
F = lambda f: [str(Fraction(f).numerator), str(Fraction(f).denominator)]
Q = lambda pair: [F(pair[0]), F(pair[1])]
MASK = (1 << 64) - 1


def load(core_folder):
    """The add-on's modules, outside Blender: (background, surface_substitution, surface)"""
    sys.path.insert(1, core_folder)
    package = types.ModuleType("eternal_return")
    package.__path__ = [os.environ.get("ETERNAL_RETURN", os.path.expanduser("~/workspaces/eternal_tide_blender/eternal_return"))]
    sys.modules["eternal_return"] = package
    return tuple(importlib.import_module(f"eternal_return.{name}") for name in ("background", "surface_substitution", "surface"))


def calls(bg, folder, prefix):
    """A folder of recorded calls: what its builds share put back, then each call named prefix..., in order, as
    (name, the call)"""
    for name in sorted(os.listdir(folder)):
        if name.startswith("shared_"):
            key, module, cls, data = pickle.load(open(f"{folder}/{name}", "rb"))
            bg.share(getattr(importlib.import_module(f"eternal_return.{module}"), cls).from_shared(data), key)
    for name in sorted(os.listdir(folder)):
        if name.startswith(prefix):
            yield name, pickle.load(open(os.path.join(folder, name), "rb"))


def hash_words(words):
    """A hash of whole numbers in order (each under 2^64), cheap in numpy and in Rust alike: each mixed with its place,
    all summed, wrapping"""
    w = np.array(words, dtype=np.uint64)
    return int(np.add.reduce(mixed(w ^ (np.arange(len(w), dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15))), dtype=np.uint64))


def whole(a):
    return np.ascontiguousarray(a, dtype=np.int64).ravel().view(np.uint64).tolist()


def mixed(x):
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(29))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(32))


def tiles_sum(level):
    """A level's tiles as one number whatever their order: each tile's eight numbers (face, kind, rot, mirror, its
    four coefficients) hashed as hash_words() would, that mixed again, all summed, wrapping"""
    count = len(level.face)
    if not count:
        return 0
    column = lambda a: np.ascontiguousarray(a, dtype=np.int64).reshape(count, -1).view(np.uint64)
    w = np.concatenate([column(level.face), column(level.kind), column(level.rot), column(level.mirror), column(level.coef)], axis=1)
    each = np.add.reduce(mixed(w ^ (np.arange(8, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15))), axis=1, dtype=np.uint64)
    return int(np.add.reduce(mixed(each), dtype=np.uint64))


def level_hash(level, ordered=True):
    """A level but for its window as one number: its center and scale, its tiles (their arrays in order; or, not
    ordered, tiles_sum()), then its roots by face (each coefficient's low 64 bits, length in bits and sign)"""
    words = B(level.center) + [bits(level.scale), len(level.face)]
    if ordered:
        words += whole(level.face) + whole(level.kind) + whole(level.rot) + whole(level.mirror) + whole(level.coef)
    else:
        words.append(tiles_sum(level))
    words.append(len(level.roots))
    for f in sorted(level.roots):
        words.append(int(f))
        for c in level.roots[f][0]:
            c = int(c)
            words += [abs(c) & MASK, abs(c).bit_length(), int(c < 0)]
    return hash_words(words)


def summary(level):
    """A level as the tests hold it: [its world's text, d, how many tiles and roots, its window, center and scale, its
    hash, and its hash whatever its tiles' order]"""
    return [level.world_text, int(level.d), len(level.face), len(level.roots), bits(level.window), B(level.center), bits(level.scale),
            level_hash(level), level_hash(level, False)]


def map_of(SS, data):
    """A map's surface made again from its file (write_map()'s): (its Topology, its Faces). The faces' numbers are the
    file's own, the smooth charts made from the mesh, as the add-on makes them."""
    number = lambda w: struct.unpack("<d", struct.pack("<Q", w))[0]
    pair = lambda q: tuple(Fraction(int(a), int(b)) for a, b in q)
    rows = lambda a: np.ascontiguousarray(read_floats(a)).reshape(-1, 3)
    module = lambda name: importlib.import_module(f"eternal_return.{name}")
    top = module("surface").Topology(None, positions=rows(data["positions"]), faces=data["faces"], chart=data.get("chart", "bilinear"))
    shapes = [data["shapes"][k] for k in data["shape_of"]]
    tile_sets = [[(k, r, bool(m), tuple(int(c) for c in tau)) for k, r, m, tau in tiles] for tiles in data["tile_sets"]]
    faces = {"rule": module("substitution").RULES[data["rule"]], "clip": data["clip"], "polygon": None,
             "ev_x": np.array([number(s["ev_x"]) for s in shapes]), "ev_y": np.array([number(s["ev_y"]) for s in shapes]),
             "q_ev_x": [pair(s["q_ev_x"]) for s in shapes], "q_ev_y": [pair(s["q_ev_y"]) for s in shapes],
             "tiles": [tile_sets[k] for k in data["tiles_of"]], "sigma": read_floats(data["sigma"]).copy(), "sigma_hi": read_floats(data["sigma_hi"]).copy(),
             "middle": rows(data["middle"]), "radius": read_floats(data["radius"]).copy()}
    faces["kind"] = np.array([tiles[0][0] for tiles in faces["tiles"]], dtype=np.int32)
    if data["clip"]:
        point = lambda corner: tuple(int(c) for c in corner)
        faces.update(polygon=[[point(c) for c in s["polygon"]] for s in shapes], side_normals=np.array([read_floats(s["side_normals"]).reshape(4, 2) for s in shapes]),
                     side_lengths=np.array([read_floats(s["side_lengths"]) for s in shapes]), turn=np.array(data["turn"], dtype=np.int64))
    return top, SS.Faces.from_shared(faces)


def labels_of(faces):
    """A clipped map's faces' frames' turns and first corners' labels (see the module's notes); nothing for a rhomb map"""
    if not faces.clip:
        return {}
    return {"turn": [int(k) for k in faces.turn], "first": [[I(c) for c in labels[0]] for labels in faces.labels]}


def ensure_labels(path, faces):
    """A map file written before labels_of() was there, given them (what else it holds is as it was)"""
    data = json.load(open(path))
    wanted = labels_of(faces)
    if any(data.get(key) != value for key, value in wanted.items()):
        data.update(wanted)
        json.dump(data, open(path, "w"), separators=(",", ":"))
        print(os.path.basename(path), "labels written")


def write_map(SS, path, world, faces, more=None, packed=False):
    """The whole surface of a map (see the module's notes); more: what else a recorder's tests read of it; packed: its
    long float arrays (a face's or a vertex's numbers) as PB() strings, not B() lists"""
    top = world.topology
    B = PB if packed else globals()["B"]
    smooth = top.chart_name != "bilinear"
    count = len(top.corners)
    shapes, shape_of, tile_sets, tiles_of = {}, [], {}, []
    for f in range(count):
        shape = {"ev_x": bits(faces.ev_x[f]), "ev_y": bits(faces.ev_y[f]), "q_ev_x": Q(faces.q_ev_x[f]), "q_ev_y": Q(faces.q_ev_y[f])}
        if faces.clip:
            shape.update(polygon=[[I(c) for c in corner] for corner in faces.polygon[f]], side_normals=B(faces.side_normals[f]),
                         side_lengths=B(faces.side_lengths[f]))
        shape_of.append(shapes.setdefault(json.dumps(shape), len(shapes)))
        tiles = [[int(k), int(r), bool(m), [I(c) for c in tau]] for k, r, m, tau in faces.tiles[f]]
        tiles_of.append(tile_sets.setdefault(json.dumps(tiles), len(tile_sets)))
    data = {"about": "A substitution map's whole surface for the engine's tests (tools/engine_maps.py). Floats as their 64 bits, whole "
                     "numbers in decimal, fractions as [numerator, denominator].",
            "rule": faces.rule.name, "rho": bits(world.rho), "positions": B(top.positions), "faces": [[int(v) for v in c] for c in top.corners],
            "corner_edges": B(SS.corner_edges(top)), "bend": B(top.chart.bend_norms()), "clip": bool(faces.clip),
            "sigma": B(faces.sigma), "sigma_hi": B(faces.sigma_hi), "shapes": [json.loads(s) for s in shapes], "shape_of": shape_of,
            "tile_sets": [json.loads(s) for s in tile_sets], "tiles_of": tiles_of,
            "middle": B(faces.middle), "radius": B(faces.radius)}
    if smooth:
        # A smooth map: its chart is made from the mesh in the test (supply::Supplier), so the mesh is all of it; what the
        # export writes beside it for the host is here too: sigma_lo and sigma_hi (the faces' bounds, a smooth chart's own),
        # the search's order and, of its patches (4x4x3 numbers a face: 800 kB written whole), every eighth face's, which
        # the test holds the supplier's own to (the search itself runs on the supplier's: the host's does too)
        every = 32 if packed else 8
        patches = np.asarray(top.chart._search_patches(), dtype=float).reshape(count, -1)
        data.update(chart=top.chart_name, mesh_sigma_lo=B(top.sigma_lo), mesh_sigma_hi=B(top.sigma_hi), ball_middle=B(top.middle),
                    ball_radius=B(top.radius), order=int(top.chart.order),
                    search_every=every, search_sample=B(patches[::every]))
    data.update(labels_of(faces))
    data.update(more or {})
    json.dump(data, open(path, "w"), separators=(",", ":"))
    print(os.path.basename(path), count, "faces,", len(shapes), "shapes,", len(tile_sets), "tile sets,", os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    # A smooth map's file, from the first of its recorded keep_near calls:
    #   <Blender's python> -I tools/engine_maps.py <vectors/engine folder> <a built core's folder> [<recorded calls' folder> [<map>]]
    # <map>: monkey_penrose (the default: the add-on's tile_monkey_penrose, its calls in keep_tile_monkey_penrose) or
    # darb_torus_smooth (the smooth Darb torus, Loop's chart on triangles: calls in darb_torus_smooth_frames). Only the
    # one named is written, so the vectors recorded on another map's file stay what they were.
    out, core_folder = sys.argv[1], sys.argv[2]
    recorded = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/blender_tests/recorded_calls")
    folders = {"monkey_penrose": "keep_tile_monkey_penrose", "darb_torus_smooth": "darb_torus_smooth_frames"}
    which = sys.argv[4] if len(sys.argv) > 4 else "monkey_penrose"
    bg, SS, _surface = load(core_folder)
    for _file, call in calls(bg, os.path.join(recorded, folders[which]), "surface_substitution.Level.keep_near_"):
        _level, (world, faces, _centers, _window, _center), _kwargs = bg.loads(call["before"])
        write_map(SS, os.path.join(out, f"map_{which}.json"), world, faces, packed=which == "darb_torus_smooth")
        break
