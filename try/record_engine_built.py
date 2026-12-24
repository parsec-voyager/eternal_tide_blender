"""Golden vectors for the engine's sub_floor::build (a substitution map's floor level built in one call), from the
add-on's Python (surface_substitution.built_level() on the level tiles() gives it) on the arguments of builds recorded in
flight (the add-on's tools/probes/record_builds.py: each call carries its world, the map's faces, the build's middle,
reach, camera, drone height and foot).

    <Blender's python> -I tools/record_engine_built.py [--smooth] vectors/engine/built.json <a built core's folder> [<the recorded builds' folder>]

With --smooth, the builds of the smooth monkey (the 13 recorded in flight, n 0 to 99, and four of a wider level kept first;
write vectors/engine/built_smooth.json: the flat builds' file is not written) on the map vectors/engine/map_monkey_penrose.json.

No Blender, and no level stored: the recorded levels are tens of thousands of tiles each. Each build's level is cut
anew from the faces down by the Python's own store (State, tiles(): the engine's `Levels::tiles` is held to it by
levels.json), given to built_level() as a build is given it, and what that returns is written: the level as it went in
(engine_maps.summary(), to check the engine cut the same one), the arguments, and the build's answer. The map each build
is of is the whole surface piece 5 wrote beside levels.json (map_<name>.json: tools/record_engine_levels.py).

The answer's bars, as the engine's tests compare them: how many, each one's corner count and its code (hashed in
order, and the codes' and sizes' totals), the sum and the sum of absolute values of every coordinate of the corners
(float32 from the build's middle, summed in float64), and a sample of bars (evenly spread through the answer) with all
their corners. Floats as their 64 bits (float32 corners as theirs 32), whole numbers of any size in decimal.
"""
import json, math, os, struct, sys, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_maps
from engine_maps import B, bits

SMOOTH = sys.argv[1] in ("--smooth", "--smooth-darb")
DARB = sys.argv[1] == "--smooth-darb"   # the smooth Darb torus (Loop's chart on triangles) in place of the monkey
if SMOOTH:
    del sys.argv[1]
out, core_folder = sys.argv[1], sys.argv[2]
AGAIN = sys.argv[3:] == ["--again"]
recorded = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/blender_tests/recorded_builds")
bg, SS, surface = engine_maps.load(core_folder)
schedule = sys.modules["eternal_return.schedule"]
tiling = sys.modules["eternal_return.tiling"]
motif = sys.modules["eternal_return.motif"]
before = json.load(open(out)) if AGAIN else None
if AGAIN and not os.environ.get("BY_CORE"):
    SS.core_bars = lambda *_: None

# (map, folder, the recorded build's number): plain and coarse builds, shallow and deep, a coarse one whose box holds no
# bar and one whose level has hundreds of faces' roots, a level whose tiles are far from their root (coefficients of
# 1e10), one on each rule's every kind of face
BUILDS = [("plane_penrose", "plane_penrose_frames", n, None) for n in ("0001", "0058", "0062", "0065", "0067", "0069", "0071")]
BUILDS += [("plane_penrose", "plane_penrose_frames_deep", n, None) for n in ("0089", "0096", "0101", "0121")]
BUILDS += [("sphere_penrose", "sphere_penrose_frames", n, None) for n in ("0001", "0044", "0058", "0060", "0065")]
BUILDS += [("sphere_penrose", "sphere_penrose_frames_deep", n, None) for n in ("0024", "0060", "0089")]
BUILDS += [("darb_torus", "darb_torus_frames", n, None) for n in ("0001", "0030", "0046", "0048")]
BUILDS += [("darb_torus", "darb_torus_frames_deep", n, None) for n in ("0065", "0101")]
# The same builds of a level kept far wider than they want (asked for first, and kept: the last number is how many times
# the build's window), which a build trims to what it needs (built_level()'s keep_near, deep down by the Centers of the
# point below)
BUILDS += [("plane_penrose", "plane_penrose_frames", "0001", 15.0), ("plane_penrose", "plane_penrose_frames_deep", "0101", 15.0),
           ("plane_penrose", "plane_penrose_frames_deep", "0096", 10.0), ("sphere_penrose", "sphere_penrose_frames", "0001", 10.0),
           ("sphere_penrose", "sphere_penrose_frames_deep", "0089", 15.0), ("darb_torus", "darb_torus_frames", "0001", 10.0),
           ("darb_torus", "darb_torus_frames_deep", "0101", 8.0)]
if SMOOTH:
    BUILDS = [("monkey_penrose", "tile_monkey_penrose", n, None) for n in ("0001", "0037", "0044", "0048", "0051", "0053", "0055", "0057", "0058", "0059", "0060", "0061", "0062")]
    BUILDS += [("monkey_penrose", "tile_monkey_penrose", n, wide) for n, wide in (("0001", 10.0), ("0037", 8.0), ("0048", 15.0), ("0053", 10.0))]
if DARB:
    # (the smooth Darb torus, from a flight with the build processes on: n 0 to 246, plain and coarse, and four of wider levels)
    BUILDS = [("darb_torus_smooth", "darb_torus_smooth_frames", n, None) for n in
              ("0001", "0053", "0073", "0085", "0093", "0101", "0105", "0113", "0117", "0123", "0127", "0131", "0137", "0141", "0145")]
    BUILDS += [("darb_torus_smooth", "darb_torus_smooth_frames", n, wide) for n, wide in (("0001", 10.0), ("0053", 8.0), ("0093", 15.0), ("0123", 10.0))]
SAMPLE = 30

# tiles() reads the clock for the builds' needs: none here, so any
CLOCK = [0.0]
real_time = SS.time
SS.time = types.SimpleNamespace(perf_counter=lambda: CLOCK[0], **{name: getattr(real_time, name) for name in ("sleep", "monotonic", "time")})

here = os.path.dirname(os.path.abspath(out))
maps = {}


def below_of(below):
    return {"face": int(below.face), "base": [str(int(below.base[0])), str(int(below.base[1]))], "d": B(below.d), "height": bits(below.height),
            "foot": B(below.foot), "base_offset": B(below.base_offset)}


def f32(a):
    return [int(x) for x in np.ascontiguousarray(a, dtype=np.float32).ravel().view(np.uint32)]


def answer_of(built):
    corners, record, _level = built
    sizes = np.asarray(record.sizes, dtype=np.int64)
    codes = np.asarray(record.edges, dtype=np.int64)
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 3)
    assert len(sizes) == len(codes) and len(corners) == int(sizes.sum())
    starts = np.concatenate([[0], np.cumsum(sizes)])
    at = np.unique(np.linspace(0, len(sizes) - 1, min(SAMPLE, len(sizes))).astype(np.int64)) if len(sizes) else []
    total = corners.astype(np.float64)
    return {"faces": len(sizes), "corners": len(corners), "sizes_hash": engine_maps.hash_words(engine_maps.whole(sizes)),
            "codes_hash": engine_maps.hash_words(engine_maps.whole(codes)), "codes_sum": int(codes.sum()),
            "sum": B(total.sum(axis=0)), "sum_abs": B(np.abs(total).sum(axis=0)),
            "sample": [{"at": int(i), "size": int(sizes[i]), "code": int(codes[i]), "corners": f32(corners[starts[i]:starts[i + 1]])} for i in at],
            "record": {"center": B(record.center), "camera": None if record.camera is None else B(record.camera), "window": bits(record.window),
                       "shown": bits(record.shown), "coarse": bool(record.coarse), "cover": record.cover is not None, "empty": bool(record.empty),
                       "split_height": None if record.split_height is None else bits(record.split_height),
                       "holds": None if record.holds is None else bits(record.holds), "urgent": None if record.urgent is None else bits(record.urgent)}}


def flown(folder, number):
    """A build as it was recorded in flight: its map, and the arguments of its built_level()"""
    path = os.path.join(recorded, folder)
    found = [(file, call) for file, call in engine_maps.calls(bg, path, f"surface_substitution.built_level_{number}")]
    assert len(found) == 1, (folder, number)
    _file, call = found[0]
    function, args = bg.loads(call["call"])
    world, faces, level, motifs, coarse, foot, center, reach, camera, outline_within, height, below = args
    return world, faces, d, motifs, coarse, foot, center, reach, camera, outline_within, height, below


def again(b):
    """The same of a build written before (--again): its arguments are in the file, but for the map, which its own file has"""
    name = b["map"]
    if name not in made:
        made[name] = engine_maps.map_of(SS, json.load(open(os.path.join(here, f"map_{name}.json"))))
    top, faces = made[name]
    one, some = (lambda w: float(engine_maps.read_floats([w])[0])), lambda a: engine_maps.read_floats(a)
    rho = one(json.load(open(os.path.join(here, f"map_{name}.json")))["rho"])
    world = surface.World.from_text(before["worlds"][b["world"]], rho, top, 2)
    assert world.n == b["levels"]
    style, half_width, outline = b["style"], one(b["half_width"]), one(b["outline"])
    motifs = (motif.Hankin(faces.rule, style, half_width, outline), motif.Hankin(faces.rule, style, half_width * (1.0 - 2.0 * outline), 0.0))
    under = b["below"]
    below = surface.Below.__new__(surface.Below)
    below.world, below.n, below.face, below.base = world, world.n, under["face"], tuple(int(x) for x in under["base"])
    below.d, below.foot, below.base_offset, below.height = some(under["d"]), some(under["foot"]), some(under["base_offset"]), one(under["height"])
    return (world, faces, b["d"], motifs, b["coarse"], some(b["foot"]), some(b["center"]), one(b["reach"]), some(b["camera"]),
            one(b["outline_within"]), one(b["height"]), below)


texts, builds, made = [], [], {}
for at, (name, folder, number, wide) in enumerate(BUILDS):
    if AGAIN:
        b = before["builds"][at]
        assert (b["map"], b["from"], b["wide"]) == (name, f"{folder} {number}", None if wide is None else bits(wide)), (at, b["from"])
        call = again(b)
    else:
        call = flown(folder, number)
    world, faces, d, motifs, coarse, foot, center, reach, camera, outline_within, height, below = call
    if name not in maps:
        data = json.load(open(os.path.join(here, f"map_{name}.json")))
        if DARB:
            # A smooth map's faces' sigma and sigma_hi are the add-on's own measures of its chart, and come out some 5e-12 apart from
            # one flight's recording to another: the map file has one recording's, so these builds are made with those (as the engine is)
            faces.sigma[:], faces.sigma_hi[:] = engine_maps.read_floats(data["sigma"]), engine_maps.read_floats(data["sigma_hi"])
        assert np.array_equal(engine_maps.read_floats(data["sigma"]), faces.sigma) and len(data["faces"]) == len(world.topology.corners), f"map_{name}.json isn't this map"
        maps[name] = data
    outlined, cores = motifs
    assert cores is not outlined and type(outlined).__name__ == "Hankin"
    # The tiles as the build is given them, from a store of its own, and what the Python makes of them
    CLOCK[0] = 0.0
    st = SS.State(0, f"record built {name}")
    center, foot, camera = (np.asarray(x, dtype=float) for x in (center, foot, camera))
    window = reach * (SS.BOX_CORNER if coarse else 1.0)
    if wide:
        SS.tiles(st, world, faces, d, center, wide * window)
    taken = SS.tiles(st, world, faces, d, center, window)
    went_in = engine_maps.summary(taken)
    built = SS.built_level(world, faces, taken, motifs, coarse, foot, center, reach, camera, outline_within, height, below)
    if world.text() not in texts:
        texts.append(world.text())
    answer = answer_of(built)
    builds.append({"map": name, "from": f"{folder} {number}", "world": texts.index(world.text()), "levels": int(world.n),
                   "d": d, "coarse": bool(coarse), "wide": None if wide is None else bits(wide), "foot": B(foot), "center": B(center), "reach": bits(reach), "camera": B(camera),
                   "outline_within": bits(outline_within), "height": bits(height),
                   "style": outlined.style, "half_width": bits(outlined.half_width), "outline": bits(outlined.outline),
                   "below": below_of(below), "went_in": went_in[1:],
                   "answer": answer})
    print(f"{name:15s} {folder} {number}{' wide' if wide else ''} d {d:5d} n {world.n:5d} coarse {int(coarse)} tiles {went_in[2]:6d} -> {answer['faces']:6d} bars,"
          f" {len(answer['sample'])} sampled", flush=True)

constants = {"coarse_coef": int(SS.COARSE_COEF), "box_corner": bits(SS.BOX_CORNER), "cover_share": bits(SS.COVER_SHARE),
             "measures": B([SS.BAR_FLATNESS, surface.PUSH_SHARE, SS.PUSH_STEP, surface.PUSH_LEAST_HEIGHT, math.sin(surface.PUSH_LEAST_ANGLE), SS.SPLIT_AHEAD]),
             "split_ahead": bits(SS.SPLIT_AHEAD), "split_tile": bits(SS.SPLIT_TILE), "split_ratio": bits(tiling.SPLIT_RATIO),
             "stale_height": bits(SS.STALE_HEIGHT), "overbuilt": bits(schedule.OVERBUILT), "trim_min": SS.TRIM_MIN, "slack": bits(SS.SLACK)}
json.dump({"about": "sub_floor::build against Eternal Tide's Python (surface_substitution's tiles() and built_level()) on the arguments of builds "
                    "recorded in flight: tools/record_engine_built.py. Floats as their 64 bits (the corners' as float32's 32), whole numbers in decimal.",
           "constants": constants, "worlds": texts, "builds": builds}, open(out, "w"), separators=(",", ":"))
print(len(builds), "builds,", os.path.getsize(out) // 1024, "KB")
