"""Does layout.laid_out() (Tile Selected Object's) lay Blender's monkey out at every count, with its small holes filled
(what a Penrose floor's smooth surface needs) and as it is? By the repo's working copy of the add-on, about 20 s:

    Blender -b --python tools/checks/tile_shapes.py

The installed add-on is only where the core's wheel is found (PYTHONPATH and --python-use-system-env do too). The monkey
has what went wrong: its eyes touch its head at a point alone (QuadriFlow never came back at 250 faces), its eye
sockets are open, and at some counts two corners of a face land at one place.
Prints TILE SHAPES lines as it starts and ends each, then TILE SHAPES PASS or FAIL. A layout that isn't back in a minute
ends Blender with a traceback and no such last line: a FAIL too.
"""
import faulthandler
import importlib
import os
import sys
import types

import bpy
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
COUNTS = (50, 100, 140, 150, 200, 250, 350, 380, 480, 500, 1000)
SECONDS = 60


def main():
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    layout = importlib.import_module(PACKAGE + ".layout")
    bpy.ops.mesh.primitive_monkey_add(size=2.0)
    monkey = bpy.context.active_object
    failed = 0
    for fill in (True, False):
        for count in COUNTS:
            name = f"{count} faces, holes {'filled' if fill else 'left'}"
            print(f"TILE SHAPES {name} ...", flush=True)
            faulthandler.dump_traceback_later(SECONDS, exit=True)
            try:
                mesh, _done = layout.laid_out(monkey, count, fill=fill)
                wrong = [] if np.isfinite(layout.points_of(mesh)).all() else ["points that aren't numbers"]
                if any(len(p.vertices) != 4 for p in mesh.polygons):
                    wrong.append("faces that aren't quads")
                if fill and layout.open_corners(mesh).any():
                    wrong.append("open edges")
                found = ", ".join(wrong) or f"ok, {len(mesh.polygons)} quads"
            except Exception as error:
                wrong = found = f"{type(error).__name__}: {error}"
            faulthandler.cancel_dump_traceback_later()
            failed += bool(wrong)
            print(f"TILE SHAPES {name}: {'FAILED: ' if wrong else ''}{found}", flush=True)
    print(f"TILE SHAPES FAIL ({failed})" if failed else "TILE SHAPES PASS", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
