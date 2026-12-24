"""Flight harness probe (tools/flight_sim.py --probe): does a fast drone fly through the surface auto scale measures
to? Each frame, the camera's height over the selected surface map's surface in the drone's own meters (negative: under
it), and how many times the drone shrank since the frame before. APPROACH lines a second; the end: the least height,
whether it ever went under, and the most it shrank in a frame (held to half the way there a step, never more than
twice a physics step: the core's approach_share(), features.rs)."""

import sys

import numpy as np

ROWS = []


def frame(t, number, m, scene):
    surface = sys.modules[m.__name__.rpartition(".")[0] + ".surface"]
    obj = next((o for o in scene.objects if surface.is_surface(o)), None)
    if obj is None or m.drone_camera is None:
        return
    camera = m.drone_camera.matrix_world.translation.copy()
    down = np.array(surface.surface_vector(obj, camera))
    # (from over the surface, a step just past its nearest point goes through it)
    under = surface.crossing(obj, camera, camera + 1.01 * type(camera)(down)) is None
    scale = float(m.drone_obj.matrix_world.to_scale()[0])
    height = float(np.linalg.norm(down)) * (-1.0 if under else 1.0) / scale
    shrank = ROWS[-1][2] / scale if ROWS else 1.0
    ROWS.append((t, height, scale, shrank))
    if number % 60 == 0:
        print(f"APPROACH t={t:.1f}: {height:.4g} drone m over the surface, scale {scale:.4g}")


def report(out):
    if not ROWS:
        print("APPROACH: no surface map")
        return
    least = min(ROWS, key=lambda row: row[1])
    most = max(ROWS, key=lambda row: row[3])
    under = [row for row in ROWS if row[1] < 0.0]
    print(f"APPROACH {'THROUGH' if under else 'held'}: least {least[1]:.4g} drone m over the surface at t={least[0]:.2f}"
          f"{f', under it in {len(under)} frames from t={under[0][0]:.2f}' if under else ''}; shrank at most "
          f"{most[3]:.3g}x in a frame (t={most[0]:.2f}); {len(ROWS)} frames")
