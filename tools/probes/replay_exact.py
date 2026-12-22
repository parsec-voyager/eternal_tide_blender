"""Flight harness probe (tools/flight_sim.py --probe, a plan with "other_settings": {"record": true}): is a replay
the flight, exactly? At the end, the recording's inputs are stepped again from its start (physics.advance(), as
physics.replay() steps them) and the drone's state compared with the one the flight ended in: REPLAY exact, or how
far apart; and how many frames' moves auto scale held short (the "approach" input under 1), which a replay has to
make the same way.

Then the flight ends and the timeline plays the recording back, as Blender does: TIMELINE, how far the Drone_Camera's
drawn place (in the drone's scales) and turn (radians) are from the flight's on each frame, in the world of the
features scene's Target (Keep Drone at Origin moves both). (The add-on's own flight scales the drone in the ticks after
a frame, keyed on that frame: its replay shows a frame with the ticks after it.) And how the Drone object's own
transform moved, which the flown drone's motion on it isn't: OBJECT, the frames it moved on."""

import json
import math
import os
import sys

from mathutils import Matrix, Vector

LAST = {}
CAMERAS = {}


def camera_in_world(m, scene):
    """The drawn camera's matrix, from the Target if the scene has one"""
    target = scene.objects.get("Target")
    origin = target.matrix_world.translation if target is not None else Vector()
    return Matrix.Translation(-origin) @ m.drone_camera.matrix_world


def frame(t, number, m, scene):
    CAMERAS[scene.frame_current] = camera_in_world(m, scene)
    LAST["m"], LAST["scene"] = m, scene
    physics = sys.modules[m.__name__.rpartition(".")[0] + ".physics"]
    if physics.state is not None:
        LAST["state"], LAST["frame"], LAST["physics"], LAST["drone"] = (physics.state, physics.frame, physics,
                                                                        m.drone_obj)


def report(out):
    if not LAST:
        print("REPLAY: no flight")
        return
    physics = LAST["physics"]
    take = physics.Recording.of(LAST["drone"])
    if take is None:
        print("REPLAY: no recording (the plan's other_settings need \"record\": true)")
        return
    state, held = take.start_state(), 0
    for each in range(take.start_frame + 1, LAST["frame"] + 1):
        inputs = take.inputs_at(each)
        held += inputs["approach"] < 1.0
        state, _ = physics.advance(state, inputs, take.dt, take.recenter_distance)
    flown = LAST["state"]
    apart = max(abs(a - b) for a, b in zip(tuple(state.position) + tuple(state.velocity) + tuple(state.orientation),
                                           tuple(flown.position) + tuple(flown.velocity) + tuple(flown.orientation)))
    result = {"apart": apart, "held": held}
    print(f"REPLAY {'exact' if apart == 0.0 else f'OFF by {apart:.3g}'}: {LAST['frame'] - take.start_frame} frames "
          f"stepped again, {held} of them held short of what auto scale measures to")

    # The timeline played back
    m, scene = LAST["m"], LAST["scene"]
    if getattr(m, "core_flight", None) is not None:
        m.core_flight.stop()
    physics.stop()
    worst_place = worst_turn = 0.0
    for at in sorted(CAMERAS):
        scene.frame_set(at)
        drawn, flown = camera_in_world(m, scene), CAMERAS[at]
        size = flown.to_scale().z
        worst_place = max(worst_place, (drawn.translation - flown.translation).length / size)
        turn = drawn.to_quaternion().rotation_difference(flown.to_quaternion()).angle
        worst_turn = max(worst_turn, min(turn, 2.0 * math.pi - turn))
    channels = {}
    for name in ("thrust", "pitch_rate", "roll_rate", "yaw_rate", "gravity"):
        fcurve = take.fcurves.get((f"drone_recording.{name}", 1 if name == "gravity" else 0))
        channels[name] = [round(point.co.y, 4) for point in fcurve.keyframe_points] if fcurve is not None else []
    moves = [[point.co.y for point in take.fcurves["location", axis].keyframe_points] for axis in range(3)]
    moved = max(max(values) - min(values) for values in moves)
    print(f"TIMELINE {len(CAMERAS)} frames played back: the camera at most {worst_place:.2e} drone scales and "
          f"{worst_turn:.2e} rad from the flight's; OBJECT: moved over {moved:.3g} units")
    with open(os.path.join(out, "replay.json"), "w") as f:
        json.dump(dict(result, place=worst_place, turn=worst_turn, object_moved=moved, channels=channels), f)
