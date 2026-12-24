"""Flight harness probe (tools/flight_sim.py --probe): the scene's settings changed mid-flight, as the panel changes
them, a clicked map's own config applied before (its scaling config resets what a flight plan's settings had set).
SETTINGS (JSON: scene.control_settings by name) and SETTINGS_AT (seconds, default 0.1) from the environment."""
import json
import os

SETTINGS = json.loads(os.environ.get("SETTINGS", "{}"))
SETTINGS_AT = float(os.environ.get("SETTINGS_AT", "0.1"))
STATE = {"changed": None}


def frame(t, frame_count, m, scene):
    if STATE["changed"] is None and t >= SETTINGS_AT:
        for name, value in SETTINGS.items():
            setattr(scene.control_settings, name, value)
        STATE["changed"] = (t, frame_count)


def report(out):
    if STATE["changed"] is None:
        print(f"SETTINGS never changed (the flight ended before {SETTINGS_AT:g} s)")
    else:
        t, frame_count = STATE["changed"]
        print(f"SETTINGS {json.dumps(SETTINGS)} set at {t:.3f} s (frame {frame_count})")
