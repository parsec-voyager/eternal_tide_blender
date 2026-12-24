"""Flight harness probe (tools/flight_sim.py --probe): the scene's drone physics set before the flight, from
DRONE_PHYSICS in the environment (JSON: {"gravity": -9.81, "ground": true}), which a plan can't"""
import json
import os

import bpy


def setup(m):
    for name, value in json.loads(os.environ.get("DRONE_PHYSICS", "{}")).items():
        setattr(bpy.context.scene.drone_physics, name, value)
