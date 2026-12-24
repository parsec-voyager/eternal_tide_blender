"""Eternal Tide: fly a virtual FPV drone through Blender scenes with an RC radio or gamepad, and change its scale
in flight. Registration is registration.py's; after an update to another core in an open Blender, restart.py's until
Blender starts again. (Nothing else is imported first: with the old core still in memory, the modules' imports fail.)"""
from . import restart

if restart.needed():
    from .restart import register, unregister
else:
    from .registration import register, unregister
