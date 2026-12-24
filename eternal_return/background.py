"""What a flight sets for the work beside its ticks.

- enabled: whether the maps' builds run on the engine's worker threads while the main thread goes on flying and drawing
  (the core's SurfaceMap and SphereFrames, which are told each tick). In a background Blender (build scripts, the flight
  harness, renders) every build is done where it's asked for, so a run comes out the same every time.
- hold_heap(): Python's garbage collector holds Python's lock through a whole collection, and a full one goes over every
  object Python is keeping, Blender's own modules' and every other add-on's: tens of milliseconds, a frame or more
  dropped. So while flying, what has come through a collection of the younger generations is frozen out of the later
  ones (gc.freeze()), and a full collection goes over only what's new.
"""

import gc

try:
    import bpy
    enabled = not bpy.app.background
except ImportError:
    enabled = False          # outside Blender (the tests)


def _freeze_survivors(phase, info):
    # Right after a collection of the middle generation: what's left in them is long-lived (and nothing new is yet)
    if phase == "stop" and info.get("generation", 0) >= 1:
        gc.freeze()


def hold_heap(on):
    """On (a flight starts): from now on, what lives through a collection of Python's younger generations is frozen, so
    no collection goes over it again (see the top). Off (it ends): thawed, back in the oldest generation, for Python's
    own collections to go over in their time. A cycle that becomes garbage once frozen waits until then."""
    if on:
        if _freeze_survivors not in gc.callbacks:
            gc.callbacks.append(_freeze_survivors)
    elif _freeze_survivors in gc.callbacks:
        gc.callbacks.remove(_freeze_survivors)
        gc.unfreeze()
