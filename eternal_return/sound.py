"""The drone's sound while flying: none till the pilot picks one, then the scene's chosen sound file
(flight_options.drone_sound) from the add-on's sound/ folder, looped on Blender's audio device (aud), louder and higher
the harder the throttle is pushed."""
import os

import aud
import bpy

SOUND_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sound")

# The sound's pitch at idle, and how much full throttle raises it: 0.5 at idle, 2.5 at full (times the sound's speed)
IDLE_PITCH = 0.5
PITCH_RANGE = 2.0

# The Drone Sound menu's slots, in order, each its sounds as (file name, label, speed), the first whose file is in the
# sound/ folder taken. A scene keeps its choice as the slot's position, so the order stays: new slots go at the end.
# The last sound of each slot is the add-on's own (made by tools/make_sounds.py); one before it is a file of the
# pilot's, kept out of the repo (.gitignore) as it isn't the add-on's to share. Speed scales the pitch the throttle
# plays it at, so a beat isn't too fast at full throttle.
SLOTS = (
    (("propellers.wav", "Drone Propellers", 1.0),),
    (("spaceship.wav", "Spaceship", 1.0),),
    (("ufo_8bit.wav", "8-bit UFO", 1.0),),
    (("oggggm-power_176-93513.mp3", "Amen Break", 0.4), ("breakbeat.wav", "Breakbeat", 1.0)),
    (("alien.wav", "Alien Spaceship", 1.0),),
)


def sound_path(name):
    return os.path.join(SOUND_FOLDER, name)


# The menu's sounds, one (file name, label, speed) a slot: the files are those installed with the add-on
SOUNDS = tuple(next((s for s in slot if os.path.exists(sound_path(s[0]))), slot[-1]) for slot in SLOTS)
SPEEDS = {name: speed for name, _label, speed in SOUNDS}

# No sound, what a scene that never had one picked has (the user's, 23 December 2026: "all sounds shouild be off by
# default"). A scene saves its choice once it's made, and none before that: so one where a sound was picked, Drone
# Propellers again after another among them, still plays it, and one left as it came, which played Drone Propellers till
# then, is silent. First in the menu, but numbered apart from the slots, whose numbers are the saved choices
NO_SOUND = "NONE"
NO_SOUND_NUMBER = -1
# The menu as Blender's enum takes it: identifier, label, description, icon, number
ITEMS = [(NO_SOUND, "None", "No sound while flying", 'NONE', NO_SOUND_NUMBER)] + [
    (name, label, f"Play {name} while flying", 'NONE', slot) for slot, (name, label, _speed) in enumerate(SOUNDS)]


class PropellerSound:
    """The chosen sound, playing from the start of a flight (execute()) until stop() (cancel()), silent until the first
    update(). With none chosen Blender's audio device isn't touched."""

    def __init__(self):
        self.device = None
        self.device_volume = 1.0
        self.name = None
        self.handle = None
        self.speed = 1.0
        self.play(bpy.context.scene.flight_options.drone_sound)

    def play(self, name):
        """Loop the sound file name forever, silent until update() sets its volume; or play none (NO_SOUND, or "", a
        choice saved by a version with a sound this one doesn't have)"""
        self.stop_handle()
        self.name = name
        if name not in SPEEDS:
            self.release_device()
            return
        if self.device is None:
            self.device = aud.Device()
            # Put back when the sound stops: update() sets the device's volume, which Blender's own sound plays at too
            self.device_volume = self.device.volume
            self.device.volume = 0.0
        sound = aud.Sound(sound_path(name)).loop(-1)
        self.handle = self.device.play(sound)
        self.handle.volume = 0.0
        self.speed = SPEEDS[name]
        self.handle.pitch = IDLE_PITCH * self.speed

    def update(self, throttle):
        """Follow the throttle (0 to 1): its volume, and its pitch, rising from idle, times the sound's speed. The
        device plays at the panel's Sound Volume, the percent used as the factor itself (the default 10 plays loud), as
        the user's settings are tuned to it."""
        flight_options = bpy.context.scene.flight_options
        if flight_options.drone_sound != self.name:
            self.play(flight_options.drone_sound)
        if self.handle is None:
            return
        throttle = min(max(throttle, 0.0), 1.0)
        self.device.volume = flight_options.volume
        self.handle.volume = throttle
        self.handle.pitch = (IDLE_PITCH + PITCH_RANGE * throttle) * self.speed

    def stop_handle(self):
        if self.handle is not None:
            self.handle.stop()
            self.handle = None

    def release_device(self):
        """Give the device back its volume"""
        if self.device is not None:
            self.device.volume = self.device_volume
            self.device = None

    def stop(self):
        """Stop playing, and give the device back its volume"""
        self.stop_handle()
        self.release_device()
