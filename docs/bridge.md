# Changing maps in the user's open Blender: the live bridge

An agent's change is made in the Blender the user has open, while they watch: one named undo step a change
("Claude: warmer colors"), a picture of the 3D view back to the agent, and saving left to the user. Any agent whose
shell can run Python can use it (Claude Code, Codex): it's a folder both sides look in, not a server or a port.

- `eternal_return/bridge.py`: the add-on's side. Its docstring says how the two talk.
- `tools/bridge.py`: the command. `python3 tools/bridge.py --help` has every part of it.
- `eternal_return/design.py`: the panel's Design sliders.
- `tools/bridge_check.py`: its test, in a Blender with a window ([testing.md](testing.md)).

## Using it

The user turns on **Let Agents Change This File** in the sidebar (N) > Eternal Tide > Agents. It's off again each time
Blender starts. Then, from the add-on's checkout:

    python3 tools/bridge.py status
    python3 tools/bridge.py begin --agent Claude --file monkey.blend      # prints the turn's id
    python3 tools/bridge.py run --turn ID "warmer colors" change.py       # or - for a script on stdin
    python3 tools/bridge.py look --file monkey.blend
    python3 tools/bridge.py read --file monkey.blend "C.scene['fog_distance']"
    python3 tools/bridge.py done --turn ID

A script has `bpy`, `C` (`bpy.context`), `D` (`bpy.data`) and `slider()` (below), runs in Object Mode with the biggest
3D view as its context, and needs no popup: what it prints comes back to the agent. If it fails, all it did is taken
back and the error comes back.

## Rules for agents

- **The switch is the user's.** If it's off, ask for it once. If they'd rather not, write the change as a script they
  run themselves (AGENTS.md, "Working with Blender").
- **Name the file you mean.** `begin` refuses if another one is open. Never work around that: ask.
- **One idea a step, small enough to see,** its label in the user's words, for what they'll see ("taller arches", not
  "set Socket_4"). Agent and label together fit in 63 bytes. Look at the picture before saying it's done.
- **Read before you write.** The user edits their maps: look up what a setting is now (`read`) and change only what was
  asked for.
- **Never save, open, undo or fly.** A script that tries is refused. To take a change back, make another that sets it
  back, or tell the user Ctrl+Z does.
- **Bring ideas as variations:** two or three, each its own step that says what it tries, within what the user likes
  (the engine repo's `docs/design.md`). Each step lies on top of the one before, so every variation sets everything
  the others set, to values of its own, and removes what the others added. The user goes back and forth with Ctrl+Z
  and Ctrl+Shift+Z, or in Edit > Undo History, and stays at the one they like. `status` marks it with `>`. The next
  change goes on from there, and drops the steps after it: only make it once they've picked.
- **End the turn** with `done` as soon as you wait for the user or stop, also after a failure: other agents wait for it.
  A turn runs out after 15 minutes without a request. One the user ended (End Turn) isn't begun again without asking.
- **When Blender is busy** (the user flies, plays the timeline, renders, is moving something or in Edit Mode) a change
  waits up to `--wait` seconds, then gives up with nothing done. Do something else and try later.
- **After the user has saved,** check the file headless, as after any edit.

## Good to know

- After something of the user's that makes no undo step of its own (a flight, the timeline played, Reset Scale, Add
  Drone), a change makes two: first "Before the agent's change", which keeps the file as it was. Without it, the
  change's undo would take back what the user did too.
- The picture is what's on screen: the HUD, the sidebar, the user's own viewpoint. It never moves their view. For
  another viewpoint, render a copy headless.
- The picture waits until shaders are compiled and the map's levels are built, 15 seconds at most; the reply says when
  it gave up waiting.
- The folder is `~/.eternal_tide/bridge` (`ETERNAL_TIDE_BRIDGE` names another, for both sides). The bridge doesn't
  start if other users of the computer can write there.
- Codex's sandbox writes only in its workspace: add the folder to `writable_roots` under `[sandbox_workspace_write]` in
  its `config.toml` (or to its permissions profile, if it uses one), or approve the command when it asks.
- The guard against saving and undoing is for slips. A script can do anything Python can, as with any script run in
  Blender.

## The Design panel

Sidebar > Eternal Tide > Design holds the settings that are changed often, so the user can drag them: the scene's fog
distance, fog color and sunlight, and whatever a map adds:

    slider("Arch Height", 'objects["Arches"]["arch_height"]')

The path is what Blender's Copy Full Data Path gives, with or without `bpy.data.`. A custom property's range is set by
`obj.id_properties_ui("arch_height").update(min=0.0, max=2.0)`. The list is saved in the scene. A build script outside
the bridge calls `design.add_slider(label, path, scene)`. When a design session keeps coming back to a setting, give
it a slider.
