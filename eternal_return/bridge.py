"""The live bridge: an agent's changes made in the user's own open Blender, each as one named undo step, so the user
watches a map change as it happens, takes back what they don't like with Ctrl+Z, and saves it themselves.

It's a folder, not a server: no port is opened, and any agent whose shell can run tools/bridge.py can use it. While the
panel's Let Agents Change This File is on (off each time Blender starts), this Blender keeps a folder of its own in
FOLDER, named by its process, and looks in it a few times a second:

    state.json      which file is open; touched every BEAT_EVERY, so the command can tell a Blender that's gone
    <id>.request    what an agent asks (JSON), renamed to <id>.taken once it's begun, so a command that gives up
                    waiting can take back what hasn't begun, and nothing runs after its "expires"
    <id>.reply      the answer (JSON)
    pictures/       the 3D view after each change

What a request may be (its "kind"): "status"; "begin" and "done", a turn's start and end; "run", a change: Python run in
the open file; "look", a picture of the 3D view; "read", one expression's value.

- One agent at a time: a change needs a turn, and another agent's begin waits until the turn is over: ended by its
  agent, by the user (End Turn in the panel), by another file opened, or by TURN_IDLE without a request.
- A turn is for the file its agent named: a change is refused once another one is open.
- One undo step a change, named "<agent>: <what it does>". A change that fails is taken back whole. Changes wait while
  the user flies, plays the timeline, renders, is in the middle of an operator (moving something) or in another mode
  than Object Mode.
- Some of what the user does changes the file with no undo step of its own (a flight, the timeline played, Reset Scale,
  Add Drone): the next step's undo would take that back too. So a change after one first keeps the file as it is, in a
  step named BEFORE. When that's needed: on_update().
- Saving, opening files, undoing and flying are the user's: a change that calls their operators is refused (REFUSED).
  It's a guard against slips, not a fence: the code is run as any script in Blender's own text editor is.

Where the user stands in the undo history: every step's name is also written on a mesh of no object's (MARK), which
undo and redo take back and forth with the rest. Nothing uses it, so Blender never saves it into a file.
"""

import ast
import contextlib
import io
import json
import linecache
import os
import secrets
import shutil
import sys
import time
import traceback

import bpy

from . import background
from . import design

# Where every Blender's folder is; tools/bridge.py looks in the same place
FOLDER = os.environ.get("ETERNAL_TIDE_BRIDGE") or os.path.join(os.path.expanduser("~"), ".eternal_tide", "bridge")

# Seconds between looks at the folder: a look costs some 20 us. While flying, seldom: the tick needs its time
LOOK_EVERY = 0.25
LOOK_EVERY_FLYING = 1.0
BEAT_EVERY = 2.0
# A folder whose Blender wasn't seen for this long (s) is a gone one's: cleared when a bridge starts
GONE_AFTER = 86400.0
# A turn with no request for this long (s) is over: its agent stopped without saying so
TURN_IDLE = 900.0

# Blender evaluates the scene once more or a few times after an undo step is made or gone to: within this long (s) of
# one, that's no new change (7 ms on a small map, longer where a scene takes long to evaluate). A change of the user's
# with no step of its own isn't noticed in that time
ECHO = 0.5

# The picture is taken once the view has settled: drawn for at least SETTLE_LEAST s, no shader still compiling and no
# level of a map still being built, or after SETTLE_MOST s as it is (the reply says so). At most PICTURE_WIDTH pixels
# wide (a Retina view is twice that, more than an agent sees)
SETTLE_EVERY = 0.1
SETTLE_LEAST = 0.4
SETTLE_MOST = 15.0
PICTURE_WIDTH = 1600
PICTURES_KEPT = 50

# Blender cuts an undo step's name to 63 bytes
LONGEST_NAME = 63
MOST_OUTPUT = 20000
MARK = ".er_bridge_step"
BEFORE = "Before the agent's change"
SAVING = "saving is left to the user"
FILES = "opening files is left to the user"
UNDOING = "undoing is left to the user: make a change that sets it back"
# Operators a change may not call, by the last two parts of their name, with why
REFUSED = {
    "wm.save_mainfile": SAVING, "wm.save_as_mainfile": SAVING, "wm.save_homefile": SAVING, "wm.save_userpref": SAVING,
    "wm.open_mainfile": FILES, "wm.read_homefile": FILES, "wm.read_factory_settings": FILES,
    "wm.revert_mainfile": FILES, "wm.recover_last_session": FILES, "wm.recover_auto_save": FILES,
    "wm.quit_blender": "quitting is left to the user",
    "ed.undo": UNDOING, "ed.redo": UNDOING, "ed.undo_history": UNDOING, "ed.undo_redo": UNDOING,
    "ed.undo_push": "the bridge makes each change's one undo step itself",
    "er.fly": "flying is left to the user",
}


class Turn:
    """An agent's turn at the open file: its id (the command passes it with every change), whose it is, the file's
    path, when it last asked for something, and its steps' names in order"""
    def __init__(self, agent):
        self.id = f"{os.getpid()}-{secrets.token_hex(3)}"
        self.agent = agent
        self.file = bpy.data.filepath
        self.last = time.time()
        self.steps = []


class Refused(Exception):
    """Why a request isn't done; wait: it may be in a moment, and the command asks again"""
    def __init__(self, why, wait=False):
        super().__init__(why)
        self.wait = wait


_folder = None               # this Blender's own folder, while the bridge is on
_turn = None                 # the Turn under way
_ended = {}                  # a turn's id -> why it's over
_picture = None              # the picture being waited for: (its request's id, the reply, when it was asked)
_loose = False               # the file has changes that are in no undo step yet (on_update())
_undo_size = 0               # the undo steps' memory when that was last known not to be so, and when that was
_known_at = 0.0
_beat = 0.0                  # when state.json was last touched
_state = None                # what's in it


# ----- turns -----

def end_turn(why):
    global _turn
    if _turn is not None:
        _ended[_turn.id] = why
        _turn = None
        redraw()


def current_turn():
    """The turn under way, one that's run out ended first"""
    if _turn is not None and bpy.data.filepath != _turn.file:
        end_turn("the user opened or saved another file")
    elif _turn is not None and time.time() - _turn.last > TURN_IDLE:
        end_turn(f"nothing was asked for {TURN_IDLE / 60:.0f} minutes")
    return _turn


def turn_of(request):
    """The request's turn, or Refused with why it's over"""
    turn = current_turn()
    if turn is None or turn.id != request.get("turn"):
        raise Refused(f"that turn is over ({_ended.get(request.get('turn'), 'not one of this Blender’s')})")
    turn.last = time.time()
    return turn


def file_name():
    return os.path.basename(bpy.data.filepath) or "unsaved"


def check_file(wanted):
    """Refused unless the open file is the one the agent means: its path, or just its name ("unsaved" for a file
    that has none yet)"""
    if os.path.dirname(wanted):
        same = bool(bpy.data.filepath) and os.path.realpath(wanted) == os.path.realpath(bpy.data.filepath)
    else:
        same = wanted == file_name()
    if not same:
        raise Refused(f"the open file is {bpy.data.filepath or 'unsaved'}, not {wanted}")


# ----- when Blender is free -----

def flying():
    return getattr(bpy.context.window_manager, "er_fly_modal_running", False)


def check_free():
    """Refused, to be asked again, while the user is in the middle of something a change or a picture would disturb"""
    if flying():
        raise Refused("the user is flying", wait=True)
    for window in bpy.context.window_manager.windows:
        if window.screen.is_animation_playing:
            raise Refused("the timeline is playing", wait=True)
        for operator in window.modal_operators:
            # Only one that holds the mouse and keyboard: some add-ons keep one running all day
            if 'BLOCKING' in operator.bl_options:
                raise Refused(f"the user is in the middle of {operator.name or operator.bl_idname}", wait=True)
    if bpy.app.is_job_running('RENDER') or bpy.app.is_job_running('OBJECT_BAKE'):
        raise Refused("Blender is rendering", wait=True)


def check_changeable():
    """Refused unless a change can be made now, and taken back"""
    check_free()
    if bpy.context.mode != 'OBJECT':
        raise Refused(f"the user is in {bpy.context.mode.replace('_', ' ').title()} Mode, and changes need Object Mode",
                      wait=True)
    if not bpy.context.preferences.edit.use_global_undo:
        raise Refused("Global Undo is off in the user's preferences (Edit > Preferences > System): a change couldn't "
                      "be taken back")


def view():
    """The biggest 3D view on screen, as what temp_override() takes; {} with none"""
    views = [(area.width * area.height, window, area) for window in bpy.context.window_manager.windows
             for area in window.screen.areas if area.type == 'VIEW_3D']
    if not views:
        return {}
    _size, window, area = max(views, key=lambda found: found[0])
    region = next(region for region in area.regions if region.type == 'WINDOW')
    return {"window": window, "area": area, "region": region}


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()


# ----- changes -----

def refused_calls(tree):
    """The operators REFUSED that the parsed code calls or names, with their lines"""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, (ast.Attribute, ast.Name)):
            owner = node.value.attr if isinstance(node.value, ast.Attribute) else node.value.id
            why = REFUSED.get(f"{owner}.{node.attr}")
            if why:
                found.append(f"line {node.lineno}: {owner}.{node.attr}: {why}")
    return found


def mark():
    """The name of the last agent's step in the file as it is now, wherever the user has undone or redone to; None
    before the first"""
    mesh = bpy.data.meshes.get(MARK)
    return mesh.get("step") if mesh is not None else None


def push(name, marked=True):
    """The file as it is now made an undo step; marked: an agent's, for mark()"""
    if marked:
        mesh = bpy.data.meshes.get(MARK) or bpy.data.meshes.new(MARK)
        mesh["step"] = name
    bpy.ops.ed.undo_push(message=name)
    in_step()


def in_step():
    """The file is as an undo step has it, now"""
    global _loose, _undo_size, _known_at
    _loose, _undo_size, _known_at = False, bpy.app.memory_usage_undo(), time.time()


def run(request):
    """A change made in the open file: the request's code run, as one undo step"""
    turn = turn_of(request)
    name = f"{turn.agent}: {request['label']}"
    if len(name.encode()) > LONGEST_NAME:
        raise Refused(f"an undo step's name has room for {LONGEST_NAME} bytes, and \"{name}\" is {len(name.encode())}: "
                      "say it shorter")
    code, script = request["code"], request.get("script") or "<change>"
    try:
        tree = ast.parse(code, script)
        calls = refused_calls(tree)
        if calls:
            raise Refused("; ".join(calls))
        compiled = compile(tree, script, "exec")
    except SyntaxError as error:
        raise Refused("".join(traceback.format_exception_only(error)).strip()) from None
    check_changeable()

    printed, failed, file = io.StringIO(), None, bpy.data.filepath
    # So a traceback shows the script's own lines, whatever became of its file
    linecache.cache[script] = (len(code), None, code.splitlines(True), script)
    with bpy.context.temp_override(**view()):
        if _loose:
            push(BEFORE, marked=False)
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                exec(compiled, {"__name__": "__main__", "__file__": script, "bpy": bpy, "C": bpy.context,
                                "D": bpy.data, "slider": design.add_slider})
            except SystemExit as leaving:
                # sys.exit() in a script ends the script, not the user's Blender
                failed = None if leaving.code in (None, 0) else f"the script stopped: {leaving.code}"
            except Exception as error:
                # Its own frames only: the first is this function's
                failed = "".join(traceback.format_exception(type(error), error, error.__traceback__.tb_next))
        linecache.cache.pop(script, None)
        if bpy.context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        if failed is None:
            bpy.context.view_layer.update()
            push(name)
        else:
            # Undo goes back to the step before the last: a step of what the failed change left, then back over it
            push(f"{name} (failed)"[:LONGEST_NAME], marked=False)
            bpy.ops.ed.undo()
    redraw()

    reply = {"ok": failed is None, "output": printed.getvalue()[-MOST_OUTPUT:]}
    if bpy.data.filepath != file:
        reply["warning"] = f"the open file changed from {file} to {bpy.data.filepath}"
    if failed is not None:
        reply["why"] = f"the change failed, and all of it was taken back:\n{failed}"
    else:
        reply["step"] = name
        turn.steps.append(name)
    return reply


def read(request):
    """One expression's value in the open file, as text: for looking up what's there, changing nothing"""
    check_file(request["file"])
    check_free()
    try:
        tree = ast.parse(request["code"].strip(), "<read>", "eval")
    except SyntaxError as error:
        raise Refused("".join(traceback.format_exception_only(error)).strip()) from None
    if any(isinstance(node, ast.Attribute) and node.attr == "ops" for node in ast.walk(tree)):
        raise Refused("read calls no operators: a change goes through run")
    with bpy.context.temp_override(**view()):
        try:
            value = eval(compile(tree, "<read>", "eval"), {"bpy": bpy, "C": bpy.context, "D": bpy.data})
            return {"ok": True, "output": (value if isinstance(value, str) else repr(value))[:MOST_OUTPUT]}
        except Exception as error:
            return {"ok": False, "why": "".join(traceback.format_exception_only(error)).strip()}


# ----- pictures -----

def settled(since):
    waited = time.time() - since
    return waited > SETTLE_LEAST and not bpy.app.is_job_running('SHADER_COMPILATION') and not background.busy()


def take_picture(name):
    """The biggest 3D view as it's on screen, HUD, sidebar and all, as pictures/<name>.png: its path"""
    import imbuf
    where = view()
    if not where:
        raise Refused("no 3D view is open to take a picture of")
    pictures = os.path.join(_folder, "pictures")
    os.makedirs(pictures, exist_ok=True)
    path = os.path.join(pictures, f"{name}.png")
    with bpy.context.temp_override(**where):
        bpy.ops.screen.screenshot_area(filepath=path, check_existing=False)
    image = imbuf.load(path)
    width, height = image.size
    if width > PICTURE_WIDTH:
        image.resize((PICTURE_WIDTH, round(height * PICTURE_WIDTH / width)), method='BILINEAR')
        imbuf.write(image, filepath=path)
    image.free()
    kept = sorted((entry.stat().st_mtime, entry.path) for entry in os.scandir(pictures))
    for _when, old in kept[:-PICTURES_KEPT]:
        os.remove(old)
    return path


def finish_picture():
    """The picture waited for taken and its reply sent, once the view has settled or can't be waited for any longer"""
    global _picture
    name, reply, since = _picture
    late = time.time() - since > SETTLE_MOST
    if not (settled(since) or late):
        redraw()
        return
    _picture = None
    try:
        check_free()
        reply["picture"] = take_picture(name)
        if late:
            reply["warning"] = f"the view was still being built after {SETTLE_MOST:.0f} s: the picture may lack parts"
    except Exception as error:
        # The change itself was made: the reply says so whatever became of its picture
        reply["warning"] = f"no picture: {error}"
    answer(name, reply)


# ----- requests -----

def status():
    turn = current_turn()
    busy = None
    try:
        check_changeable()
    except Refused as why:
        busy = str(why)
    return {"ok": True, "file": bpy.data.filepath or "unsaved", "unsaved_changes": bpy.data.is_dirty,
            "blender": bpy.app.version_string, "scene": bpy.context.scene.name, "busy": busy,
            "turn_of": turn.agent if turn else None, "steps": turn.steps if turn else [], "stands_at": mark()}


def begin(request):
    global _turn
    check_file(request["file"])
    turn = current_turn()
    if turn is not None:
        raise Refused(f"it's {turn.agent}'s turn", wait=True)
    _turn = Turn(request["agent"])
    redraw()
    return {**status(), "turn": _turn.id}


def done(request):
    turn = turn_of(request)
    end_turn("its agent ended it")
    return {"ok": True, "steps": turn.steps}


def look(request):
    check_file(request["file"])
    check_free()
    return {"ok": True}


KINDS = {"status": lambda request: status(), "begin": begin, "done": done, "run": run, "look": look, "read": read}


def write(name, content):
    """A file of the bridge's folder written whole: whoever reads it never finds half of it"""
    path = os.path.join(_folder, name)
    with open(path + ".part", "w", encoding="utf-8") as file:
        json.dump(content, file)
    os.replace(path + ".part", path)


def answer(name, reply):
    write(f"{name}.reply", reply)
    with contextlib.suppress(FileNotFoundError):
        os.remove(os.path.join(_folder, f"{name}.taken"))


def take():
    """The oldest request waiting, as (its id, what it asks), now begun; None with none. One that's expired is dropped:
    its command has given up. One that can't be read is answered here."""
    waiting = sorted((entry.stat().st_mtime, entry.name.removesuffix(".request"))
                     for entry in os.scandir(_folder) if entry.name.endswith(".request"))
    for _when, name in waiting:
        path = os.path.join(_folder, name)
        try:
            os.replace(f"{path}.request", f"{path}.taken")
        except FileNotFoundError:
            continue  # taken back meanwhile
        try:
            with open(f"{path}.taken", encoding="utf-8") as file:
                request = json.load(file)
            expired = request["expires"] <= time.time()
        except (ValueError, KeyError, TypeError) as why:
            answer(name, {"ok": False, "why": f"the request can't be read: {why!r}", "wait": False})
            continue
        if not expired:
            return name, request
        os.remove(f"{path}.taken")
    return None


def serve(name, request):
    """A request done and answered; one with a picture is answered once that's taken (finish_picture())"""
    global _picture
    try:
        reply = KINDS[request["kind"]](request)
    except Refused as why:
        reply = {"ok": False, "why": str(why), "wait": why.wait}
    except Exception:
        reply = {"ok": False, "why": f"the bridge itself failed:\n{traceback.format_exc()}"}
    if reply["ok"] and request.get("picture"):
        _picture = (name, reply, time.time())
    else:
        answer(name, reply)


def beat():
    """state.json kept: written when the open file changes, touched every BEAT_EVERY"""
    global _beat, _state
    if not os.path.isdir(_folder):
        # Cleared away while the bridge is on
        make_folder()
        os.makedirs(_folder, mode=0o700)
        _state = None
    now = time.time()
    state = {"file": bpy.data.filepath, "name": file_name(), "pid": os.getpid()}
    if state != _state:
        write("state.json", state)
        _state, _beat = state, now
    elif now - _beat > BEAT_EVERY:
        os.utime(os.path.join(_folder, "state.json"))
        _beat = now


def poll():
    """The timer: the next request, if there's one. A timer that raises is dropped by Blender, and the bridge would
    be dead with its switch still on: whatever goes wrong is printed, and it looks again."""
    if _folder is None:
        return None
    try:
        beat()
        current_turn()
        if _picture is not None:
            finish_picture()
        else:
            found = take()
            if found:
                serve(*found)
    except Exception:
        traceback.print_exc()
    if _picture is not None:
        return SETTLE_EVERY
    return LOOK_EVERY_FLYING if flying() else LOOK_EVERY


# ----- on and off -----

@bpy.app.handlers.persistent
def on_frame(_scene, _depsgraph=None):
    global _loose
    _loose = True


@bpy.app.handlers.persistent
def on_update(_scene, _depsgraph=None):
    """Something in the file changed. Blender doesn't say whether it made an undo step for it, but a step takes memory,
    and it's made before the scene is evaluated: no more memory than at the last one, no step. At worst that makes a
    step BEFORE with nothing new in it."""
    global _loose
    if bpy.app.memory_usage_undo() != _undo_size:
        in_step()
    elif time.time() - _known_at > ECHO:
        _loose = True


@bpy.app.handlers.persistent
def on_history(_scene, _depsgraph=None):
    """An undo, a redo or a file's opening"""
    in_step()


HANDLERS = (("frame_change_post", on_frame), ("depsgraph_update_post", on_update), ("undo_post", on_history),
            ("redo_post", on_history), ("load_post", on_history))


def private(folder):
    """Whether only this user can put anything in the folder (Windows' own profile folders are)"""
    if sys.platform == "win32":
        return True
    found = os.stat(folder)
    return found.st_uid == os.getuid() and not found.st_mode & 0o022


def make_folder():
    os.makedirs(FOLDER, mode=0o700, exist_ok=True)
    if not private(FOLDER):
        raise PermissionError(f"other users can write to {FOLDER}: anyone who can could run code in this Blender")


def last_seen(folder):
    """When the folder's Blender last touched it. While its bridge is on that's state.json's time: the folder's own
    changes only with a request."""
    with contextlib.suppress(FileNotFoundError):
        return os.stat(os.path.join(folder, "state.json")).st_mtime
    return os.stat(folder).st_mtime


def start():
    global _folder, _state, _loose, _undo_size
    make_folder()
    for entry in os.scandir(FOLDER):
        # Gone Blenders' folders, and this process number's own from before
        if entry.is_dir(follow_symlinks=False) and (entry.name == str(os.getpid())
                                                    or time.time() - last_seen(entry.path) > GONE_AFTER):
            shutil.rmtree(entry.path, ignore_errors=True)
    _folder = os.path.join(FOLDER, str(os.getpid()))
    os.makedirs(_folder, mode=0o700)
    # The bridge may be turned on right after a flight
    _state, _loose, _undo_size = None, True, bpy.app.memory_usage_undo()
    beat()
    for handlers, handler in HANDLERS:
        getattr(bpy.app.handlers, handlers).append(handler)
    bpy.app.timers.register(poll, first_interval=LOOK_EVERY, persistent=True)


def stop():
    """The bridge off: nothing asked is done from now on. The pictures stay for the agent to look at."""
    global _folder, _picture
    if _folder is None:
        return
    end_turn("the user turned the bridge off")
    if bpy.app.timers.is_registered(poll):
        bpy.app.timers.unregister(poll)
    for handlers, handler in HANDLERS:
        with contextlib.suppress(ValueError):
            getattr(bpy.app.handlers, handlers).remove(handler)
    folder, _folder, _picture = _folder, None, None
    with contextlib.suppress(FileNotFoundError):  # cleared away meanwhile
        for entry in os.scandir(folder):
            if entry.is_file():
                os.remove(entry.path)


def switch(_window_manager, on):
    if on and _folder is None:
        start()
    elif not on:
        stop()


# ----- the panel -----

class ER_OT_BridgeEndTurn(bpy.types.Operator):
    """End the agent's turn: it can't change this file again until it begins another"""
    bl_idname = "er.bridge_end_turn"
    bl_label = "End Turn"

    def execute(self, context):
        end_turn("the user ended it: ask them before beginning another")
        return {'FINISHED'}


class ER_PT_UI_Agents(bpy.types.Panel):
    """Agents Subpanel: whether agents may change the open file, whose turn it is, and the turn's changes"""
    bl_label = "Agents"
    bl_idname = "ER_PT_UI_Agents"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_context = "scene"
    bl_parent_id = "ER_PT_UI"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.window_manager, "er_bridge", icon='LINKED' if _folder else 'UNLINKED')
        if _folder is None:
            return
        if _turn is None:
            layout.label(text="Nobody's turn")
            return
        row = layout.row()
        row.label(text=f"{_turn.agent}'s turn")
        row.operator(ER_OT_BridgeEndTurn.bl_idname)
        if _turn.steps:
            here = mark()
            column = layout.column(align=True)
            for step in _turn.steps:
                column.label(text=step.removeprefix(f"{_turn.agent}: "),
                             icon='RADIOBUT_ON' if step == here else 'BLANK1')
            layout.label(text="Pick one in Edit > Undo History")


# Without the panel, which panels.PANELS places among the others
CLASSES = (ER_OT_BridgeEndTurn,)


def register():
    # On the window manager, and only as the module's own state: never saved into a file, off when Blender starts
    bpy.types.WindowManager.er_bridge = bpy.props.BoolProperty(
        name="Let Agents Change This File",
        description="Agents on this computer (Claude, Codex) may change the open file, each change one undo step with "
                    "its agent's name. They can't save it: that's left to you. Off again when Blender restarts",
        get=lambda _window_manager: _folder is not None, set=switch)


def unregister():
    stop()
    del bpy.types.WindowManager.er_bridge
