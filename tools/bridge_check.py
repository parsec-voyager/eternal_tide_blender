"""Checks the live bridge (eternal_return/bridge.py, tools/bridge.py) in a Blender with its window open, the way an
agent and the user use it: the agent's part through the real command, the user's (undo, Edit Mode, playing the
timeline, moving something, opening a file) done in that Blender by a script of the check's own.

    python3 tools/bridge_check.py <profile dir> [<out dir>]

<profile dir>: a test Blender profile the working add-on is installed in (tools/install_test.sh <profile dir>), never
the user's own. The bridge's folder is one in <out dir>, so an open Blender of the user's isn't touched. BLENDER
(environment): Blender's binary, if not the Mac's; BLENDER_ARGS: more arguments for it. It needs a screen: on Linux
without one, xvfb-run, and BLENDER_ARGS="--gpu-backend vulkan" (OpenGL's pictures come out black under it).

Prints each check, then CHECK passed or CHECK FAILED with which; exits 1 on a failure. The pictures and Blender's output
stay in <out dir>. About a minute.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
HERE = os.path.dirname(os.path.abspath(__file__))
FILE = "bridge_check.blend"
# In the Blender: what the check's user does, one file of Python at a time, its "result" handed back
USER = """
import bpy, contextlib, json, os, sys, traceback
folder = sys.argv[sys.argv.index("--") + 1]
bpy.context.preferences.view.show_splash = False
bpy.context.scene["fog_distance"] = 60.0
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "bridge_check.blend"))

def user():
    path = os.path.join(folder, "user.py")
    if os.path.exists(path):
        with open(path) as file:
            code = file.read()
        os.remove(path)
        area = next(a for w in bpy.context.window_manager.windows for a in w.screen.areas if a.type == 'VIEW_3D')
        region = next(r for r in area.regions if r.type == 'WINDOW')
        names = {"bpy": bpy, "D": bpy.data, "wm": bpy.context.window_manager, "result": None}
        try:
            with bpy.context.temp_override(window=bpy.context.window_manager.windows[0], area=area, region=region):
                exec(code, names)
        except Exception:
            names["result"] = traceback.format_exc()
        with open(path + ".part", "w") as file:
            json.dump(names["result"], file)
        os.replace(path + ".part", os.path.join(folder, "user.json"))
    return 0.05

bpy.app.timers.register(user, first_interval=0.5, persistent=True)
"""

failures = []


def check(what, right, seen=""):
    print(f"{'ok  ' if right else 'FAIL'} {what}" + (f": {seen}" if seen and not right else ""), flush=True)
    if not right:
        failures.append(what)


class Session:
    def __init__(self, profile, out):
        self.out = out
        self.env = {**os.environ, "BLENDER_USER_RESOURCES": profile, "ETERNAL_TIDE_BRIDGE": os.path.join(out, "bridge")}
        script = os.path.join(out, "user_script.py")
        with open(script, "w") as file:
            file.write(USER)
        self.log = open(os.path.join(out, "blender.log"), "w")
        self.blender = subprocess.Popen([BLENDER, "--no-window-focus", "--enable-event-simulate",
                                         *shlex.split(os.environ.get("BLENDER_ARGS", "")), "--python", script, "--", out],
                                        env=self.env, stdout=self.log, stderr=subprocess.STDOUT)

    def user(self, code, timeout=60):
        """The user's Blender does this: its "result" """
        with open(os.path.join(self.out, "user.part"), "w") as file:
            file.write(code)
        os.replace(os.path.join(self.out, "user.part"), os.path.join(self.out, "user.py"))
        answer, until = os.path.join(self.out, "user.json"), time.time() + timeout
        while not os.path.exists(answer):
            if self.blender.poll() is not None or time.time() > until:
                raise SystemExit(f"CHECK FAILED: Blender {'ended' if self.blender.poll() is not None else 'hangs'}, "
                                 f"see {self.out}/blender.log")
            time.sleep(0.02)
        with open(answer) as file:
            result = json.load(file)
        os.remove(answer)
        return result

    def start(self, *command, script=None):
        process = subprocess.Popen([sys.executable, os.path.join(HERE, "bridge.py"), *command], env=self.env, text=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if script is not None:
            process.stdin.write(script)
        process.stdin.close()
        process.stdin = None
        return process

    def agent(self, *command, script=None):
        """The command run: (its exit code, what it printed)"""
        process = self.start(*command, script=script)
        output = process.communicate()[0]
        return process.returncode, output

    def begin(self, agent="Claude", *more):
        code, output = self.agent("begin", "--agent", agent, "--file", FILE, *more)
        return output.split()[1] if code == 0 else None

    def change(self, turn, label, script, *more, picture=False):
        more = more if picture else ("--no-picture", *more)
        return self.agent("run", "--turn", turn, label, "-", *more, script=script)

    def steps(self):
        """The names in Blender's undo history up to where the file is now, from what it prints (nothing else tells)"""
        # Printed by C code, which holds it back when it goes to a file (all but a debug build): flushed
        self.user("import ctypes\nwm.print_undo_steps()\nctypes.CDLL(None).fflush(None)")
        with open(os.path.join(self.out, "blender.log")) as file:
            lines = file.read().rpartition("Undo ")[2].splitlines()[1:]
        names = []
        for line in lines:
            if "name='" in line:
                names.append(line.rpartition("name='")[2].rstrip("'"))
                if line.startswith("[*"):
                    break
        return names

    def x(self):
        return self.user("result = D.objects['Cube'].location.x")


def flat(path):
    """Whether the picture is one color all over (nothing drawn): by its size, a PNG of one color being tiny"""
    return os.path.getsize(path) < 10000


def checks(s):
    s.user("result = 1", timeout=120)
    code, output = s.agent("status")
    check("off when Blender starts, and the command says how to turn it on", code == 3 and "turn on" in output, output)
    s.user("wm.er_bridge = True")
    code, output = s.agent("status")
    check("status names the open file", code == 0 and FILE in output and "free to change" in output, output)

    code, output = s.agent("begin", "--agent", "Claude", "--file", "other.blend")
    check("a turn at a file that isn't open is refused", code == 3 and FILE in output, output)
    turn = s.begin()
    check("a turn begins", turn is not None)

    # One change, one step
    code, output = s.change(turn, "cube to the side", "import math\nC.object.location.x = 2\nprint('was here')\n"
                            "bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 3, 0))\n"
                            "bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.mesh.subdivide()\n", picture=True)
    check("a change is made, its print shown",
          code == 0 and "was here" in output and "Claude: cube to the side" in output, output)
    picture = next((line.partition(": ")[2] for line in output.splitlines() if line.startswith("picture: ")), None)
    check("with a picture that shows something",
          picture is not None and os.path.exists(picture) and not flat(picture), output)
    check("left in Object Mode", s.user("result = bpy.context.mode") == "OBJECT")
    after = s.user("bpy.ops.ed.undo(); result = [D.objects['Cube'].location.x, 'Sphere' in D.objects]")
    check("one undo takes all of it back", after == [0.0, False], after)
    after = s.user("bpy.ops.ed.redo(); result = [D.objects['Cube'].location.x, 'Sphere' in D.objects]")
    check("one redo brings it again", after == [2.0, True], after)

    # A change that fails, and those that aren't allowed
    code, output = s.change(turn, "breaks half way", "D.objects['Cube'].location.x = 50\n"
                            "D.objects['Sphere'].name = 'Ball'\nD.objects['Nobody'].location.x = 1\n")
    check("a failed change says where", code == 1 and "line 3" in output and "D.objects['Nobody']" in output, output)
    after = s.user("result = [D.objects['Cube'].location.x, 'Sphere' in D.objects]")
    check("and is taken back whole", after == [2.0, True], after)
    after = s.user("bpy.ops.ed.undo(); before = D.objects['Cube'].location.x; bpy.ops.ed.redo(); "
                   "result = [before, D.objects['Cube'].location.x]")
    check("the steps before it as they were", after == [0.0, 2.0], after)
    for call in ("bpy.ops.wm.save_mainfile()", "ops = bpy.ops.wm\nbpy.ops.wm.save_as_mainfile(filepath='x')",
                 "bpy.ops.ed.undo()", "bpy.ops.wm.quit_blender()", "bpy.ops.er.fly()"):
        code, output = s.change(turn, "not allowed", "D.objects['Cube'].location.x = 60\n" + call)
        check(f"refused, nothing done: {call.splitlines()[-1]}",
              code == 3 and "left to the user" in output and s.x() == 2.0, output)
    code, output = s.change(turn, "x" * 80, "pass")
    check("a name too long for an undo step is refused", code == 3 and "shorter" in output, output)
    code, output = s.change(turn, "leaves early", "import sys\nD.objects['Cube'].location.x = 3\nsys.exit()")
    check("sys.exit() ends the script, not Blender", code == 0 and s.x() == 3.0, output)

    # Another agent
    check("another agent waits for the turn", s.begin("Codex", "--wait", "1") is None)
    waiting = s.start("begin", "--agent", "Codex", "--file", FILE, "--wait", "30")
    time.sleep(1)
    s.agent("done", "--turn", turn)
    output = waiting.communicate()[0]
    check("and has it once it's over", waiting.returncode == 0, output)
    codex = output.split()[1]
    code, output = s.change(turn, "too late", "D.objects['Cube'].location.x = 70")
    check("the turn that's over changes nothing", code == 3 and "over" in output and s.x() == 3.0, output)
    s.user("bpy.ops.er.bridge_end_turn()")
    code, output = s.change(codex, "ended by the user", "D.objects['Cube'].location.x = 70")
    check("nor one the user ended, and says who did",
          code == 3 and "the user ended it" in output and s.x() == 3.0, output)

    # The user busy
    turn = s.begin()
    s.user("bpy.context.view_layer.objects.active = D.objects['Cube']; bpy.ops.object.mode_set(mode='EDIT')")
    code, output = s.change(turn, "in edit mode", "D.objects['Cube'].location.x = 80", "--wait", "1")
    check("no change in Edit Mode", code == 3 and "Object Mode" in output, output)
    waiting = s.start("run", "--turn", turn, "once out of it", "-", "--no-picture",
                      script="D.objects['Cube'].location.x = 4")
    time.sleep(1.5)
    s.user("bpy.ops.object.mode_set(mode='OBJECT')")
    output = waiting.communicate()[0]
    check("but once the user is out of it", waiting.returncode == 0 and s.x() == 4.0, output)
    s.user("bpy.ops.transform.translate('INVOKE_DEFAULT')")
    code, output = s.change(turn, "while moving", "D.objects['Cube'].location.x = 90", "--wait", "1")
    check("none while the user moves something", code == 3 and "Move" in output, output)
    s.user("wm.windows[0].event_simulate(type='ESC', value='PRESS')")
    time.sleep(0.5)
    check("(which they can still cancel)", s.user("result = len(wm.windows[0].modal_operators)") == 0 and s.x() == 4.0)

    s.user("wm.er_fly_modal_running = True")
    code, output = s.change(turn, "while flying", "D.objects['Cube'].location.x = 90", "--wait", "2")
    s.user("wm.er_fly_modal_running = False")
    check("none while the user flies", code == 3 and "flying" in output and s.x() == 4.0, output)

    # The timeline played, which leaves no undo step of its own: the change's undo mustn't take it back too
    s.user("""def move(scene, _depsgraph=None):
    D.objects['Light'].location.x = scene.frame_current
move.__name__ = 'check_move'
bpy.app.handlers.frame_change_post.append(move)
bpy.ops.screen.animation_play()""")
    code, output = s.change(turn, "while playing", "D.objects['Cube'].location.x = 90", "--wait", "1")
    check("none while the timeline plays", code == 3 and "playing" in output, output)
    here = s.user("""bpy.ops.screen.animation_cancel(restore_frame=False)
bpy.app.handlers.frame_change_post[:] = [h for h in bpy.app.handlers.frame_change_post if h.__name__ != 'check_move']
result = [bpy.context.scene.frame_current, D.objects['Light'].location.x]""")
    check("(it did play)", here[0] > 5 and here[1] > 5, here)
    s.change(turn, "after playing", "D.objects['Cube'].location.x = 5")
    after = s.user("bpy.ops.ed.undo(); result = [bpy.context.scene.frame_current, D.objects['Light'].location.x, "
                   "D.objects['Cube'].location.x]")
    check("undo after playing takes back the change alone", after == [*here, 4.0], (here, after))

    # Variations, and the user's pick
    s.user("bpy.ops.transform.translate('EXEC_DEFAULT', True, value=(0, 1, 0))")
    time.sleep(1)
    for number, look in enumerate(("low", "middle", "high")):
        s.change(turn, f"{look} cube", f"D.objects['Cube'].location.z = {number + 1}", picture=True)
    steps = s.steps()
    check("each change is one step, right after the user's own",
          steps[-4:] == ["Move", "Claude: low cube", "Claude: middle cube", "Claude: high cube"], steps)
    s.user("bpy.ops.ed.undo(); bpy.ops.ed.undo()")
    code, output = s.agent("status")
    check("status shows which variation the user went back to", "> Claude: low cube" in output, output)
    s.change(turn, "wider", "D.objects['Cube'].scale.x = 2")
    after = s.user("result = [D.objects['Cube'].location.z, D.objects['Cube'].scale.x]")
    steps = s.steps()
    check("the next change goes on from it",
          after == [1.0, 2.0] and steps[-2:] == ["Claude: low cube", "Claude: wider"], (after, steps))
    code, output = s.agent("status")
    check("and is where the file stands", "> Claude: wider" in output, output)

    # A change of the user's with no undo step of its own, as an operator without one makes (Reset Scale). Not within
    # the bridge's ECHO of the agent's last step, where it would be taken for that step's own
    time.sleep(0.6)
    s.user("D.objects['Light'].location.y = 9")
    time.sleep(1)
    s.change(turn, "after it", "D.objects['Cube'].scale.y = 3")
    steps = s.steps()
    after = s.user("bpy.ops.ed.undo(); result = [D.objects['Light'].location.y, D.objects['Cube'].scale.y]")
    check("undo leaves what the user did just before with no step of its own",
          after == [9.0, 1.0] and steps[-2:] == ["Before the agent's change", "Claude: after it"], (after, steps))

    # Reading and looking
    s.agent("done", "--turn", turn)
    code, output = s.agent("read", "--file", FILE, "[o.name for o in D.objects if o.type == 'LIGHT']")
    check("read needs no turn", code == 0 and output.strip() == "['Light']", output)
    code, output = s.agent("read", "--file", FILE, "bpy.ops.object.delete()")
    check("and calls no operators", code == 3 and "operators" in output, output)
    code, output = s.agent("look", "--file", FILE)
    check("look takes a picture", code == 0 and output.startswith("picture: "), output)
    if code == 0:
        # The Design panel and the agents' one, drawn in the sidebar, for whoever looks at the check's pictures
        shutil.copy(output.split(": ", 1)[1].strip(), os.path.join(s.out, "look.png"))

    # The Design panel's sliders
    turn = s.begin()
    code, output = s.change(turn, "a slider", "cube = D.objects['Cube']\ncube['height'] = 1.5\n"
                            "slider('Height', 'objects[\"Cube\"][\"height\"]')\n"
                            "slider('Place', 'bpy.data.objects[\"Cube\"].location')")
    after = s.user("result = [[a.name, a.path] for a in bpy.context.scene.design_sliders]")
    check("a script's sliders are kept in the scene", code == 0 and after == [
        ["Height", 'objects["Cube"]["height"]'], ["Place", 'objects["Cube"].location']], (output, after))
    code, output = s.change(turn, "no such setting", "slider('Nothing', 'objects[\"Cube\"][\"depth\"]')")
    check("one for a setting that isn't there is refused", code == 1 and "no setting" in output, output)
    s.change(turn, "renamed", "D.objects['Cube'].name = 'Box'")
    code, output = s.agent("look", "--file", FILE)
    check("and one whose object is renamed is left out of the panel", code == 0, output)
    s.change(turn, "named back", "D.objects['Box'].name = 'Cube'")
    s.user("bpy.ops.er.remove_design_slider(name='Place')")
    check("a slider taken out", s.user("result = [a.name for a in bpy.context.scene.design_sliders]") == ["Height"])

    # Nothing late: a request whose command was killed
    folder = next(entry.path for entry in os.scandir(os.path.join(s.out, "bridge")))
    with open(os.path.join(folder, "late.part"), "w") as file:
        json.dump({"kind": "run", "turn": turn, "label": "late", "code": "D.objects['Cube'].location.x = 99",
                   "expires": time.time() - 1}, file)
    os.replace(os.path.join(folder, "late.part"), os.path.join(folder, "late.request"))
    time.sleep(1.5)
    check("a request that ran out is never done",
          s.x() == 4.0 and not os.path.exists(os.path.join(folder, "late.request")))

    # Requests not written by the command
    for name, content in (("broken", "{"), ("endless", '{"kind": "status"}')):
        with open(os.path.join(folder, f"{name}.part"), "w") as file:
            file.write(content)
        os.replace(os.path.join(folder, f"{name}.part"), os.path.join(folder, f"{name}.request"))
        time.sleep(1.5)
        check(f"a request that can't be read is answered ({name})", os.path.exists(os.path.join(folder, f"{name}.reply")))

    # Another Blender's bridge turned on when this one's has been on for over a day without a request
    a_day_ago = time.time() - 90000
    crashed = os.path.join(s.out, "bridge", "999999999")
    os.mkdir(crashed)
    with open(os.path.join(crashed, "state.json"), "w") as file:
        json.dump({"file": "", "name": "unsaved", "pid": 999999999}, file)
    for path in (os.path.join(crashed, "state.json"), crashed, folder):
        os.utime(path, (a_day_ago, a_day_ago))
    subprocess.run([BLENDER, "-b", "--python-expr", "import bpy; bpy.context.window_manager.er_bridge = True"],
                   env=s.env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
    check("a second Blender leaves an idle one's folder", os.path.isdir(folder))
    check("and clears one that crashed long ago", not os.path.exists(crashed))
    s.user(f"import shutil\nshutil.rmtree({folder!r}, ignore_errors=True)")
    time.sleep(1.5)
    code, output = s.agent("status")
    check("a folder cleared away is made again", code == 0 and FILE in output, output)
    on = s.user(f"import shutil\nshutil.rmtree({folder!r}, ignore_errors=True)\n"
                "wm.er_bridge = False\noff = wm.er_bridge\nwm.er_bridge = True\nresult = [off, wm.er_bridge]")
    check("and the bridge can be switched off and on without it", on == [False, True], on)
    turn = s.begin()

    # The file: nothing of the bridge's saved in it, and another one opened
    saved = s.user("""path = D.filepath.replace(".blend", "_2.blend")
bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
with D.libraries.load(path) as (found, _wanted):
    result = [name for name in found.meshes if name.startswith(".")]
bpy.ops.wm.open_mainfile(filepath=path)""")
    check("the bridge leaves nothing in a saved file", saved == [], saved)
    code, output = s.change(turn, "the other file", "D.objects['Cube'].location.x = 99")
    check("a turn is over once another file is open", code == 3 and "another file" in output and s.x() == 4.0, output)
    code, output = s.agent("status")
    check("the bridge stays on", code == 0 and "bridge_check_2.blend" in output, output)

    s.user("wm.er_bridge = False")
    code, output = s.agent("status")
    check("off again", code == 3 and "turn on" in output, output)

    # A Blender that crashes, here during a change: said at once, and not asked again
    s.user("wm.er_bridge = True")
    code, output = s.agent("begin", "--agent", "Claude", "--file", "bridge_check_2.blend")
    change = s.start("run", "--turn", output.split()[1], "crashes", "-", script="import os\nos._exit(1)")
    s.blender.wait()
    ended = time.time()
    output = change.communicate()[0]
    check("a crash during a change is told", change.returncode == 3 and "crashed" in output and time.time() - ended < 3,
          output)
    asked = time.time()
    code, output = s.agent("status")
    check("a crashed Blender isn't asked", code == 3 and "turn on" in output and time.time() - asked < 3, output)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix="bridge_check_")
    os.makedirs(out, exist_ok=True)
    s = Session(os.path.abspath(sys.argv[1]), out)
    try:
        checks(s)
    finally:
        s.blender.kill()
        s.blender.wait()
        s.log.close()
    with open(os.path.join(out, "blender.log")) as file:
        errors = [line for line in file if line.startswith(("Traceback", "Error"))]
    check("no errors in Blender's output", not errors, "".join(errors))
    print(f"CHECK FAILED: {', '.join(failures)} ({out})" if failures else f"CHECK passed ({out})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
