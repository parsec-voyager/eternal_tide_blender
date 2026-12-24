"""How fast the bridge answers while its Blender's window is hidden, or left behind on another desktop (one run)"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bridge_check import BLENDER, FILE, Session


def times(s, what, count, every):
    took = []
    for _ in range(count):
        asked = time.time()
        code, output = s.agent("status")
        took.append(f"{time.time() - asked:.2f}{'' if code == 0 and 'free to change' in output else ' NO ANSWER'}")
        time.sleep(every)
    print(f"{what}: {' '.join(took)}", flush=True)


def change(s, turn, what):
    asked = time.time()
    code, output = s.change(turn, what, "D.objects['Cube'].location.x += 1", picture=True)
    print(f"{what}: exit {code}, {time.time() - asked:.1f} s: {output.strip()!r}", flush=True)


def system(script):
    run = subprocess.run(["osascript", "-e", f'tell application "System Events" to {script}'], capture_output=True, text=True)
    return (run.stdout + run.stderr).strip()


out = os.path.abspath(sys.argv[2])
os.makedirs(out)
s = Session(os.path.abspath(sys.argv[1]), out)
try:
    s.user("result = 1", timeout=120)
    s.user("wm.er_bridge = True")
    turn = s.begin()
    times(s, "in sight", 5, 0.5)
    change(s, turn, "a change in sight")
    process = f"(first process whose unix id is {s.blender.pid})"
    print("hide:", system(f"set visible of {process} to false"), "visible now:", system(f"get visible of {process}"))
    times(s, "hidden, over 100 s", 20, 5)
    change(s, turn, "a change while hidden")
    print("show:", system(f"set visible of {process} to true"), "visible now:", system(f"get visible of {process}"))
    # A second Blender over the whole screen, on a desktop of its own, as macOS does it
    other = subprocess.Popen([BLENDER, "--factory-startup", "--window-fullscreen"], stdout=subprocess.DEVNULL,
                             stderr=subprocess.STDOUT)
    time.sleep(15)
    print("in front:", system("get unix id of (first process whose frontmost is true)"), "the other's:", other.pid)
    times(s, "behind a full-screen app, over 100 s", 20, 5)
    change(s, turn, "a change behind a full-screen app")
    other.kill()
    other.wait()
finally:
    s.blender.kill()
    s.blender.wait()
