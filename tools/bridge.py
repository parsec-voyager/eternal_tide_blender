"""Changes made in the user's own open Blender, from any agent's shell: each one named undo step, with a picture of the
3D view after it. The add-on's side, and how the two talk, is eternal_return/bridge.py; the rules for agents are in
docs/bridge.md. Needs only Python 3.9, no Blender of its own.

    python3 tools/bridge.py status
        The Blenders whose bridge is on: the open file, whether it has unsaved changes, what the user is busy with,
        whose turn it is, its steps, and the last of them that's in the file now (the user may have undone some).
    python3 tools/bridge.py begin --agent Claude --file monkey.blend
        A turn at that file (its name, or its path), printed as its id. Waits while another agent has one.
    python3 tools/bridge.py run --turn ID "warmer colors" change.py
        The script run in the open file as the undo step "Claude: warmer colors" (- reads it from stdin), and a picture
        taken (--no-picture: none). A script that fails is taken back whole. In it: bpy, C (bpy.context),
        D (bpy.data), and slider("Arch Height", 'objects["Arches"]["arch_height"]'), which puts a setting in the
        panel's Design.
    python3 tools/bridge.py look --file monkey.blend
    python3 tools/bridge.py read --file monkey.blend "[o.name for o in D.objects]"
        A picture, or a value, changing nothing. No turn needed.
    python3 tools/bridge.py done --turn ID
        The turn is over: another agent may begin. Always, also after a failure.

--wait: how long (s) to wait while the user is busy (flying, moving something, in Edit Mode) or it's another agent's
turn, 60 unless given. --timeout: how long a change itself may take once begun, 300.

Exits with 0 when it's done; 1 when the change failed (and was taken back) or a value couldn't be read; 2 for a command
line that's wrong; 3 when nothing was done: no Blender with the bridge on, a turn that's over, a wait that ran out.
"""

import argparse
import contextlib
import json
import os
import secrets
import sys
import time

# The same as eternal_return/bridge.py's
FOLDER = os.environ.get("ETERNAL_TIDE_BRIDGE") or os.path.join(os.path.expanduser("~"), ".eternal_tide", "bridge")
STATUS_WAIT = 5.0
LOOK_EVERY = 0.1
ASK_AGAIN_EVERY = 1.0
TURN_ON = "ask the user to turn on Let Agents Change This File (3D view's sidebar > Eternal Tide > Agents)"


class NotDone(Exception):
    pass


def gone(folder):
    """Whether the folder's Blender has crashed or was ended: it leaves the folder as it was"""
    if sys.platform == "win32":
        return False  # os.kill would press Ctrl C there: not told, so only its silence shows
    try:
        os.kill(int(os.path.basename(folder)), 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass  # an agent's sandbox, which tells nothing
    return False


def blenders():
    """The Blenders whose bridge is on, the last seen first: (their folder, state.json's content, seconds since)"""
    found = []
    with contextlib.suppress(FileNotFoundError):
        for entry in os.scandir(FOLDER):
            if not entry.name.isdigit() or gone(entry.path):
                continue
            path = os.path.join(entry.path, "state.json")
            try:
                with open(path, encoding="utf-8") as file:
                    found.append((entry.path, json.load(file), time.time() - os.stat(path).st_mtime))
            except FileNotFoundError:
                continue  # its bridge is off
    return sorted(found, key=lambda blender: blender[2])


def with_file(wanted):
    """The folder of the Blender that has the file open: which one is checked again there"""
    found = blenders()
    if not found:
        raise NotDone(f"no Blender with the bridge on: {TURN_ON}")
    for folder, state, _silent in found:
        same = (os.path.realpath(wanted) == os.path.realpath(state["file"]) if os.path.dirname(wanted) and state["file"]
                else wanted == state["name"])
        if same:
            return folder
    names = ", ".join(state["name"] for _folder, state, _silent in found)
    raise NotDone(f"{wanted} isn't open in a Blender with the bridge on (open there: {names})")


def with_turn(turn):
    """The folder of the Blender the turn was begun in: its id starts with the process's number"""
    folder = os.path.join(FOLDER, turn.partition("-")[0])
    if not turn.partition("-")[0].isdigit() or not os.path.exists(os.path.join(folder, "state.json")):
        raise NotDone(f"turn {turn}'s Blender is gone, or its bridge was turned off")
    return folder


def ask_once(folder, request, wait, timeout):
    """The request handed to the folder's Blender: its reply. NotDone if it hasn't begun it after wait seconds (taken
    back: it won't be done later either) or finished it after timeout more."""
    path = os.path.join(folder, secrets.token_hex(6))
    asked = time.time()
    with open(f"{path}.part", "w", encoding="utf-8") as file:
        # Should this command be killed before it can take the request back, it's never done late
        json.dump({**request, "expires": asked + wait}, file)
    os.replace(f"{path}.part", f"{path}.request")
    begun = None
    try:
        while True:
            try:
                with open(f"{path}.reply", encoding="utf-8") as file:
                    reply = json.load(file)
                os.remove(f"{path}.reply")
                return reply
            except FileNotFoundError:
                pass
            now = time.time()
            if begun is None and not os.path.exists(f"{path}.request"):
                begun = now
            if not os.path.isdir(folder) or not os.path.exists(os.path.join(folder, "state.json")):
                raise NotDone("the user turned the bridge off")
            if gone(folder):
                raise NotDone("Blender is gone: it crashed, or was ended")
            if begun is None and now - asked > wait:
                raise NotDone(f"Blender didn't answer in {wait:.0f} s: it's busy, or gone")
            if begun is not None and now - begun > timeout:
                raise NotDone(f"Blender is still at it after {timeout:.0f} s: the change may yet be made. status lists "
                              "the turn's steps")
            time.sleep(LOOK_EVERY)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(f"{path}.request")


def ask(folder, request, wait, timeout=60.0):
    """The request's reply, asked again while it's told to wait, for wait seconds at most"""
    until = time.time() + wait
    while True:
        reply = ask_once(folder, request, max(STATUS_WAIT, until - time.time()), timeout)
        if not reply.get("wait") or time.time() > until:
            return reply
        time.sleep(ASK_AGAIN_EVERY)


def show_status(found):
    for folder, state, silent in found:
        try:
            reply = ask(folder, {"kind": "status"}, STATUS_WAIT)
        except NotDone as why:
            print(f"{state['file'] or 'unsaved'}\n  {why} (last seen {silent:.0f} s ago)")
            continue
        print(f"{reply['file']}{' (unsaved changes)' if reply['unsaved_changes'] else ''}")
        print(f"  Blender {reply['blender']}, scene {reply['scene']}; "
              + (f"can't be changed now: {reply['busy']}" if reply["busy"] else "free to change"))
        print(f"  turn: {reply['turn_of'] or 'nobody’s'}")
        for step in reply["steps"]:
            print(f"    {'>' if step == reply['stands_at'] else ' '} {step}")
        if reply["stands_at"] and reply["stands_at"] not in reply["steps"]:
            print(f"  last agent's step in the file as it is: {reply['stands_at']}")


def show(reply):
    """A reply printed; the exit code"""
    if reply.get("output"):
        print(reply["output"].rstrip("\n"))
    if reply.get("step"):
        print(f"done, as one undo step: {reply['step']}")
    if reply.get("picture"):
        print(f"picture: {reply['picture']}")
    if reply.get("warning"):
        print(f"warning: {reply['warning']}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    kinds.add_parser("status")
    for kind in ("begin", "look", "read", "run", "done"):
        command = kinds.add_parser(kind)
        if kind in ("begin", "look", "read"):
            command.add_argument("--file", required=True, help="the file meant: its name or path (unsaved: a new one)")
        else:
            command.add_argument("--turn", required=True, help="the turn's id, from begin")
        if kind == "begin":
            command.add_argument("--agent", required=True, help="whose name the undo steps carry: Claude, Codex")
        if kind == "read":
            command.add_argument("expression")
        if kind == "run":
            command.add_argument("label", help="what the change does, in a few words the user will see")
            command.add_argument("script", help="the change's Python file, or - for stdin")
            command.add_argument("--no-picture", action="store_true")
            command.add_argument("--timeout", type=float, default=300.0)
        command.add_argument("--wait", type=float, default=60.0)
    args = parser.parse_args()

    if args.kind == "status":
        found = blenders()
        if not found:
            print(f"no Blender with the bridge on: {TURN_ON}")
            return 3
        show_status(found)
        return 0

    timeout, request = 60.0, {"kind": args.kind}
    if args.kind == "run":
        timeout = args.timeout
        if args.script == "-":
            script, code = "<stdin>", sys.stdin.read()
        else:
            script = os.path.abspath(args.script)
            with open(script, encoding="utf-8") as file:
                code = file.read()
        request.update(turn=args.turn, label=args.label, script=script, code=code, picture=not args.no_picture)
    elif args.kind == "done":
        request.update(turn=args.turn)
    else:
        # A path is this shell's; the name alone is compared as it is
        request.update(file=os.path.abspath(args.file) if os.path.dirname(args.file) else args.file)
        if args.kind == "begin":
            request.update(agent=args.agent)
        elif args.kind == "read":
            request.update(code=args.expression)
        else:
            request.update(picture=True)
    folder = with_file(request["file"]) if "file" in request else with_turn(args.turn)

    reply = ask(folder, request, args.wait, timeout)
    if not reply["ok"]:
        print(reply["why"].rstrip("\n"))
        if reply.get("output"):
            print(f"it had printed:\n{reply['output']}".rstrip("\n"))
        # "wait" is there when nothing was tried: a refusal
        return 3 if "wait" in reply else 1
    if args.kind == "begin":
        print(f"turn: {reply['turn']}")
        print(f"file: {reply['file']}{' (unsaved changes)' if reply['unsaved_changes'] else ''}")
        return 0
    if args.kind == "done":
        print(f"the turn is over, after {len(reply['steps'])} step{'' if len(reply['steps']) == 1 else 's'}")
        return 0
    return show(reply)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (NotDone, OSError) as why:
        print(why)
        sys.exit(3)
