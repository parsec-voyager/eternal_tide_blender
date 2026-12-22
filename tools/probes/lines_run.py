"""Flight harness probe (tools/flight_sim.py --probe): which lines of the add-on's modules a flight ran, each line once
(Python's sys.monitoring, line events in the add-on's own code only, each place turned off once it's been seen: next
to nothing a frame). Written at the end to <out>/lines_run.json: {module file name: [line numbers]}.

What it's for: finding code a flight never reaches."""

import json
import os
import sys
import types

TOOL = sys.monitoring.DEBUGGER_ID
RAN = {}


def code_objects(code):
    """A code object and every one nested in it (functions, methods, comprehensions)"""
    yield code
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            yield from code_objects(constant)


def setup(m):
    package = m.__name__.rpartition(".")[0]
    folder = os.path.dirname(os.path.abspath(m.__file__))
    files = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None) or ""
        if name.startswith(package) and os.path.dirname(os.path.abspath(path)) == folder:
            files[os.path.abspath(path)] = os.path.basename(path)
    sys.monitoring.use_tool_id(TOOL, "lines_run")

    def line(code, number):
        RAN.setdefault(files.get(code.co_filename, code.co_filename), set()).add(number)
        return sys.monitoring.DISABLE

    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, line)
    seen = set()
    for name, module in list(sys.modules.items()):
        if os.path.abspath(getattr(module, "__file__", None) or "") not in files:
            continue
        for value in list(vars(module).values()):
            functions = []
            if isinstance(value, types.FunctionType):
                functions.append(value)
            elif isinstance(value, type):
                for attribute in vars(value).values():
                    for f in (attribute, getattr(attribute, "__func__", None), getattr(attribute, "fget", None)):
                        if isinstance(f, types.FunctionType):
                            functions.append(f)
            for f in functions:
                if os.path.abspath(f.__code__.co_filename) not in files:
                    continue
                for code in code_objects(f.__code__):
                    if id(code) not in seen:
                        seen.add(id(code))
                        sys.monitoring.set_local_events(TOOL, code, sys.monitoring.events.LINE)
    print(f"LINES watching {len(seen)} code objects in {len(files)} modules")


def report(out):
    sys.monitoring.set_events(TOOL, 0)
    found = {name: sorted(lines) for name, lines in RAN.items()}
    if out:
        with open(os.path.join(out, "lines_run.json"), "w") as f:
            json.dump(found, f)
    print(f"LINES ran {sum(len(v) for v in found.values())} lines in {len(found)} modules")
