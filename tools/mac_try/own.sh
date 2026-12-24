#!/bin/zsh
# try.sh and undo.sh with the add-on as main has it installed first, in this machine's own Blender profile (one run)
here=${0:A:h}; repo=${here:h:h}; T=$RUNNER_TEMP/own; mkdir -p $T
B=/Applications/Blender.app/Contents/MacOS/Blender
git clone -q $repo $T/old && git -C $T/old checkout -q --detach $(git -C $repo merge-base HEAD origin/main) || exit 1
git clone -q $repo $T/new && git -C $T/new checkout -q -B main $(git -C $repo rev-parse HEAD) || exit 1
$T/old/eternal_return/install.sh | tail -2
cat > $T/map.py <<'P'
import sys
import bpy
bpy.ops.wm.save_userpref()
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
bpy.ops.er.add_to_scene()
bpy.ops.mesh.primitive_torus_add(major_radius=3)
bpy.ops.er.tile_object('EXEC_DEFAULT', tiles=200)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
P
$B -b --python-exit-code 1 --python $T/map.py -- $T/map.blend | tail -3
home=$HOME/Library/Application\ Support/Blender/5.2
ls $home $home/config
zsh $here/try.sh $T/new $T/map.blend $T/out; tried=$?
tail -5 $T/out/blender.log
sips -g pixelWidth -g pixelHeight $T/out/picture_*.png; ls -l $T/out
print -- "--- refuses while a Blender is open"
$B --no-window-focus > /dev/null 2>&1 & pid=$!; sleep 5
zsh $here/undo.sh $T/out; print "exit $? (3 wanted)"
zsh $here/try.sh $T/new $T/map.blend $T/out2; print "exit $? (3 wanted)"
kill -9 $pid; wait $pid 2>/dev/null
print -- "--- undo"
zsh $here/undo.sh $T/out; undone=$?
ls $home/extensions/user_default/eternal_return | grep bridge && { print "bridge.py is still there"; exit 1 }
(( tried == 0 && undone == 0 ))
