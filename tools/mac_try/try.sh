#!/bin/zsh
# try.sh <add-on checkout, on main with PR 7> <a map> <out folder, new>
# The live bridge tried in the user's own Blender: their installed add-on (updated here), their preferences, a copy of
# one of their maps. Their own files are only read. It deletes nothing. See README.md beside this.
emulate -L zsh
zmodload zsh/datetime
app=/Applications/Blender.app/Contents/MacOS/Blender
home=$HOME/Library/Application\ Support/Blender/5.2
installed=$home/extensions/user_default/eternal_return
checkout=${1:?usage: try.sh <checkout> <map> <out>}; map=${2:?a map}; out=${3:?an out folder}
stop() { print "STOPPED, nothing more done: $1"; exit 3 }
# Whether any Blender runs, the user's or a test's: 0 yes, 1 no, 2 it can't be told (a sandbox that hides processes)
blender_open() {
  pgrep -x Blender > /dev/null && return 0
  pgrep -f '^[^ ]*Blender\.app/Contents/MacOS/Blender' > /dev/null; local found=$?
  (( found > 1 )) && return 2
  (( found == 1 )) && [[ $OSTYPE == darwin* ]] && ! pgrep -a -x launchd > /dev/null && return 2
  return $found
}
bad=0
say() { if (( $1 )); then print "FAIL $2"; bad=1; else print "ok   $2"; fi }

# Nothing begins unless all of this holds
[[ -e $out ]] && stop "$out is there already"
[[ -f $map ]] || stop "no map at $map"
[[ -d $installed ]] || stop "no add-on installed at $installed"
[[ -f $checkout/eternal_return/bridge.py ]] || stop "$checkout has no bridge.py: is PR 7 on it?"
[[ $(git -C $checkout branch --show-current) == main && -z $(git -C $checkout status --porcelain) ]] \
  || stop "$checkout isn't a clean main"
blender_open
case $? in
  0) stop "a Blender is open or a test runs: not touched. Try later" ;;
  2) stop "can't tell whether a Blender is open: run this where processes can be listed" ;;
esac

mkdir -p $out/backup || stop "can't make $out"
out=${out:A}
sum() { shasum -a 256 $1 | cut -d' ' -f1 }
before=$(sum $map)
cp -R $installed $out/backup/eternal_return && cp -R $home/config $out/backup/config || stop "no backup made"
cp $map $out/bridge_try.blend || stop "no copy made"
chmod u+w $out/bridge_try.blend
copy=$(sum $out/bridge_try.blend)

print "installing the add-on at $(git -C $checkout rev-parse --short HEAD)"
$checkout/eternal_return/install.sh > $out/install.log 2>&1 || stop "the install failed: $out/install.log. Then: undo.sh $out"
cmp -s $checkout/eternal_return/bridge.py $installed/bridge.py; say $? "installed"

# The switch turned on for this one Blender only: it's never saved
$app --no-window-focus $out/bridge_try.blend --python-expr "import bpy
bpy.app.timers.register(lambda: setattr(bpy.context.window_manager, 'er_bridge', True), first_interval=3)" \
  > $out/blender.log 2>&1 &
pid=$!
trap 'kill -9 $pid 2>/dev/null' EXIT
bridge() { python3 $checkout/tools/bridge.py "$@" }
for i in {1..90}; do
  [[ $(bridge status) == *bridge_try.blend* ]] && break
  kill -0 $pid 2>/dev/null || stop "Blender ended: $out/blender.log"
  sleep 1
done
[[ $(bridge status) == *bridge_try.blend* ]]; say $? "the switch is on, the copy open"

turn=$(bridge begin --agent Claude --file bridge_try.blend | sed -n 's/^turn: //p')
[[ -n $turn ]]; say $? "a turn begins"
bridge run --turn $turn "thicker haze" - <<< 'C.scene["fog_distance"] = C.scene.get("fog_distance", 23000.0) / 4' \
  > $out/1.txt; say $? "thicker haze"
bridge run --turn $turn "warm haze" - <<< 'C.scene["fog_color"] = [0.9, 0.35, 0.1]' > $out/2.txt; say $? "warm haze"
bridge run --turn $turn "camera tilt slider" - \
  <<< 'slider("Camera Tilt", f"scenes[\"{C.scene.name}\"].drone_physics.camera_tilt")' > $out/3.txt; say $? "a slider"
# Seen in any map, whatever its haze: a red ball in the middle of the view
bridge run --turn $turn "a ball in front" - > $out/6.txt <<< 'from mathutils import Matrix
view = next(a.spaces.active for a in C.window.screen.areas if a.type == "VIEW_3D").region_3d.view_matrix.inverted()
bpy.ops.mesh.primitive_uv_sphere_add(radius=1)
C.object.matrix_world = view @ Matrix.Translation((0, 0, -10))
C.object.color = (1, 0, 0, 1)'; say $? "a ball in front"
bridge run --turn $turn "fails half way" - <<< $'C.scene["fog_distance"] = 1.0\nraise ValueError("on purpose")' > $out/4.txt
[[ $? == 1 ]] && ! bridge read --file bridge_try.blend 'C.scene["fog_distance"]' | grep -qx 1.0
say $? "a failed change taken back"
bridge run --turn $turn "tries to save" - <<< 'bpy.ops.wm.save_mainfile()' > $out/5.txt
[[ $? == 3 ]]; say $? "saving refused"
bridge status | tee $out/status.txt | grep -q '> Claude: a ball in front'; say $? "status shows where the file stands"
for i in 1 2 3 6; do
  n=$(sed -n 's/^picture: //p' $out/$i.txt)
  [[ -s $n ]] && cp $n $out/picture_$i.png; say $? "picture $i"
done
! cmp -s $out/picture_3.png $out/picture_6.png; say $? "the ball is seen in the picture"
print "status, five times (s):"
for i in {1..5}; do s=$EPOCHREALTIME; bridge status > /dev/null; printf '  %.2f\n' $(( EPOCHREALTIME - s )); done
bridge done --turn $turn > /dev/null; say $? "the turn ends"

# Ended by force: a normal quit would replace the user's Recover Last Session, and may save the preferences
kill -9 $pid; wait $pid 2>/dev/null; trap - EXIT
! grep -E '^(Traceback|Error)' $out/blender.log; say $? "no errors in Blender's output"
[[ $(sum $map) == $before ]]; say $? "the user's map is untouched"
[[ $(sum $out/bridge_try.blend) == $copy ]]; say $? "nothing was saved, not even in the copy"
# Blender lists every file it opens under Open Recent: the user's list put back
if [[ -f $out/backup/config/recent-files.txt ]] && ! cmp -s $out/backup/config/recent-files.txt $home/config/recent-files.txt; then
  cp $out/backup/config/recent-files.txt $home/config/recent-files.txt && print "Open Recent put back"
fi
print "preference files that differ from before (userpref.blend may: the install saves it):"
diff -rq $out/backup/config $home/config | sed 's/^/  /'
(( bad )) && { print "TRY FAILED ($out). To go back: undo.sh $out"; exit 1 }
print "TRY passed ($out)"
