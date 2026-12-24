#!/bin/zsh
# undo.sh <try.sh's out folder>: the user's add-on and preference files as they were before try.sh
emulate -L zsh
app=/Applications/Blender.app/Contents/MacOS/Blender
home=$HOME/Library/Application\ Support/Blender/5.2
# Whether any Blender runs, the user's or a test's: 0 yes, 1 no, 2 it can't be told (a sandbox that hides processes)
blender_open() {
  pgrep -x Blender > /dev/null && return 0
  pgrep -f '^[^ ]*Blender\.app/Contents/MacOS/Blender' > /dev/null; local found=$?
  (( found > 1 )) && return 2
  (( found == 1 )) && [[ $OSTYPE == darwin* ]] && ! pgrep -a -x launchd > /dev/null && return 2
  return $found
}
out=${1:?usage: undo.sh <the out folder of try.sh>}; out=${out:A}
[[ -f $out/backup/eternal_return/blender_manifest.toml && -d $out/backup/config ]] || { print "no backup in $out"; exit 3 }
blender_open
(( $? == 1 )) || { print "a Blender is open, or it can't be told: not touched. Try later"; exit 3 }
zip=$out/before_$(date +%H%M%S).zip
(cd $out/backup/eternal_return && zip -qr $zip . -x '*__pycache__*') || exit 1
$app -b --command extension install-file -r user_default --enable $zip > $out/undo.log 2>&1 \
  || { print "the install failed: $out/undo.log"; exit 1 }
for file in userpref.blend recent-files.txt; do
  [[ -f $out/backup/config/$file ]] && cp $out/backup/config/$file $home/config/$file
done
if diff -rq -x __pycache__ $out/backup/eternal_return $home/extensions/user_default/eternal_return; then
  print "UNDONE: the add-on is as it was before"
else
  print "NOT the same as before: see the lines above"; exit 1
fi
