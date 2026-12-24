#!/bin/zsh
# Build the add-on for release: one zip per platform in the manifest's platforms, each carrying only that platform's
# wheels, in <repo>/dist (eternal_return-<version>-<platform>.zip); wheels missing are fetched (fetch_wheels.sh). Run
# update_core_wheel.sh <core tag> first, so every platform's core wheel comes from the same tested core release.
# It packs a copy of eternal_return holding what git tracks and the wheels the manifest lists, nothing else that lies
# there: a sound of the pilot's own (sound.SLOTS' amen break, which isn't the add-on's to share), an older wheel.
# install.sh stays the everyday build: one zip with every wheel, of which Blender installs the ones for its platform.
# BLENDER: Blender's program (default the Mac's app).
set -e -o pipefail
repo=${0:A:h:h}
bb=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
copy=$(mktemp -d)
trap 'rm -rf $copy' EXIT

$repo/tools/fetch_wheels.sh
src=$repo/eternal_return
files=(${(f)"$(git -C $src ls-files)"} ${(f)"$(grep -o 'wheels/[^"]*\.whl' $src/blender_manifest.toml)"})
tar -cf - -C $src $files | tar -xf - -C $copy
new=$(git -C $src ls-files --others --exclude-standard)
[[ -z $new ]] || echo "left out, as git doesn't track them (git add those that belong):\n$new"
rm -rf $repo/dist && mkdir -p $repo/dist
$bb -b --factory-startup --command extension build --split-platforms --source-dir $copy --output-dir $repo/dist
ls -l $repo/dist
