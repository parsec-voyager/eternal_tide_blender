root=$PWD; T=$RUNNER_TEMP
export ETERNAL_RETURN=$root/eternal_return CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cd core; git log -1 --format='core %h %s'; git apply $root/try/core033.diff; git diff --stat
python -m venv $T/v; $T/v/bin/pip -q install numpy==2.3.5 maturin
$T/v/bin/maturin build --release -i $T/v/bin/python --out $T/whl 2>&1 | tail -1
$T/v/bin/pip -q install $T/whl/*.whl
C=$(ls -d $T/v/lib/python3*/site-packages)
cd $root/engine; git log -1 --format='engine %h %s'
print "== made again, bars by core 0.33.0 with the mend"
$T/v/bin/python -I tools/record_engine_built.py vectors/engine/built.json $C --again | grep -E 'changed|rror'
$T/v/bin/python -I tools/record_engine_built.py --smooth vectors/engine/built_smooth.json $C --again | grep -E 'changed|rror'
$T/v/bin/python -I tools/record_engine_built.py --smooth-darb vectors/engine/built_smooth_darb.json $C --again | grep -E 'changed|rror'
print "files that changed:"; git diff --stat
for f in $(git diff --name-only); do print "FILE $f $(shasum -a 256 $f | cut -c1-64)"; gzip -9c $f | base64 -b 200 | sed 's/^/B64 /'; done; print "files done"
print "== built.rs"; cargo test --profile quick -q -p eternal_return_engine --test built --no-fail-fast -- --nocapture 2>&1 | grep -vE '^$|note:' | cut -c1-400
print "== the engine's whole suite"; cargo test --profile quick --no-fail-fast -p eternal_return_engine 2>&1 | grep -E 'FAILED|panicked|test result' | awk '/test result/{p+=$4;f+=$6;next}{print}END{print p" passed, "f" failed"}'; print "suite done"
