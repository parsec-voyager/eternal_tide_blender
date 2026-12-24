root=$PWD; T=$RUNNER_TEMP
curl -sSfLO --output-dir $T https://github.com/parsec-voyager/eternal_tide/releases/download/v0.33.0/eternal_return_core-0.33.0-cp311-abi3-macosx_11_0_arm64.whl
export ETERNAL_RETURN=$root/eternal_return
cd engine; git log -1 --format='engine main %h'
print "== main as it is"; cargo test --profile quick -q -p eternal_return_engine --test built 2>&1 | grep -E 'test result|panicked'
git apply $root/try/rec.diff && git status --short
print "== with the three"; cargo test --profile quick -q -p eternal_return_engine --test built -- --nocapture 2>&1 | grep -vE '^$|note:' | cut -c1-400
python -m venv $T/v; $T/v/bin/pip -q install numpy==2.3.5 $T/eternal_return_core*.whl
C=$(ls -d $T/v/lib/python3*/site-packages); git add -A
print "== made again"
$T/v/bin/python -I tools/record_engine_built.py vectors/engine/built.json $C --again | grep -E 'changed|rror'
$T/v/bin/python -I tools/record_engine_built.py --smooth vectors/engine/built_smooth.json $C --again | grep -E 'changed|rror'
$T/v/bin/python -I tools/record_engine_built.py --smooth-darb vectors/engine/built_smooth_darb.json $C --again | grep -E 'changed|rror'
print "files that changed:"; git diff --stat
print "== the engine's whole suite"; cargo test --profile quick --no-fail-fast -p eternal_return_engine 2>&1 | grep -E 'FAILED|panicked|test result: F' ; print "suite done"
