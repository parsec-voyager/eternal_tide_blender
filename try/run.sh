root=$PWD; T=$RUNNER_TEMP
curl -sSfLO --output-dir $T https://github.com/parsec-voyager/eternal_tide/releases/download/v0.33.0/eternal_return_core-0.33.0-cp311-abi3-macosx_11_0_arm64.whl
export ETERNAL_RETURN=$root/eternal_return
cd engine; git log -2 --format='engine %h %s'
built() { cargo test --profile quick -q -p eternal_return_engine --test built --no-fail-fast -- --nocapture 2>&1 | grep -vE '^$|note:' | cut -c1-400 }
print "== main, without the mend"; git checkout -q HEAD~1; built; git checkout -q -
print "== the mend, recordings as they are"; built
python -m venv $T/v; $T/v/bin/pip -q install numpy==2.3.5 $T/eternal_return_core*.whl
C=$(ls -d $T/v/lib/python3*/site-packages)
# The Python alone: core 0.33.0's bars still have the slivers
sed 's/^schedule = sys.modules/SS.core_bars = lambda *a, **k: None\nschedule = sys.modules/' tools/record_engine_built.py > tools/record_alone.py
grep -c 'SS.core_bars = lambda' tools/record_alone.py
print "== made again"
$T/v/bin/python -I tools/record_alone.py vectors/engine/built.json $C --again | grep -E 'changed|rror'
$T/v/bin/python -I tools/record_alone.py --smooth vectors/engine/built_smooth.json $C --again | grep -E 'changed|rror'
$T/v/bin/python -I tools/record_alone.py --smooth-darb vectors/engine/built_smooth_darb.json $C --again | grep -E 'changed|rror'
rm tools/record_alone.py; print "files that changed:"; git diff --stat
print "== the mend, recordings made again"; built
print "== the engine's whole suite"; cargo test --profile quick --no-fail-fast -p eternal_return_engine 2>&1 | grep -E 'FAILED|panicked|test result: F' ; print "suite done"
for f in $(git diff --name-only); do print "FILE $f $(shasum -a 256 $f | cut -c1-64)"; gzip -9c $f | base64 -b 200 | sed 's/^/B64 /'; done; print "files done"
