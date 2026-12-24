root=$PWD; T=$RUNNER_TEMP; V=$root/engine/vectors/engine
curl -sSfLO --output-dir $T https://github.com/parsec-voyager/eternal_tide/releases/download/v0.33.0/eternal_return_core-0.33.0-cp311-abi3-macosx_11_0_arm64.whl
export ETERNAL_RETURN=$root/eternal_return
cp try/engine_maps.py try/record_engine_built.py engine/tools/
for np in 2.3.5 2.5.3; do
  python -m venv $T/v$np; $T/v$np/bin/pip -q install numpy==$np $T/eternal_return_core*.whl
  C=$(ls -d $T/v$np/lib/python3*/site-packages)
  for by in core python; do
    d=$T/out_${np}_$by; mkdir -p $d; cp $V/map_*.json $V/built*.json $d/
    [[ $by == core ]] && export BY_CORE=1 || unset BY_CORE
    for k in ":built" "--smooth:built_smooth" "--smooth-darb:built_smooth_darb"; do
      f=${k#*:}; o=${k%%:*}
      (cd engine; $T/v$np/bin/python -I tools/record_engine_built.py ${=o} $d/$f.json $C --again 2>&1 | tail -1)
      print "== numpy $np by $by $f"; python try/cmpb.py $V/$f.json $d/$f.json
    done
  done
done
cd engine; cargo test --profile quick -q -p eternal_return_engine --test built --no-run 2>&1 | tail -3
for d in $T/out_2.3.5_python $T/out_2.3.5_core; do
  print "== built.rs on $d"; cp $d/built*.json $V/
  cargo test --profile quick -q -p eternal_return_engine --test built -- --nocapture 2>&1 | grep -vE '^$|note:' | cut -c1-400
done
for by in python core; do cd $T/out_2.3.5_$by; print "TARBALL $by"; tar cz built.json built_smooth.json built_smooth_darb.json | base64 | tr -d '\n' | fold -w 4000; print; print "TARBALL END"; done
