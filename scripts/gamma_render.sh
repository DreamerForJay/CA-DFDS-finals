#!/bin/bash
# issue #9: fire truck, gamma 1.0 vs CARLA default (1.2), exact masks, 5 shots
cd "$(dirname "$0")/.."
PY=../venv-carla/Scripts/python.exe
for g in 1.0 default; do
  ga=""; [ "$g" != default ] && ga="--gamma $g"
  for c in white=255,255,255 gray=187,187,187 black=0,0,0; do $PY scripts/gen_multivehicle.py --vehicle vehicle.firetruck.actors --name g${g}_firetruck --color $c --set calib --shots 5 $ga || echo FAILED; done
  for c in red=255,0,0 green=0,255,0 blue=0,0,255 black=0,0,0; do $PY scripts/gen_multivehicle.py --vehicle vehicle.firetruck.actors --name g${g}_firetruck --color $c --set test --shots 5 $ga || echo FAILED; done
done
echo ALL_DONE
