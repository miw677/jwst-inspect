#!/bin/bash
# Limits study (plan T5) on one DEV start: truth arm with injected nav error. One run at a time: each peaks at ~17 GB GPU during a science capture, and runs from the same start capture simultaneously.
START=${1:-dev000}
cd /root/v3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {
  tag=$1; inj=$2
  out=/root/runs/limits-$START-$tag
  [ -e $out/score.json ] && return
  rm -rf $out
  if [ "$inj" = none ]; then
    /root/isaacpy.sh -m oa.loop --arm truth --start $START --out $out > $out.log 2>&1
  else
    /root/isaacpy.sh -m oa.loop --arm truth --start $START --out $out --inject $inj > $out.log 2>&1
  fi
}
export -f run; export START
printf '%s\n' "truth none" "h02 0.02,0,0.02" "h05 0.05,0,0.05" "h10 0.1,0,0.1" "h20 0.2,0,0.2" \
  "b10 0.03,0.1,0.03" "b20 0.03,0.2,0.03" "b35 0.03,0.35,0.03" "b50 0.03,0.5,0.03" "b100 0.03,1.0,0.03" \
  | xargs -P 1 -L 1 bash -c 'run $0 $1'
echo done
