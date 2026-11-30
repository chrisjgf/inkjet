#!/usr/bin/env bash
# w1-arms.sh - window 1: the arms of acceptance criterion 2 and the proof of criterion 1. Run it through window.sh:
#   setsid nohup bash window.sh w1 -- bash "$PWD/w1-arms.sh" > logs/w1.out 2>&1 < /dev/null &
. "$(dirname "$0")/lib.sh"

echo "##### A. one replica per card, no drafter"
step bash launch.sh m01-g0-plain 18051 0 262144 nodraft
step bash launch.sh m01-g1-plain 18052 1 262144 nodraft
snap m01-plain
if smoke 18051 m01-g0-plain && smoke 18052 m01-g1-plain; then
  step sets 18051 m01-g0-plain --seed 1000 --reps 2
  step sets 18052 m01-g1-plain --seed 1000 --reps 2
  sets 18051 m01-g0-plain-both --seed 1000 --reps 2 &      # both cards decoding at the same time
  p1=$!
  sets 18052 m01-g1-plain-both --seed 1000 --reps 2 &
  p2=$!
  wait "$p1" "$p2"
  step speed2 18051 m01-g0-plain $SIZES
fi
step bash stop-all.sh

echo "##### B. one replica per card with the DSpark drafter, behind front.py"
step bash launch.sh m02-g0-dspark 18051 0 262144 draft
step bash launch.sh m02-g1-dspark 18052 1 262144 draft
front_start 18050
for p in 18050 18051 18052; do echo "# port $p"; curl -s -m 5 "http://127.0.0.1:$p/v1/models"; echo; done > runs/ac1-models.txt
cat runs/ac1-models.txt
snap ac1
if smoke 18051 m02-g0-dspark && smoke 18052 m02-g1-dspark && smoke 18050 m02-front; then
  step sets 18051 m02-g0-dspark --seed 1000 --reps 2
  step sets 18052 m02-g1-dspark --seed 1000 --reps 2
  sets 18051 m02-g0-dspark-both --seed 1000 --reps 2 &
  p1=$!
  sets 18052 m02-g1-dspark-both --seed 1000 --reps 2 &
  p2=$!
  wait "$p1" "$p2"
  step speed2 18051 m02-g0-dspark $SIZES
  benchcfg m02-front 18050
  step bench m02-front
fi
step bash stop-all.sh

echo "##### C. both cards, experts tensor-parallel (IK2_TP=1), no drafter"
if step bash launch.sh m03-tp 18051 0,1 262144 nodraft IK2_TP=1; then
  snap m03-tp
  if smoke 18051 m03-tp; then
    step sets 18051 m03-tp --seed 1000 --reps 2
    step speed2 18051 m03-tp $SIZES
  fi
fi
step bash stop-all.sh

echo "##### D. both cards, expert parallel (IK2_EP=1), no drafter"
if step bash launch.sh m04-ep 18051 0,1 262144 nodraft IK2_EP=1; then
  snap m04-ep
  if smoke 18051 m04-ep; then
    step sets 18051 m04-ep --seed 1000 --reps 2
    step speed2 18051 m04-ep $SIZES
  fi
fi
step bash stop-all.sh

echo "##### E. both cards with the drafter (the source refuses it: '--draft: one GPU only so far')"
if LAUNCH_TRIES=120 step bash launch.sh m05-tp-dspark 18051 0,1 262144 draft IK2_TP=1; then
  snap m05-tp-dspark
  smoke 18051 m05-tp-dspark && step sets 18051 m05-tp-dspark --seed 1000 --reps 2
fi
step bash stop-all.sh
if LAUNCH_TRIES=120 step bash launch.sh m06-ep-dspark 18051 0,1 262144 draft IK2_EP=1; then
  snap m06-ep-dspark
  smoke 18051 m06-ep-dspark && step sets 18051 m06-ep-dspark --seed 1000 --reps 2
fi
step bash stop-all.sh
echo "W1_DONE"
