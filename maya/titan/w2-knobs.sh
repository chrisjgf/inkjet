#!/usr/bin/env bash
# w2-knobs.sh - window 2: the engine settings, one per run, on one replica per card with the drafter.
# Two lanes run side by side, one per card; each lane starts and ends with its own control, and a setting is judged
# only against the controls of its own lane. Run it through window.sh:
#   setsid nohup bash window.sh w2 -- bash "$PWD/w2-knobs.sh" > logs/w2.out 2>&1 < /dev/null &
# A run: "NAME|KEY=VAL KEY=VAL|deep or empty|extra maya-ik2 args".  deep = also speed2 at about 25K and 79K tokens.
. "$(dirname "$0")/lib.sh"

lane() {   # lane GPU PORT SPEC...
  local gpu=$1 port=$2 spec name kv deep extra
  shift 2
  for spec in "$@"; do
    IFS='|' read -r name kv deep extra <<< "$spec"
    # shellcheck disable=SC2086
    if step bash launch.sh "$name" "$port" "$gpu" 262144 draft $kv ${extra:+-- $extra}; then
      if smoke "$port" "$name"; then
        step sets "$port" "$name" --seed 1000 --reps 2
        [ "$deep" = deep ] && step speed2 "$port" "$name" 20000 63000
      fi
    fi
    bash stop.sh "$name"
  done
}

# lane 0 (card 0): the drafter's controller
lane 0 18051 \
  "k00-ctl-a||deep|" \
  "k01-width4|IK2_DRAFT_WIDTH=4||" \
  "k02-width6|IK2_DRAFT_WIDTH=6||" \
  "k03-width7|IK2_DRAFT_WIDTH=7||" \
  "k04-width8|IK2_DRAFT_WIDTH=8||" \
  "k05-adapt0|IK2_DRAFT_ADAPT=0||" \
  "k06-adapt0-width3|IK2_DRAFT_ADAPT=0 IK2_DRAFT_WIDTH=3||" \
  "k07-probe4|IK2_DRAFT_PROBE=4||" \
  "k08-probe16|IK2_DRAFT_PROBE=16||" \
  "k09-decay070|IK2_DRAFT_DECAY=0.7||" \
  "k10-decay095|IK2_DRAFT_DECAY=0.95||" \
  "k11-draftctx-all|IK2_DRAFT_CTX=|deep|" \
  "k00-ctl-a2||deep|" > logs/w2-lane0.log 2>&1 &

# lane 1 (card 1): the cache format and the kernels
lane 1 18052 \
  "k20-ctl-b||deep|" \
  "k21-kv-f16|IK2_KV=f16|deep|" \
  "k22-cand0|IK2_CAND=0||" \
  "k23-expert-mma0|IK2_EXPERT_MMA=0||" \
  "k24-split4|IK2_EXPERT_MMA_SPLIT=4||" \
  "k25-split6|IK2_EXPERT_MMA_SPLIT=6||" \
  "k26-down2|IK2_EXPERT_MMA_SPLIT_DOWN=2||" \
  "k27-down6|IK2_EXPERT_MMA_SPLIT_DOWN=6||" \
  "k28-down8|IK2_EXPERT_MMA_SPLIT_DOWN=8||" \
  "k29-attn-mma0|IK2_ATTN_MMA=0|deep|" \
  "k30-attn-mma2|IK2_ATTN_MMA=2|deep|" \
  "k31-gate-default|IK2_GATE_BF16= IK2_GATE_TILE=||" \
  "k32-q8-unroll-off|IK2_Q8_UNROLL=||" \
  "k33-graph0|IK2_GRAPH=0||" \
  "k34-chunk4096||deep|--chunk 4096" \
  "k20-ctl-b2||deep|" > logs/w2-lane1.log 2>&1 &
wait
bash stop-all.sh
echo "W2_DONE"
