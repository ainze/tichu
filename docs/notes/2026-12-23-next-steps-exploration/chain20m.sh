#!/bin/bash
# 20M-row belief net: gen 7 more chunks (2 at a time), convert, train on all 10 parts, two matches.
B=/mnt/user/tichu/jobs/20261217-explore; D=$B/belief; IMG=tichu-jobs:05e18be294ff; cd $B
log() { echo "$(date -u +%FT%TZ) $*" >> $D/out/chain20m.log; }
gen() { s=$1; k=$((s-9000)); ./slot.sh gen$s $IMG $D "bin/belief_test gen --weights w37376.safetensors --deals 250000 --per-deal 8 --threads 4 --seed $s --out data/gen$s.bin && python convert.py data/gen$s.bin data/gen$s ${k}000000"; log "gen$s exit $(cat $D/out/gen$s.exit)"; }
(for s in 9003 9005 9007 9009; do gen $s; done) &
(for s in 9004 9006 9008; do gen $s; done) &
wait
for s in 9003 9004 9005 9006 9007 9008 9009; do [ "$(cat $D/out/gen$s.exit)" = 0 ] || { log "gen failed, stopping"; exit 1; }; done
DATA="--data data/part1"; for s in 9001 9002 9003 9004 9005 9006 9007 9008 9009; do DATA="$DATA --data data/gen$s"; done
./slot.sh t20m $IMG $D "python train_cpu.py $DATA --out runs/n20m"; log "t20m exit $(cat $D/out/t20m.exit)"
[ "$(cat $D/out/t20m.exit)" = 0 ] || exit 1
cp $D/runs/n20m/net.safetensors $D/nets/n20m.safetensors
M="NO_DIFFERS=1 bin/match --weights w37376.safetensors --deals 4000 --threads 4 --seed 20261217 --stages 4,8,16,32,64 --b-stages 4,8,16,32,64 --ranges nets/n20m.safetensors"
./slot.sh m_20m $IMG $D "$M --b-ranges nets/cur.safetensors --out out/m_20m.jsonl" &
./slot.sh m_20m_v6m $IMG $D "$M --b-ranges nets/n6m.safetensors --out out/m_20m_v6m.jsonl" &
wait; log "matches done"
