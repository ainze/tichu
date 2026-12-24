#!/bin/bash
# After generation: pack, sanity score, train (restarts after a kill, e.g. the Monday 02:00 appdata backup), score, 4 x 4,000-deal matches vs the 20M net.
J=/mnt/user/tichu/jobs/20261224-belief40m; cd $J
T="python train_ranges_cpu.py"; D="--dict packed/pairs.npz"
log() { echo "$(date "+%F %T") $*" >> out/driver.log; }
retry() { for t in 1 2 3 4 5; do ./run.sh "$@" && return 0; cp out/$1.log out/$1.try$t.log; log "$1 failed, try $t"; sleep 300; done; log "$1 gave up"; exit 1; }
until grep -q "gen all done" out/driver.log 2>/dev/null; do sleep 60; done
[ "$(cat out/pack_old.exit)" = 0 ] || { log "pack_old not ok"; exit 1; }
retry pack_new 4 8g "$T pack $D data/gen90{10,11,12,13,14,15,16,17,18,19} --out packed"
./run.sh check_new 4 8g "$T check $D data/gen9019 --packed packed/gen9019" || { log "round trip failed"; exit 1; }
./run.sh score_new 8 8g "$T score --rows 100000 $D --data packed/gen9010 --net /old/runs/n20m/best.pt"
retry t40m 8 16g "$T train $D --data packed/part1 $(for s in $(seq 9001 9019); do echo -n "--data packed/gen$s "; done) --out runs/n40m"
cp runs/n40m/net.safetensors nets/n40m.safetensors
./run.sh h20 8 8g "$T score --rows 100000 $D --data packed/h_eval --net /old/runs/n20m/best.pt; $T score --rows 100000 $D --data packed/h_eval --net runs/n40m/best.pt"
m() { retry m_$1 4 6g "rm -f out/m_$1.jsonl; NO_DIFFERS=1 ./match --weights w37376.safetensors --deals 4000 --threads 4 --seed $1 --stages 4,8,16,32,64 --b-stages 4,8,16,32,64 --ranges nets/n40m.safetensors --b-ranges nets/n20m.safetensors --out out/m_$1.jsonl"; }
(m 20261217; m 20261226) & (m 20261225; m 20261227) & wait
log "chain done"
