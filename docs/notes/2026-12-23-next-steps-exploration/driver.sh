#!/bin/bash
# Chained plan for the explore-search arms. Runs on tower host; each step takes a slot.
B=/mnt/user/tichu/jobs/20261217-explore; D=$B/search; IMG=rust:1-bookworm; cd $D
log() { echo "$(date -u +%FT%TZ) $*" >> $D/out/driver.log; }
run() { # NAME CMD : blocks until done, returns exit code
  rm -f $D/out/$1.exit; $B/slot.sh "$1" $IMG $D "$2"; return $(cat $D/out/$1.exit); }
run build "cd rust && CARGO_HOME=/j/cargo cargo build --release -j 4 --bin match && cp target/release/match /j/match" || { log "build failed"; exit 1; }
log "build ok"
run sanity "./sanity.sh" || { log "sanity run failed"; exit 1; }
S=$D/out/sanity; ok=1
for f in s1a s1b s1c s1d; do
  n=$(wc -l < $S/$f.jsonl); nz=$(grep -vc '"diff":-\?0,' $S/$f.jsonl)
  log "$f: $n deals, $nz nonzero"; { [ "$n" -gt 0 ] && [ "$nz" = 0 ]; } || ok=0; done
strip() { sed -E 's/,"ms_[ab]":[0-9.]+//g' $1 | sort; }
if cmp -s <(strip $S/s2_plain.jsonl) <(strip $S/s2_opptrue_same.jsonl) && [ $(wc -l < $S/s2_plain.jsonl) = 24 ]; then log "s2 identical"; else log "s2 DIFFERS"; ok=0; fi
nf=$(wc -l < $S/s4_cont.jsonl); bad=$(awk -F'"gm_best_fork":' '{split($2,a,","); split($0,b,"\"gm_best\":"); split(b[2],c,"}"); if (a[1]+0 != c[1]+0) n++} END{print n+0}' $S/s4_cont.jsonl)
log "s4: $nf overrides in 16 deals, $bad fork mismatches"; { [ "$nf" -gt 0 ] && [ "$bad" = 0 ]; } || ok=0
[ $ok = 1 ] || { log "SANITY FAILED, stopping"; exit 1; }
log "sanity passed"
M="./match --weights w.safetensors --threads 4 --seed 20261217 --ranges ranges.safetensors"
G="--b-ranges ranges.safetensors --b-stages 4,8,16,32,64"
W="4,8,16,32,64,128,256"
run arm1_reveal "$M $G --reveal --deals 2000 --out out/arm1_reveal.jsonl"; log "arm1 exit $?"
run arm2_width "$M $G --stages $W --deals 4000 --out out/arm2_width.jsonl"; log "arm2 exit $?"
run arm3_breadth "$M $G --alternatives 6 --deals 4000 --out out/arm3_breadth.jsonl"; log "arm3 exit $?"
run arm4_ownmodel "$M --b-weights bc.safetensors --deals 4000 --out out/arm4_ownmodel.jsonl"; log "arm4 own exit $?"
run arm4_truemodel "$M --b-weights bc.safetensors --opp-true --deals 4000 --out out/arm4_truemodel.jsonl"; log "arm4 true exit $?"
run arm4_llr "./match --weights w.safetensors --threads 4 --seed 20261217 --a-plain --b-weights bc.safetensors --llr out/arm4_llr_moves.jsonl --deals 2000 --out out/arm4_llr_deals.jsonl"; log "arm4 llr exit $?"
# Continuation: deals fixed by the sanity override rate (pre-registered rule), cap 6000.
nd=$(awk -v n=$nf 'BEGIN{d=int(5000*16/n+0.5); if(d>6000)d=6000; print d}')
log "arm5 deals $nd (rate $nf/16)"
run arm5_cont "$M --cont out/arm5_cont.jsonl --deals $nd --out out/arm5_cont_deals.jsonl"; log "arm5 exit $?"
run arm6_lowbar "$M $G --stages $W --min-lead 4 --min-t 2 --deals 4000 --out out/arm6_lowbar.jsonl"; log "arm6 exit $?"
log "all done"
