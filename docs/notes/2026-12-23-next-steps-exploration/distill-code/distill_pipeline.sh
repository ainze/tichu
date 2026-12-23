#!/bin/bash
# The whole retest in one slot (exploration 2026-12-17). Resumable: every stage skips
# what is already on disk. Runs in /j = .../20261217-explore/distill, image tichu-jobs.
set -u
cd /j
O=out; L=labeldata; mkdir -p $O $L fits
W=data/w37376.safetensors; R=data/ranges.safetensors; E=data/export37376
py() { python distill_retest.py "$@"; }
log() { echo "[$(date -u +%m-%dT%H:%M:%S)] $*"; }
jget() { python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval("d"+sys.argv[2]))' "$1" "$2"; }

# 1. Pilot: 100 deals with full-net and with int8 imagined play-outs, then parity.
if [ ! -f $O/pilot.done ]; then
  log pilot
  ./labels --weights $W --ranges $R --deals 100 --seed 7301 --threads 4 --out $O/pilot_full.bin > $O/pilot_full.json || exit 11
  ./labels --weights $W --ranges $R --deals 100 --seed 7301 --threads 4 --int8 --out $O/pilot_int8.bin > $O/pilot_int8.json || exit 11
  py parity --labels $O/pilot_full.bin --export-dir $E --rows 5000 --out $O/parity.json || exit 12
  touch $O/pilot.done
fi
cat $O/pilot_full.json $O/pilot_int8.json $O/parity.json

# Plan (rules in RESULTS.md): int8 imagined play-outs if at least 1.5x faster;
# 500k decisions if a slot hour yields at least 250k, else 120k (20,000 deals).
python - <<'EOF' > $O/plan.json || exit 13
import json
f, i, p = (json.load(open(f"out/{n}.json")) for n in ("pilot_full", "pilot_int8", "parity"))
assert f["real_equals_played"] >= 0.99 * f["rows"], "real-hand play-out does not repeat the round"
assert p["top_equals_cand0"] >= 0.98, "python policy disagrees with the rust move"
rate_f, rate_i = f["rows"] / f["secs"], i["rows"] / i["secs"]
int8 = rate_i >= 1.5 * rate_f
rate = rate_i if int8 else rate_f
per_deal = f["rows"] / f["deals"]
target = 500_000 if rate * 3600 >= 250_000 else 120_000
deals = int(round(target / per_deal / 2000 + 0.4999)) * 2000
print(json.dumps({"rate_full_per_s": rate_f, "rate_int8_per_s": rate_i, "int8": int8,
                  "per_deal": per_deal, "target": target, "deals": deals,
                  "hours": target / rate / 3600}))
EOF
cat $O/plan.json
DEALS=$(jget $O/plan.json "['deals']")
INT8=""; [ "$(jget $O/plan.json "['int8']")" = "True" ] && INT8="--int8"

# Smoke test of every later stage on the pilot rows (not a result).
if [ ! -f $O/smoke.done ]; then
  log smoke
  py gate --labels $O/pilot_int8.bin --out $O/smoke_gate.json > /dev/null || exit 91
  py train --labels $O/pilot_int8.bin --export-dir $E --out-dir smoke/fits/lr1e-4_kl0.01 --lr 1e-4 --kl 0.01 --epochs 2 > $O/smoke_train.log 2>&1 || exit 92
  py select --fits-dir smoke/fits --out $O/smoke_select.json > /dev/null || exit 93
  d=$(jget $O/smoke_select.json "['chosen']['dir']")
  py score --labels $O/pilot_int8.bin --export-dir $E --fit $d --out $O/smoke_score.json > /dev/null || exit 94
  cp $E/schupfen.pt $E/tichu_call.pt $E/grand_tichu_call.pt $d/ && python export_weights.py $d smoke/w.safetensors || exit 95
  ./duel --weights $W --a-weights smoke/w.safetensors --deals 20 --seed 1 --threads 4 | tail -1 > $O/smoke_duel.json || exit 96
  cat $O/smoke_duel.json
  touch $O/smoke.done
fi

# 2. Labels, in chunks of 2,000 deals.
for ((s = 0; s < DEALS; s += 2000)); do
  [ -f $L/chunk_$s.bin ] && continue
  log labels $s
  ./labels --weights $W --ranges $R --deals 2000 --start $s --seed 7302 --threads 4 $INT8 \
    --out $L/tmp_$s.bin > $L/chunk_$s.json 2> $L/chunk_$s.err || exit 21
  mv $L/tmp_$s.bin $L/chunk_$s.bin
done
CH=$(ls $L/chunk_*.bin)

# 3. Gate: real-hand gain per served-rule override, deal-clustered interval above 0?
[ -f $O/gate.json ] || { log gate; py gate --labels $CH --out $O/gate.json || exit 31; }
LO=$(jget $O/gate.json "['served_rule']['real_gain_per_override'][1]")
if python -c "import sys; sys.exit(0 if $LO > 0 else 1)"; then log gate passed; else log GATE STOP; touch $O/STOP_gate; exit 0; fi

# 4. Grid.
train() {
  local dir=fits/lr$1_kl$2
  [ -f $dir/report.json ] && return
  log train $1 $2
  py train --labels $CH --export-dir $E --out-dir $dir --lr $1 --kl $2 > $O/train_lr$1_kl$2.log 2>&1 || exit 41
}
for lr in 1e-4 3e-4; do for kl in 0.01 0.03 0.1; do train $lr $kl; done; done
py select --fits-dir fits --out $O/select.json || exit 42
NEED=$(jget $O/select.json "['runner_up_needs_kl']")
if [ "$NEED" != "None" ]; then
  train $(jget $O/select.json "['chosen']['lr']") $NEED   # e.g. 0.30000000000000004 -> dir name
  py select --fits-dir fits --out $O/select.json || exit 42
fi
CHOSEN=$(jget $O/select.json "['chosen']['dir']")
RUNNER=$(jget $O/select.json "['runner_up']['dir']")

# 5. Sealed score, once.
[ -f $O/sealed.json ] || { log sealed; py score --labels $CH --export-dir $E --fit $CHOSEN --out $O/sealed.json || exit 51; }

# 6. Weights for the Rust duel.
for pair in "chosen:$CHOSEN" "runner:$RUNNER"; do
  n=${pair%%:*}; d=${pair#*:}
  [ -f data/$n.safetensors ] && continue
  cp $E/schupfen.pt $E/tichu_call.pt $E/grand_tichu_call.pt $d/
  python export_weights.py $d data/$n.safetensors || exit 61
done

# 7. Matches: control (same file both sides), then chosen and runner-up, 20,000 deals.
if [ ! -f $O/duel_control.json ]; then
  log control
  ./duel --weights $W --a-weights $W --deals 1000 --seed 7303 --threads 4 | tail -1 > $O/duel_control.json || exit 71
fi
[ "$(jget $O/duel_control.json "['nonzero_deals']")" = "0" ] || { log CONTROL FAILED; exit 72; }
for n in chosen runner; do
  [ -f $O/duel_$n.json ] && continue
  log duel $n
  ./duel --weights $W --a-weights data/$n.safetensors --deals 20000 --seed 7304 --threads 4 \
    --out $O/duel_$n.jsonl | tail -1 > $O/duel_$n.json || exit 73
done

# 8. Grandmaster against Grandmaster, only if the chosen net is positive.
LO=$(jget $O/duel_chosen.json "['lo']")
if python -c "import sys; sys.exit(0 if $LO > 0 else 1)"; then
  [ -f $O/duel_gm.json ] || { log gm; ./duel --weights $W --a-weights data/chosen.safetensors --deals 3000 \
    --seed 7305 --threads 4 --search --ranges $R --out $O/duel_gm.jsonl | tail -1 > $O/duel_gm.json || exit 81; }
fi
log all done
