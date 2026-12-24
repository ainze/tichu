#!/bin/bash
# Generate 10 chunks of 250k deals (seeds 9010..9019), one at a time; safe to restart, finished chunks are skipped.
J=/mnt/user/tichu/jobs/20261224-belief40m; cd $J
for s in 9010 9011 9012 9013 9014 9015 9016 9017 9018 9019; do
  [ "$(cat out/gen$s.exit 2>/dev/null)" = 0 ] && continue
  docker run --rm --name tichu-job-b40-gen$s --cpus 12 --cpu-shares 128 --memory 8g -v $J:/j -w /j tichu-jobs:05e18be294ff bash -c "./belief_test gen --weights w37376.safetensors --deals 250000 --per-deal 8 --threads 12 --seed $s --out data/gen$s.bin && python convert.py data/gen$s.bin data/gen$s $((s-9000))000000" > out/gen$s.log 2>&1
  e=$?; echo $e > out/gen$s.exit; echo "$(date "+%F %T") gen$s exit $e" >> out/driver.log
  [ $e = 0 ] || exit 1
done
echo "$(date "+%F %T") gen all done" >> out/driver.log
