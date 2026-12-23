#!/bin/bash
# slot.sh NAME IMAGE DIR CMD...  : waits for one of two 4-thread slots, runs CMD in a capped container.
# Log, exit code in DIR/out/NAME.{log,exit}. Never start a container here any other way.
B=/mnt/user/tichu/jobs/20261217-explore; NAME=$1; IMG=$2; DIR=$3; shift 3
mkdir -p $DIR/out; touch $B/slot1 $B/slot2
while true; do for s in 1 2; do
  exec 9>$B/slot$s
  if flock -n 9; then
    docker run --rm --name tichu-job-explore-$NAME --cpus 4 --memory 8g --memory-swap 8g -e OMP_NUM_THREADS=4 -e RAYON_NUM_THREADS=4 -v $DIR:/j -w /j $IMG bash -c "$*" > $DIR/out/$NAME.log 2>&1
    echo $? > $DIR/out/$NAME.exit; exit; fi
done; sleep 5; done
