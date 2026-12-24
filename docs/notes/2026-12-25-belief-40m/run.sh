#!/bin/bash
# run.sh NAME CPUS MEM CMD : one capped, low-priority container; log and exit code in out/
J=/mnt/user/tichu/jobs/20261224-belief40m; O=/mnt/user/tichu/jobs/20261217-explore/belief; N=$1; C=$2; M=$3; shift 3
docker run --rm --name tichu-job-b40-$N --cpus $C --cpu-shares 128 --memory $M -e OMP_NUM_THREADS=$C -e RAYON_NUM_THREADS=$C -v $J:/j -v $O:/old:ro -w /j tichu-jobs:05e18be294ff bash -c "$*" > $J/out/$N.log 2>&1
e=$?; echo $e > $J/out/$N.exit; echo "$(date "+%F %T") $N exit $e" >> $J/out/driver.log; exit $e
