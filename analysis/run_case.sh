#!/bin/bash
# coarse-grain one run (copied to data/NAME) with PySammos (static dump and injection windows) and compute the
# friction fields: run_case.sh NAME DIM
L=${YADE_PILE:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PY:-python}
N=$1; DIM=$2
cd $L
[ -d data/$N ] || { echo "copy the run folder runs/$N to data/$N first"; exit 1; }
last=$(ls data/$N | sed -n 's/^particles\.\([0-9]\{4\}\)\.dump$/\1/p' | sort -n | tail -1)
ninj=$((10#$last - 1))                    # dumps 1..last-1 are the injection, last = after the relaxation
W=""
for ((k=1; k+4<=ninj; k+=5)); do W="$W $k:$((k+4))"; done
W="$W $((ninj-9)):$ninj"                  # map window: the last 10 injection dumps
T="$L/data/$N:$L/cg/$N/static:$DIM:0:0"
for w in $W; do a=${w%:*}; b=${w#*:}; T="$T $L/data/$N:$L/cg/$N/w$(printf %02d $a)-$(printf %02d $b):$DIM:$a:$b:avg"; done
echo "$N: last dump $last, windows$W"
start=$(date +%s)
(cd cg && $PY cg_run.py $T) > cg/$N.log 2>&1 || { echo "CG failed for $N"; tail -5 cg/$N.log; exit 1; }
echo "$N: CG done in $(( $(date +%s) - start )) s"
mkdir -p analysis/out
$PY analysis/friction.py analysis/out/${N}_static.npz cg/$N/static/CG_Lucy_Monodisperse.h5 $DIM data/$N 0 0
for w in $W; do
  a=$(printf %02d ${w%:*}); b=$(printf %02d ${w#*:})
  $PY analysis/friction.py analysis/out/${N}_w$a-$b.npz cg/$N/w$a-$b/CG_Lucy_Monodisperse_time_averaged.h5 $DIM data/$N $((10#$a)) $((10#$b))
done
