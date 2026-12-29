#!/bin/bash
# LUAD P11 edge-core DE (R1 #2) on the retrained prediction. Run from scripts/:
#   STEP=check   bash downstream/de_edge_core/run_de_edge_core.sh   # paths / grids / genes only, no job
#   bash downstream/de_edge_core/run_de_edge_core.sh                # submit prep -> task array -> summary
#   STEP=summary bash downstream/de_edge_core/run_de_edge_core.sh   # resubmit only the summary
# Overrides: DE_PRED (prediction qc/ folder), DE_OUT (output folder).
# DE_SAMPLE=P24: LUAD P24 (Supplementary Fig. 6), output downstream/de_edge_core_P24; also generates GRF seeds 500-1999.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY="$HERE/de_edge_core.py"
DE_SAMPLE=${DE_SAMPLE:-P11}
if [ "$DE_SAMPLE" = P11 ]; then SFX=""; else SFX="_$DE_SAMPLE"; fi
OUT=${DE_OUT:-/project/pixel2gene/data_revision2/downstream/de_edge_core${SFX}}
STEP=${STEP:-submit}
CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh
ENV=pixel2gene_r2_openblas
Q=mingyao_normal
PRE="source $CONDA_SH && conda activate $ENV && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg"
[ -n "${DE_PRED:-}" ] && PRE="$PRE DE_PRED=$DE_PRED"
PRE="$PRE DE_OUT=$OUT DE_SAMPLE=$DE_SAMPLE"

if [ "$STEP" = "check" ]; then
  source $CONDA_SH && conda activate $ENV
  DE_SAMPLE=$DE_SAMPLE DE_OUT=$OUT python "$PY" check
  exit $?
fi

mkdir -p "$OUT/logs"
if [ "$STEP" = "summary" ]; then
  bsub -J de_ec_summary${SFX} -q $Q -n 1 -R "rusage[mem=24000]" -o "$OUT/logs/summary.%J.out" -e "$OUT/logs/summary.%J.err" \
       "$PRE && python $PY summary"
  exit 0
fi

source $CONDA_SH && conda activate $ENV
N=$(DE_SAMPLE=$DE_SAMPLE DE_OUT=$OUT python "$PY" tasks | tail -1)
echo "tasks: $N (1 = real partition + 500 unit shuffles, then one GRF label file per task; P24: GEN = 20 new seeds per task)"
DEP=""
if [ ! -f "$OUT/cache/meta.json" ]; then
  bsub -J de_ec_prep${SFX} -q $Q -n 1 -R "rusage[mem=24000]" -o "$OUT/logs/prep.%J.out" -e "$OUT/logs/prep.%J.err" \
       "$PRE && python $PY prep"
  DEP="-w done(de_ec_prep${SFX})"
fi
bsub -J "de_ec_task${SFX}[1-$N]%20" $DEP -q $Q -n 1 -R "rusage[mem=24000]" -o "$OUT/logs/task.%J.%I.out" -e "$OUT/logs/task.%J.%I.err" \
     "$PRE && python $PY task --index \$LSB_JOBINDEX"
bsub -J de_ec_summary${SFX} -w "done(de_ec_task${SFX})" -q $Q -n 1 -R "rusage[mem=24000]" -o "$OUT/logs/summary.%J.out" -e "$OUT/logs/summary.%J.err" \
     "$PRE && python $PY summary"
echo "submitted; outputs in $OUT"
