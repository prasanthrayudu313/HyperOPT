#!/usr/bin/env bash
# Python part of HyperOPT: Stage 1 -> reference designs -> searches -> list of designs for CiMLoop.
# Finished steps are skipped, so the script can be stopped and started again.
#
#   ./run_hyperopt.sh [parallel_jobs]
#   DATASETS="ucihar" AREAS="1" LOSSES="0.05" METHODS="hyperopt" ./run_hyperopt.sh 1     # one benchmark
#   HYPEROPT_SEED=43 ./run_hyperopt.sh 8                                                  # another seed
set -euo pipefail
cd "$(dirname "$0")"
PAR="${1:-4}"
DATASETS="${DATASETS:-mnist fashion_mnist ucihar isolet}"
AREAS="${AREAS:-1 2 3}"                 # mm^2; 0.25 and 0.5 are the tight limits
LOSSES="${LOSSES:-0.005 0.01 0.05}"
METHODS="${METHODS:-hyperopt csbo microhd microhd_e}"
export HYPEROPT_SEED="${HYPEROPT_SEED:-42}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
SUFFIX=""; [ "$HYPEROPT_SEED" = 42 ] || SUFFIX="_s$HYPEROPT_SEED"
SUFFIX="$SUFFIX${HYPEROPT_TAG:-}"
mkdir -p logs

echo "== Stage 1"
python src/stage1.py > logs/stage1.log

echo "== datasets (downloaded to data/ on first use)"
for ds in $DATASETS; do PYTHONPATH=src python -c "import datasets, sys; datasets.load_dataset(sys.argv[1])" "$ds"; done

echo "== reference designs"
for ds in $DATASETS; do for a in $AREAS; do
  [ -s "results/references$SUFFIX/${ds}_area${a}.json" ] || echo "$ds $a"
done; done | xargs -r -P "$(( PAR < 4 ? PAR : 4 ))" -L 1 bash -c '
  log="logs/reference_$0_area$1_seed$HYPEROPT_SEED.log"
  python -u src/references.py --dataset "$0" --area "$1" > "$log" 2>&1 \
    && echo "done  reference $0 $1 mm2" || { echo "FAIL  reference $0 $1 mm2, see $log"; exit 1; }'

echo "== searches"
for l in $LOSSES; do for ds in $DATASETS; do for a in $AREAS; do for m in $METHODS; do
  tag=$(python -c "print(f'{round($l * 1000):03d}')")
  [ -s "results/search$SUFFIX/$ds/area$a/loss$tag/$m/summary.csv" ] || echo "$ds $a $l $m"
done; done; done; done | xargs -r -P "$PAR" -L 1 bash -c '
  log="logs/$0_area$1_loss$2_$3_seed$HYPEROPT_SEED.log"
  python -u src/search.py --dataset "$0" --area "$1" --loss "$2" --method "$3" > "$log" 2>&1 \
    && echo "done  $0 $1 mm2 loss $2 $3" || { echo "FAIL  $0 $1 mm2 loss $2 $3, see $log"; exit 1; }'

python src/make_cimloop_list.py
echo "Finished. Results: results/search$SUFFIX/<dataset>/area<A>/loss<L>/<method>/summary.csv"
