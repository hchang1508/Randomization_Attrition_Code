#!/bin/bash
#SBATCH --job-name=bds_m
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/BanerjeeDufloSharma/logs/one_na/%x-%A_%a.out

# Banerjee, Duflo & Sharma, p-value search: one job array for many pieces of Step-3 work (search_driver.py).
# The cluster limits the number of submissions per hour, so the driver submits ONE array per pass: task i of
# the array does line i of the manifest file
#     <case id> <level> <ge|le> <na> <cell or -> <threads> <variant>
#   cell = -   the whole na: its grid cells, cpus / threads of them at a time (8 / 2 = 4), each saved when
#              solved; the task leaves when the na or the level is decided (run_one_na.py, ../step3_one_na.py)
#   cell = k   that one grid cell with `threads` threads (a job of its own for a cell the others do not get
#              through)
#   variant    lazy2 | tie | none: order constraints on tied outcomes (added lazily / all in the model / off).
#              The bound of a cell is valid with any of them; they differ in the search of the solver.
#   MANIFEST=<file> sbatch --array=1-<lines> --job-name=<name of the file without .txt> submit_manifest.sh
# A task preempted on scavenge is requeued and takes its work up again from the files on disk.
: "${MANIFEST:?}"
read -r CASE LEVEL DIRECTION NA CELL THREADS V < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
: "${CASE:?} ${LEVEL:?} ${DIRECTION:?} ${NA:?} ${CELL:?} ${THREADS:?} ${V:?}"
export SLURM_EXPORT_ENV=ALL
export BDS_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/BanerjeeDufloSharma
# Solver settings of the RI_attrition package (same as in ../FieldPandePappRigol/submit_pvalue.sh)
export RI_BLOCK3_GRID=piecewise
export RI_B3_DISJ=indicator
export RI_B3_CUTS=-1
export RI_BLOCK3_EARLY_EXIT=1
export RI_BLOCK2_EARLY_EXIT=1
export RI_SOLVER_THREADS=$THREADS                    # Gurobi threads per solve
WORKERS=$(( SLURM_CPUS_PER_TASK / RI_SOLVER_THREADS ))   # cells at a time in this task
[ "$WORKERS" -lt 1 ] && WORKERS=1
export RI_ONE_NA_EXIT_WHEN_IDLE=1                    # leave when every unsolved cell is held by another task
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RI_GUROBI_OUTPUT=0
export RI_BLOCK2_TIME_LIMIT=500
export PYTHONFAULTHANDLER=1
export PYTHONDONTWRITEBYTECODE=1
export GRB_LICENSE_FILE=/vast/palmer/apps/avx2/software/Gurobi/12.0.1-GCCcore-13.3.0/gurobi.lic
unset RI_B3_MIPFOCUS RI_GUROBI_LOGFILE RI_NA_JOBS RI_NA_EARLY_STOP RI_TIE_BREAK RI_TIE_BREAK_LAZY RI_B3_SYMMETRY
case "$V" in
    tie) export RI_TIE_BREAK=1 ;;
    lazy[123]) export RI_TIE_BREAK=1 RI_TIE_BREAK_LAZY=${V#lazy} ;;
    none) ;;
    *) echo "unknown variant $V"; exit 2 ;;
esac
CELL_OPTION=()
[ "$CELL" != "-" ] && CELL_OPTION=(--cell "$CELL")

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/BanerjeeDufloSharma
mkdir -p "$BDS_OUT"/{logs,ri}

module purge
module load miniconda
conda activate ri_attrition

echo "manifest=$MANIFEST line=$SLURM_ARRAY_TASK_ID case=$CASE level=$LEVEL direction=$DIRECTION na=$NA cell=$CELL threads=$RI_SOLVER_THREADS workers=$WORKERS tie_break=${RI_TIE_BREAK:-0} lazy=${RI_TIE_BREAK_LAZY:-0} partition=$SLURM_JOB_PARTITION host=$(hostname) start=$(date)"
python -u run_one_na.py "$CASE" "$LEVEL" "$DIRECTION" "$NA" --workers "$WORKERS" "${CELL_OPTION[@]}"
echo "end=$(date)"
