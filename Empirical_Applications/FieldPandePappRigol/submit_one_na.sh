#!/bin/bash
#SBATCH --job-name=fppr_na
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/FieldPandePappRigol/logs/one_na/%x-%A_%a.out

# Field, Pande, Papp & Rigol, p-value search: ONE number of always-reporters (na) of one level, one small
# job per grid cell (Block-3 subproblem) of that na (run_one_na.py, ../step3_one_na.py).
#   CASE=2 LEVEL=0.19 DIRECTION=ge NA=740 sbatch --array=1-60 --job-name=profit_190_740 submit_one_na.sh
# Every array task takes one unsolved cell of the na (claim files), solves it on 2 cores, saves it, and
# takes the next one; it leaves when every unsolved cell is held by another task. An array as long as the
# grid of the na (about 60 cells) therefore solves all its cells at the same time.
# The job runs on day or scavenge, whichever starts first; a task preempted on scavenge is requeued and
# takes its cell again. A cell that is not solved when its task ends (24 h) is solved again from the start
# by a task of a new submission of the same line.
# One cell only (CELL, for cells that need more than 24 h; see submit_long_cells.sh): whole on the week
# partition with THREADS threads, or cut into PIECES pieces with one task per piece.
# Output: $FPPR_OUT/ri/<case>_step3_level_<aaa>_<ge|le>_na/na_<na>.json  (+ one file per cell)
# Status of a level:  python run_one_na.py status <case id> <level> <ge|le>
: "${CASE:?} ${LEVEL:?} ${DIRECTION:?} ${NA:?}"
export SLURM_EXPORT_ENV=ALL
export FPPR_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/FieldPandePappRigol
# Solver settings of the RI_attrition package (same as in submit_pvalue.sh)
export RI_BLOCK3_GRID=piecewise
export RI_B3_DISJ=indicator
export RI_B3_CUTS=-1
export RI_BLOCK3_EARLY_EXIT=1
export RI_BLOCK2_EARLY_EXIT=1
export RI_SOLVER_THREADS=${THREADS:-2}               # Gurobi threads per solve
WORKERS=$(( SLURM_CPUS_PER_TASK / RI_SOLVER_THREADS ))   # cells at a time in this task: 2 / 2 = 1
export RI_ONE_NA_EXIT_WHEN_IDLE=1                    # leave when every unsolved cell is held by another task
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RI_GUROBI_OUTPUT=0
export RI_BLOCK2_TIME_LIMIT=500
export PYTHONFAULTHANDLER=1
export PYTHONDONTWRITEBYTECODE=1
export GRB_LICENSE_FILE=/vast/palmer/apps/avx2/software/Gurobi/12.0.1-GCCcore-13.3.0/gurobi.lic
unset RI_B3_MIPFOCUS RI_GUROBI_LOGFILE RI_NA_JOBS RI_NA_EARLY_STOP RI_TIE_BREAK RI_TIE_BREAK_LAZY RI_B3_SYMMETRY
# VARIANT (with CELL): the same cell with the order constraints on tied outcomes (same bound, another search):
#   tie = all of them in the model, lazy1|lazy2|lazy3 = added when violated (Gurobi Lazy attribute)
# GUROBI_LOG=1 (with CELL): write the solver log of the cell to $FPPR_OUT/logs/gurobi/<job name>-<job id>.log
if [ -n "${GUROBI_LOG:-}" ]; then
    mkdir -p "$FPPR_OUT/logs/gurobi"
    export RI_GUROBI_LOGFILE=$FPPR_OUT/logs/gurobi/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.log
fi
case "${VARIANT:-}" in
    tie) export RI_TIE_BREAK=1 ;;
    lazy[123]) export RI_TIE_BREAK=1 RI_TIE_BREAK_LAZY=${VARIANT#lazy} ;;
esac

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/FieldPandePappRigol
mkdir -p "$FPPR_OUT"/{logs,ri}

module purge
module load miniconda
conda activate ri_attrition

echo "case=$CASE level=$LEVEL direction=$DIRECTION na=$NA cell=${CELL:-all} pieces=${PIECES:-} threads=$RI_SOLVER_THREADS workers=$WORKERS partition=$SLURM_JOB_PARTITION host=$(hostname) start=$(date)"
python -u run_one_na.py "$CASE" "$LEVEL" "$DIRECTION" "$NA" --workers "$WORKERS" \
    ${CELL:+--cell "$CELL"} ${PIECES:+--pieces "$PIECES"}
echo "end=$(date)"
