#!/bin/bash
#SBATCH --job-name=fppr_pval
#SBATCH --partition=week
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --array=1-3
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/FieldPandePappRigol/logs/pval-%A_%a.out

# Field, Pande, Papp & Rigol, p-value of the randomization test on a grid of levels
# (run_ri.py --pvalue-grid): one array task per outcome, each with its own 20-core week job (the week
# partition allows 256 cores per user, so at most 12 tasks run at once).
# Array index = case (1-3, see `python run_ri.py list`).
# Step 3 runs the numbers of always-reporters (na) in parallel: NA_JOBS = 10 na at a time,
# each in its own process with CORES_PER_NA = 2 cores (one Gurobi solve at a time, 2 threads).
#   sbatch submit_pvalue.sh               # all 3 outcomes
#   sbatch --array=2,3 submit_pvalue.sh   # selected outcomes
#   PVALUE_GRID=0.005 sbatch submit_pvalue.sh   # finer grid (default 0.01); earlier Step-3 runs are reused
# Finished pieces (Steps 1-2, each Step-3 run) are reused, so resubmitting a task resumes it.
# Output: $FPPR_OUT/ri/<case name>_pvalue_grid_<ggg>.json;  then  FPPR_OUT=<same> python make_table.py
export SLURM_EXPORT_ENV=ALL
export FPPR_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/FieldPandePappRigol
# Solver settings of the RI_attrition package (same as in the Numerical Evidence runs)
export RI_BLOCK3_GRID=piecewise
export RI_B3_DISJ=indicator
export RI_B3_CUTS=-1
export RI_BLOCK3_EARLY_EXIT=1
export RI_BLOCK2_EARLY_EXIT=1
export RI_NA_EARLY_STOP=1                            # a level is decided once one na fails to reject: stop its other na
export RI_SOLVER_THREADS=2                           # Gurobi threads per solve
CORES_PER_NA=2                                       # cores of each na process
NA_JOBS=$(( SLURM_CPUS_PER_TASK / CORES_PER_NA ))    # na processes at once: 20 / 2 = 10
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # no BLAS/OpenMP thread pools in the na processes
export RI_GUROBI_OUTPUT=0
export RI_BLOCK2_TIME_LIMIT=500
export PYTHONFAULTHANDLER=1
export GRB_LICENSE_FILE=/vast/palmer/apps/avx2/software/Gurobi/12.0.1-GCCcore-13.3.0/gurobi.lic

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/FieldPandePappRigol
mkdir -p "$FPPR_OUT"/{logs,ri}

module purge
module load miniconda
conda activate ri_attrition

echo "case=$SLURM_ARRAY_TASK_ID na_jobs=$NA_JOBS cores_per_na=$CORES_PER_NA host=$(hostname) start=$(date)"
python -u run_ri.py "$SLURM_ARRAY_TASK_ID" --n-jobs "$CORES_PER_NA" --na-jobs "$NA_JOBS" \
    --pvalue-grid "${PVALUE_GRID:-0.01}"
echo "end=$(date)"
