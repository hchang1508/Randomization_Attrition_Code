#!/bin/bash
#SBATCH --job-name=ne1w_ri
#SBATCH --partition=day
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=128G
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Numerical_Evidence1_weaknull/logs/ri-%A_%a.out

# Numerical Evidence 1 (weak null), randomization tests (sim_ri.py): one array task per (design, replication).
# Task index i (0-17999)  ->  design_id = i / 1000 + 1 (1-18),  seed = i % 1000 (0-999).
# Each task runs the three test statistics (type0, type1, type2) on its replication, on 20 cores.
# Step 3 runs the numbers of always-reporters (na) in parallel: RI_NA_JOBS = 10 na at a time,
# each in its own process with CORES_PER_NA = 2 cores (one Gurobi solve at a time, 2 threads).
# SLURM allows at most 10000 tasks per array, so the 18000 tasks go in two arrays:
#   sbatch --array=0-9999%100      submit_ri.sh       # designs  1-10
#   sbatch --array=10000-17999%100 submit_ri.sh       # designs 11-18
#   sbatch --array=2000-2999       submit_ri.sh       # e.g. design 3 only
# Finished (design, seed, statistic) results are skipped, so resubmitting a task resumes it.
# To run only some statistics of a task (e.g. a long replication split over two jobs):
#   RI_STATISTICS=type2 sbatch --array=8939 --partition=week --time=7-00:00:00 submit_ri.sh
# Output: $NE1_WEAK_OUT/ri/<design name>_seed_<seed>_<statistic>.json
DESIGN=$(( SLURM_ARRAY_TASK_ID / 1000 + 1 ))
SEED=$(( SLURM_ARRAY_TASK_ID % 1000 ))

export SLURM_EXPORT_ENV=ALL
export NE1_WEAK_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Numerical_Evidence1_weaknull
# Solver settings of the RI_attrition package (same as in the Numerical Evidence 2 runs)
export RI_BLOCK3_GRID=piecewise
export RI_B3_DISJ=indicator
export RI_B3_CUTS=-1
export RI_BLOCK3_EARLY_EXIT=1
export RI_BLOCK2_EARLY_EXIT=1
export RI_SOLVER_THREADS=2                                    # Gurobi threads per solve
CORES_PER_NA=2                                                # cores of each na process
export RI_NA_JOBS=$(( SLURM_CPUS_PER_TASK / CORES_PER_NA ))   # na processes at once: 20 / 2 = 10
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # no BLAS/OpenMP thread pools in the na processes
export RI_GUROBI_OUTPUT=0
export RI_BLOCK2_TIME_LIMIT=500
export PYTHONFAULTHANDLER=1
export GRB_LICENSE_FILE=/vast/palmer/apps/avx2/software/Gurobi/12.0.1-GCCcore-13.3.0/gurobi.lic

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Numerical_Evidence1_weaknull
mkdir -p "$NE1_WEAK_OUT"/{logs,ri}

module purge
module load miniconda
conda activate ri_attrition

echo "task=$SLURM_ARRAY_TASK_ID design=$DESIGN seed=$SEED statistics=${RI_STATISTICS:-all} na_jobs=$RI_NA_JOBS cores_per_na=$CORES_PER_NA mipfocus=${RI_B3_MIPFOCUS:-3} host=$(hostname) start=$(date)"
python -u sim_ri.py "$DESIGN" "$SEED" --n-jobs "$CORES_PER_NA" ${RI_STATISTICS:+--statistics $RI_STATISTICS}
echo "end=$(date)"
