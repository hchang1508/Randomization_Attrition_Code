#!/bin/bash
#SBATCH --job-name=bds_s12
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-16
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/BanerjeeDufloSharma/logs/steps12-%A_%a.out

# Banerjee, Duflo & Sharma: Steps 1-2 of every outcome (pretest and heuristic / normal-based p-values of
# every candidate number of always-reporters, both directions) -> $BDS_OUT/ri/<case name>_diagnostics.csv.
# Array index = case (1-16). Step 3 is run by search_driver.py.
export SLURM_EXPORT_ENV=ALL
export BDS_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/BanerjeeDufloSharma
export RI_SOLVER_THREADS=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RI_GUROBI_OUTPUT=0
export RI_BLOCK2_TIME_LIMIT=500
export PYTHONFAULTHANDLER=1
export PYTHONDONTWRITEBYTECODE=1
export GRB_LICENSE_FILE=/vast/palmer/apps/avx2/software/Gurobi/12.0.1-GCCcore-13.3.0/gurobi.lic

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/BanerjeeDufloSharma
mkdir -p "$BDS_OUT"/{logs,ri}
module purge
module load miniconda
conda activate ri_attrition
echo "case=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u run_ri.py "$SLURM_ARRAY_TASK_ID" --n-jobs 2 --skip-step3
echo "end=$(date)"
