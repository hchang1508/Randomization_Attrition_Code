#!/bin/bash
#SBATCH --job-name=ne1w_lee
#SBATCH --partition=day
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=1-18%7
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Numerical_Evidence1_weaknull/logs/lee-%A_%a.out

# Numerical Evidence 1 (weak null), Lee-bound procedures (sim_lee.py): one array task per design.
# Array index = design_id (1-18, see designs.py); each task runs the 1000 replications of its design.
# The %7 throttle respects the Stata network license (7 concurrent users on Grace).
#   sbatch submit_lee.sh                  # all 18 designs
#   sbatch --array=3,4 submit_lee.sh      # selected designs (finished designs are skipped)
# Output: $NE1_WEAK_OUT/lee/<design name>.csv
export SLURM_EXPORT_ENV=ALL
export NE1_WEAK_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Numerical_Evidence1_weaknull
export PYTHONFAULTHANDLER=1

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Numerical_Evidence1_weaknull
mkdir -p "$NE1_WEAK_OUT"/{logs,lee}

module purge
module load miniconda Stata/19
conda activate ri_attrition            # python 3.11 with numpy/scipy/pandas; pystata comes from $EBROOTSTATA/utilities

echo "design=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u sim_lee.py "$SLURM_ARRAY_TASK_ID"
echo "end=$(date)"
