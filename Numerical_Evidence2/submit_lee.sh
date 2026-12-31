#!/bin/bash
#SBATCH --job-name=ne2_lee
#SBATCH --partition=day
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=1-22%7
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Numerical_Evidence2/logs/lee-%A_%a.out

# Numerical Evidence 2, Lee-bound procedures (sim_lee.py): one array task per design.
# Array index = design_id (1-22, see designs.py); each task runs the 1000 replications of its design.
# The %7 throttle respects the Stata network license (7 concurrent users on Grace).
#   sbatch submit_lee.sh                  # all 22 designs
#   sbatch --array=3,4 submit_lee.sh      # selected designs (finished designs are skipped)
# Output: $NE2_OUT/lee/<design name>.csv
export SLURM_EXPORT_ENV=ALL
export NE2_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Numerical_Evidence2
export PYTHONFAULTHANDLER=1

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Numerical_Evidence2
mkdir -p "$NE2_OUT"/{logs,lee}

module purge
module load miniconda Stata/19
conda activate ri_attrition            # python 3.11 with numpy/scipy/pandas; pystata comes from $EBROOTSTATA/utilities

echo "design=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u sim_lee.py "$SLURM_ARRAY_TASK_ID"
echo "end=$(date)"
