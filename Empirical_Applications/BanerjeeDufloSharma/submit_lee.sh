#!/bin/bash
#SBATCH --job-name=bds_lee
#SBATCH --partition=day
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/BanerjeeDufloSharma/logs/lee-%j.out

# Banerjee, Duflo & Sharma: t-test, Lee and Lee + IM for the 16 outcomes (lee_stata.py, Stata's leebounds)
# -> output_table/bds_lee_stata.csv
export SLURM_EXPORT_ENV=ALL
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/BanerjeeDufloSharma
module purge
module load miniconda Stata/19
conda activate ri_attrition
echo "host=$(hostname) start=$(date)"
python -u lee_stata.py
echo "end=$(date)"
