#!/bin/bash
#SBATCH --job-name=bds_driver
#SBATCH --partition=week
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/BanerjeeDufloSharma/logs/driver-%j.out

# Banerjee, Duflo & Sharma: the driver of the p-value search (search_driver.py). It only reads result files
# and submits the Step-3 work as job arrays (submit_manifest.sh) every five minutes; it does no heavy computation.
# It holds no results itself: if it stops, submit it again and it goes on from the files on disk.
export SLURM_EXPORT_ENV=ALL
export BDS_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/BanerjeeDufloSharma
export RI_SOLVER_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RI_GUROBI_OUTPUT=0 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
export GRB_LICENSE_FILE=/vast/palmer/apps/avx2/software/Gurobi/12.0.1-GCCcore-13.3.0/gurobi.lic
cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/BanerjeeDufloSharma
mkdir -p "$BDS_OUT"/{logs,ri}
module purge
module load miniconda
conda activate ri_attrition
echo "host=$(hostname) start=$(date)"
python -u search_driver.py
echo "end=$(date)"
