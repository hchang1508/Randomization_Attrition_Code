#!/bin/bash
#SBATCH --job-name=fppr_calib
#SBATCH --partition=day
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --array=1-6
#SBATCH --output=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/FPPR_CalibratedDesign/logs/fixed-%A_%a.out

# FPPR-calibrated Lee simulation (simulate_fixed.py, native Lee bounds, 10,000 assignment draws per design):
# one array task per (outcome, design). Output: results_fixed_<outcome>_<design>.csv in this folder.
#   sbatch submit_fixed.sh        then      python plot_rejection_rates.py     (figures/)
export SLURM_EXPORT_ENV=ALL
export PYTHONDONTWRITEBYTECODE=1
RUNS=("capital treated" "capital both" "profit treated" "profit both" "log_income treated" "log_income both")
read -r OUTCOME DESIGN <<< "${RUNS[$((SLURM_ARRAY_TASK_ID - 1))]}"

cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/FPPR_CalibratedDesign
module purge
module load miniconda
conda activate ri_attrition

echo "outcome=$OUTCOME design=$DESIGN host=$(hostname) start=$(date)"
# K grid of the saved results: 0..26 treated if-reporters in design "treated", 0..13 in design "both" (h up to about 1)
KMAX=26; [ "$DESIGN" = both ] && KMAX=13
python -u simulate_fixed.py "$OUTCOME" --design "$DESIGN" --reps 10000 --k $(seq 0 $KMAX)
echo "end=$(date)"
