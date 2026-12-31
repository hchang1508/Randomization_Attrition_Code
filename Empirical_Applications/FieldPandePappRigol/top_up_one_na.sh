#!/bin/bash
# Give every unsolved grid cell of every open na its own job: for each na of the levels below whose grid is
# known and which is not decided, submit (cells - solved - jobs of this na in the queue) tasks of
# submit_one_na.sh. Run it again at any time (e.g. after jobs ended at 24 h): it only adds what is missing.
#   bash top_up_one_na.sh            # submit
#   DRY=1 bash top_up_one_na.sh      # only print
# Levels: "<case id> <case name> <level>" (direction r1 >= r0).
# capital 0.27 and profit 0.18 were decided on 2026-12-20 (fail to reject), so only the upper levels remain
LEVELS=("1 capital 0.28" "2 profit 0.19")
export SLURM_EXPORT_ENV=ALL
FPPR_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/FieldPandePappRigol
cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/FieldPandePappRigol
queue=$(squeue -u "$USER" -h -r -o "%j")
for entry in "${LEVELS[@]}"; do
    read -r case_id case level <<< "$entry"
    tag=$(printf '%03d' "$(echo "$level * 1000 / 1" | bc)")
    folder=$FPPR_OUT/ri/${case}_step3_level_${tag}_ge_na
    for grid in "$folder"/na_*_grid.json; do
        [ -e "$grid" ] || continue
        na=$(basename "$grid" | sed -E 's/na_([0-9]+)_grid.json/\1/')
        [ -e "$folder/na_$na.json" ] && continue
        cells=$(sed -E 's/.*"n_sub": ([0-9]+).*/\1/' "$grid")
        solved=$(ls "$folder" | grep -c "^na_${na}_sub_[0-9]*\.json$")
        name=${case}_$(echo "$level" | tr -d .)_$na
        queued=$(echo "$queue" | grep -c "^$name$")
        need=$(( cells - solved - queued ))
        echo "$name: $cells cells, $solved solved, $queued jobs in the queue -> $need more"
        if [ "$need" -gt 0 ] && [ -z "$DRY" ]; then
            CASE=$case_id LEVEL=$level DIRECTION=ge NA=$na sbatch --parsable --array=1-"$need" --job-name="$name" submit_one_na.sh
        fi
    done
done
