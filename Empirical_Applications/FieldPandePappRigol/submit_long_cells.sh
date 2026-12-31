#!/bin/bash
# Grid cells that need more than the 24 h of a day job (profit, level 0.19; found on 2026-12-21: these 32
# cells had run 20-22 h on 2 threads when no solved cell of the level had taken more than 19.5 h).
# A solve cannot be saved and resumed, so every such cell gets two kinds of jobs (../step3_one_na.py):
#   1. one job on the week partition, 7 days, 8 threads, the whole cell          (name <case>_<level>_<na>)
#   2. PIECES tasks on day/scavenge, 24 h, 2 threads: the cell cut into pieces   (name <case>_<level>_<na>_c<cell>p)
#   3. one job on day/scavenge, 24 h, 8 threads, the whole cell                  (name <case>_<level>_<na>_c<cell>t8)
#      (added the same day: the first two week jobs solved in 0.5 and 0.8 h cells that 2 threads had not
#      solved in 20 h, and the week partition has a long queue)
# Whichever finishes first writes the result of the cell; the other jobs of the cell then leave.
# The cells are listed in na_<na>_reserved.json so that the ordinary tasks (submit_one_na.sh arrays,
# top_up_one_na.sh) leave them alone.
#   bash submit_long_cells.sh              # both kinds
#   KIND=week  bash submit_long_cells.sh   # only the week jobs
#   KIND=pieces bash submit_long_cells.sh  # only the pieces (e.g. again after 24 h: solved pieces are kept)
#   KIND=day8 bash submit_long_cells.sh    # only the 8-thread day/scavenge jobs
#   SET=capital KIND=day8 bash submit_long_cells.sh   # the long cells of capital at 0.28 (only day8 was run)
#   KIND=race bash submit_long_cells.sh    # 2026-12-22: three more 8-thread day jobs per unsolved cell, with the
#                                          # order constraints on tied outcomes (tie, lazy2, lazy3; submit_one_na.sh)
#   DRY=1 bash submit_long_cells.sh        # only print
PIECES=8
if [ "${SET:-profit}" = profit ]; then
    CASE=2; NAME=profit; LEVEL=0.19
    # 738/4, 739/5, 741/5 and 742/5 were added on 2026-12-22 (restarted cells that again ran 23 h on 2 threads)
    CELLS=("737 9 10" "738 4 6 7 8 21" "739 5 6 7 9 10 11 23" "740 1 3 4 5 6 7 8 9 10 13"
           "741 1 4 5 6 7 8 9 10 13 14 16" "742 5")
else
    CASE=1; NAME=capital; LEVEL=0.28
    CELLS=("756 4 7 10" "757 7")
fi
KIND=${KIND:-both}
export SLURM_EXPORT_ENV=ALL
FPPR_OUT=/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition/Empirical_Applications/FieldPandePappRigol
cd /vast/palmer/home.grace/hc654/Randomization_Attrition_ResearchCode/Empirical_Applications/FieldPandePappRigol
tag=$(printf '%03d' "$(echo "$LEVEL * 1000 / 1" | bc)")
folder=$FPPR_OUT/ri/${NAME}_step3_level_${tag}_ge_na
for entry in "${CELLS[@]}"; do
    read -r na cells <<< "$entry"
    [ -e "$folder/na_$na.json" ] && { echo "na $na is decided"; continue; }
    [ -z "$DRY" ] && echo "[$(echo $cells | tr ' ' ',')]" > "$folder/na_${na}_reserved.json"
    name=${NAME}_$(echo "$LEVEL" | tr -d .)_$na
    for cell in $cells; do
        [ -e "$folder/na_${na}_sub_$cell.json" ] && { echo "na $na cell $cell is solved"; continue; }
        echo "na $na cell $cell"
        [ -n "$DRY" ] && continue
        if [ "$KIND" = day8 ]; then
            CASE=$CASE LEVEL=$LEVEL DIRECTION=ge NA=$na CELL=$cell THREADS=8 sbatch --parsable \
                --cpus-per-task=8 --mem=32G --job-name="${name}_c${cell}t8" submit_one_na.sh
            continue
        fi
        if [ "$KIND" = race ]; then
            for variant in tie lazy2 lazy3; do
                CASE=$CASE LEVEL=$LEVEL DIRECTION=ge NA=$na CELL=$cell THREADS=8 VARIANT=$variant sbatch --parsable \
                    --partition=day --cpus-per-task=8 --mem=32G --job-name="${name}_c${cell}_$variant" submit_one_na.sh
            done
            continue
        fi
        if [ "$KIND" != pieces ]; then
            CASE=$CASE LEVEL=$LEVEL DIRECTION=ge NA=$na CELL=$cell THREADS=8 sbatch --parsable \
                --partition=week --time=7-00:00:00 --cpus-per-task=8 --mem=32G --job-name="$name" submit_one_na.sh
        fi
        if [ "$KIND" != week ]; then
            left=$(( PIECES - $(ls "$folder" | grep -c "^na_${na}_sub_${cell}_piece_[0-9]*of${PIECES}\.json$") ))
            CASE=$CASE LEVEL=$LEVEL DIRECTION=ge NA=$na CELL=$cell PIECES=$PIECES sbatch --parsable \
                --array=1-"$left" --job-name="${name}_c${cell}p" submit_one_na.sh
        fi
    done
done
